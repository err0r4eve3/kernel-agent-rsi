package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/user"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/relay"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// frictionLine has the fields of a line in the claude-rsi friction log.
type frictionLine struct {
	ID              string `json:"id"`
	TS              string `json:"ts"`
	PatternKey      string `json:"pattern_key"`
	Kind            string `json:"kind"`
	RawKind         string `json:"raw_kind,omitempty"`
	Text            string `json:"text"`
	Evidence        string `json:"evidence"`
	WhatITried      string `json:"what_i_tried,omitempty"`
	Workaround      string `json:"workaround,omitempty"`
	CWD             string `json:"cwd"`
	Session         string `json:"session"`
	Status          string `json:"status"`
	RecurrenceCount int64  `json:"recurrence_count"`
	TierStatus      string `json:"tier_status"`
	TargetAltitude  string `json:"target_altitude"`
	Note            string `json:"note,omitempty"`
	Resolved        string `json:"resolved,omitempty"`
}

// cmdFrictionExport writes the frictions of closed or running campaigns without changing a ledger. The file
// may leave the machine, so every text goes through the masking of the relay.
func cmdFrictionExport(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("friction-export", flag.ContinueOnError)
	dbSpec := fs.String("db", "", "comma-separated SQLite ledger file(s) or directory to read")
	campaignID := fs.String("campaign", "", "optional campaign ID filter")
	terms := fs.String("mask", "", "comma-separated extra words to mask, for example project names")
	outPath := fs.String("out", "", "output file (default: standard output)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	inputs := splitCSV(*dbSpec)
	if len(inputs) == 0 {
		return errors.New("--db is required (file, comma-separated files, or directory)")
	}
	paths, err := datarsi.DiscoverLedgerDBPaths(inputs)
	if err != nil {
		return err
	}
	masked := splitCSV(*terms)
	if host, err := os.Hostname(); err == nil {
		masked = append(masked, host, strings.Split(host, ".")[0])
	}
	if u, err := user.Current(); err == nil && len(u.Username) > 2 && u.Username != "root" {
		masked = append(masked, u.Username) // "root" is also the name of the baseline
	}
	mask := func(s string) string { return relay.Redact(s, masked) }
	var b strings.Builder
	n := 0
	for _, p := range paths {
		db, err := store.OpenReadOnly(p)
		if err != nil {
			return err
		}
		rows, err := db.ListFrictions(ctx, *campaignID)
		_ = db.Close()
		if err != nil {
			return fmt.Errorf("read %s: %w", p, err)
		}
		for _, f := range rows {
			n++
			hits := f.Hits
			if hits < 1 {
				hits = 1
			}
			tier := "incidental"
			if hits >= 2 {
				tier = "structural"
			}
			pkey := f.PatternKey
			if pkey == "" {
				pkey = store.DerivePatternKey(f.Kind, f.Tool, f.Signature, f.Text, "")
			}
			line := frictionLine{
				ID:              fmt.Sprintf("k%03d", n),
				PatternKey:      mask(pkey),
				Kind:            f.Kind,
				RawKind:         mask(f.RawKind),
				Text:            mask(f.Text),
				Evidence:        mask(f.Evidence),
				WhatITried:      mask(f.WhatITried),
				Workaround:      mask(f.Workaround),
				CWD:             mask(f.CampaignID),
				Session:         f.Source,
				Status:          f.Status,
				RecurrenceCount: hits,
				TierStatus:      tier,
				TargetAltitude:  store.DefaultFrictionAltitude(f.Kind, f.Signature),
				Note:            mask(f.Resolution),
			}
			if t, err := time.Parse(time.RFC3339Nano, f.LastSeen); err == nil {
				line.TS = t.Local().Format("2006-01-02T15:04:05")
			}
			if t, err := time.Parse(time.RFC3339Nano, f.ResolvedAt); err == nil {
				line.Resolved = t.Local().Format("2006-01-02")
			}
			j, err := json.Marshal(line)
			if err != nil {
				return err
			}
			b.Write(append(j, '\n'))
		}
	}
	if *terms == "" {
		fmt.Fprintln(os.Stderr, "Names of machines, people and projects in plain sentences are not recognized. List them with --mask before you share this file.")
	}
	if *outPath == "" {
		fmt.Print(b.String())
		return nil
	}
	return os.WriteFile(*outPath, []byte(b.String()), 0o600)
}
