package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// Who saw a friction.
const (
	FrictionEngine = "engine"
	FrictionAgent  = "agent"
)

// FrictionKinds are the categories of the claude-rsi friction log, so both logs can be read together.
var FrictionKinds = []string{"tool-failure", "missing-capability", "wasted-effort", "ambiguous-instruction",
	"rule-conflict", "hook-false-positive", "other"}

// Friction is one workflow problem of a campaign. Repeats with the same signature share one row.
type Friction struct {
	ID          int64    `json:"id"`
	CampaignID  string   `json:"campaign,omitempty"`
	Source      string   `json:"source"`
	Kind        string   `json:"kind"`
	Signature   string   `json:"signature"`
	Tool        string   `json:"tool,omitempty"`
	Text        string   `json:"text"`
	Evidence    string   `json:"evidence,omitempty"`
	AboutID     int64    `json:"about,omitempty"` // the engine friction that this report explains
	Submissions []string `json:"submissions,omitempty"`
	Hits        int64    `json:"hits"`
	Status      string   `json:"status"`
	Resolution  string   `json:"resolution,omitempty"`
	FirstSeen   string   `json:"first_seen"`
	LastSeen    string   `json:"last_seen"`
	ResolvedAt  string   `json:"resolved_at,omitempty"`
}

const maxFrictionText = 2000 // bytes of text and of evidence

var (
	frictionQuoted = regexp.MustCompile("\"[^\"]*\"|'[^']*'|`[^`]*`")
	frictionList   = regexp.MustCompile(`\[[^\[\]]*\]`)
	frictionPath   = regexp.MustCompile(`(?:[A-Za-z]:)?(?:[\w.~-]*[/\\])+[\w.~-]*`)
	frictionNumber = regexp.MustCompile(`\b[0-9a-fA-F]{8,}\b|\d+(?:\.\d+)?`)
	frictionSpace  = regexp.MustCompile(`\s+`)
)

// FrictionSignature removes what differs between repeats of one problem: quoted values,
// lists, paths, hashes and numbers.
func FrictionSignature(scope, text string) string {
	s := frictionQuoted.ReplaceAllString(text, "Q")
	s = frictionList.ReplaceAllString(s, "L")
	s = frictionPath.ReplaceAllString(s, "P")
	s = frictionNumber.ReplaceAllString(s, "N")
	s = strings.ToLower(strings.TrimSpace(frictionSpace.ReplaceAllString(s, " ")))
	return scope + ":" + clipBytes(s, 160)
}

func clipBytes(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return strings.ToValidUTF8(s[:n], "")
}

const frictionCols = `id, campaign_id, source, kind, signature, tool, text, evidence, COALESCE(about_id, 0),
	submissions_json, hits, status, resolution, first_seen, last_seen, COALESCE(resolved_at, '')`

func scanFriction(row interface{ Scan(dest ...any) error }) (Friction, error) {
	var f Friction
	var subs string
	if err := row.Scan(&f.ID, &f.CampaignID, &f.Source, &f.Kind, &f.Signature, &f.Tool, &f.Text, &f.Evidence, &f.AboutID,
		&subs, &f.Hits, &f.Status, &f.Resolution, &f.FirstSeen, &f.LastSeen, &f.ResolvedAt); err != nil {
		return f, err
	}
	return f, json.Unmarshal([]byte(subs), &f.Submissions)
}

// RecordFriction stores f, or counts it on the row with the same signature. A submission counts once per
// signature however often its result is read; counted is false for such a repeat. A resolved problem that
// comes back is open again.
func (d *DB) RecordFriction(ctx context.Context, f Friction) (out Friction, counted bool, err error) {
	if f.Source != FrictionEngine && f.Source != FrictionAgent {
		return out, false, fmt.Errorf("friction source %q must be engine or agent", f.Source)
	}
	if !slices.Contains(FrictionKinds, f.Kind) {
		return out, false, fmt.Errorf("friction kind %q must be one of %s", f.Kind, strings.Join(FrictionKinds, ", "))
	}
	f.Text, f.Evidence = strings.TrimSpace(f.Text), strings.TrimSpace(f.Evidence)
	if f.Text == "" || f.Signature == "" {
		return out, false, errors.New("friction needs a text and a signature")
	}
	f.Text, f.Evidence = clipBytes(f.Text, maxFrictionText), clipBytes(f.Evidence, maxFrictionText)
	err = d.WithTx(ctx, func(conn *sql.Conn) error {
		now := nowUTC()
		var about any
		if f.AboutID != 0 {
			var campaign string
			err := conn.QueryRowContext(ctx, `SELECT campaign_id FROM campaign_frictions WHERE id = ?`, f.AboutID).Scan(&campaign)
			if errors.Is(err, sql.ErrNoRows) || err == nil && campaign != "" && campaign != f.CampaignID {
				return fmt.Errorf("friction %d does not exist in this campaign", f.AboutID)
			}
			if err != nil {
				return err
			}
			about = f.AboutID
		}
		prev, err := scanFriction(conn.QueryRowContext(ctx, `SELECT `+frictionCols+` FROM campaign_frictions
			WHERE campaign_id = ? AND source = ? AND signature = ?`, f.CampaignID, f.Source, f.Signature))
		if err != nil && !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		if err == nil {
			for _, s := range f.Submissions {
				if slices.Contains(prev.Submissions, s) {
					out = prev
					return nil
				}
			}
		}
		// Every ID stays, or the re-scan at the end of a campaign would count the dropped ones again.
		subs, merr := json.Marshal(append(append([]string{}, prev.Submissions...), f.Submissions...))
		if merr != nil {
			return merr
		}
		if errors.Is(err, sql.ErrNoRows) {
			out, err = scanFriction(conn.QueryRowContext(ctx, `
				INSERT INTO campaign_frictions (campaign_id, source, kind, signature, tool, text, evidence, about_id, submissions_json, first_seen, last_seen)
				VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING `+frictionCols,
				f.CampaignID, f.Source, f.Kind, f.Signature, f.Tool, f.Text, f.Evidence, about, string(subs), now, now))
		} else {
			out, err = scanFriction(conn.QueryRowContext(ctx, `
				UPDATE campaign_frictions SET hits = hits + 1, text = ?, evidence = ?, about_id = COALESCE(?, about_id),
					submissions_json = ?, last_seen = ?, status = 'open', resolved_at = NULL
				WHERE id = ? RETURNING `+frictionCols, f.Text, f.Evidence, about, string(subs), now, prev.ID))
		}
		counted = err == nil
		return err
	})
	return out, counted, err
}

// ListFrictions returns the frictions of one campaign, or of the whole ledger when campaignID is empty. A
// ledger from before schema 8 has none: read-only audits never migrate it.
func (d *DB) ListFrictions(ctx context.Context, campaignID string) ([]Friction, error) {
	var n int
	if err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'campaign_frictions'`).Scan(&n); err != nil {
		return nil, err
	}
	if n == 0 {
		return nil, nil
	}
	rows, err := d.sql.QueryContext(ctx, `SELECT `+frictionCols+` FROM campaign_frictions
		WHERE ? = '' OR campaign_id = ? ORDER BY id`, campaignID, campaignID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Friction
	for rows.Next() {
		f, err := scanFriction(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, rows.Err()
}

// ResolveFriction closes a friction. The resolution names the fix or the check that proves it.
func (d *DB) ResolveFriction(ctx context.Context, id int64, resolution string) (Friction, error) {
	resolution = strings.TrimSpace(resolution)
	if resolution == "" {
		return Friction{}, errors.New("a resolution is required: name the fix or the check that proves it")
	}
	f, err := scanFriction(d.sql.QueryRowContext(ctx, `
		UPDATE campaign_frictions SET status = 'resolved', resolution = ?, resolved_at = ? WHERE id = ? RETURNING `+frictionCols,
		clipBytes(resolution, maxFrictionText), nowUTC(), id))
	if errors.Is(err, sql.ErrNoRows) {
		return f, fmt.Errorf("friction %d does not exist", id)
	}
	return f, err
}
