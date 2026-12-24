package main

import (
	"context"
	"flag"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

type gcCampaignReport struct {
	Campaign       string `json:"campaign"`
	RemovedEntries int    `json:"removed_entries"`
	ReclaimedBytes int64  `json:"reclaimed_bytes"`
}

type ctlGCReport struct {
	Root           string             `json:"root,omitempty"`
	DBPath         string             `json:"db_path"`
	DryRun         bool               `json:"dry_run"`
	StoreGC        store.GCReport     `json:"store_gc"`
	Campaigns      []gcCampaignReport `json:"campaigns,omitempty"`
	TotalReclaimed int64              `json:"total_reclaimed_bytes"`
}

func isPreservedEvalArtifact(rel string) bool {
	base := filepath.Base(rel)
	switch base {
	case "recording.jsonl", "attribution.jsonl", "optimize-summary.json", "VERDICT.md":
		return true
	}
	return false
}

func cleanClosedCampaignEvalDir(evalDir string, dryRun bool) (int, int64, error) {
	if _, err := os.Stat(evalDir); err != nil {
		if os.IsNotExist(err) {
			return 0, 0, nil
		}
		return 0, 0, err
	}
	entries, err := os.ReadDir(evalDir)
	if err != nil {
		return 0, 0, err
	}
	removed := 0
	var reclaimed int64
	for _, e := range entries {
		name := e.Name()
		if isPreservedEvalArtifact(name) {
			continue
		}
		full := filepath.Join(evalDir, name)
		var sz int64
		_ = filepath.WalkDir(full, func(_ string, d fs.DirEntry, werr error) error {
			if werr == nil && !d.IsDir() {
				if info, ierr := d.Info(); ierr == nil {
					sz += info.Size()
				}
			}
			return nil
		})
		if !dryRun {
			if err := os.RemoveAll(full); err != nil {
				return removed, reclaimed, err
			}
		}
		removed++
		reclaimed += sz
	}
	return removed, reclaimed, nil
}

func cmdGC(args []string) error {
	fs := flag.NewFlagSet("gc", flag.ContinueOnError)
	root := fs.String("root", "", "campaign root directory (defaults to dirname(--db) when campaigns.db)")
	dbPath := fs.String("db", "", "SQLite database path (defaults to <root>/campaigns.db)")
	retention := fs.Int("retention-days", 7, "days of probe_events and terminal scheduler_jobs to keep (0 prunes all)")
	dryRun := fs.Bool("dry-run", false, "estimate reclaimable rows and scratch artifacts without deleting")
	if err := fs.Parse(args); err != nil {
		return err
	}

	resolvedRoot := strings.TrimSpace(*root)
	resolvedDB := strings.TrimSpace(*dbPath)
	if resolvedDB == "" && resolvedRoot != "" {
		resolvedDB = filepath.Join(resolvedRoot, "campaigns.db")
	}
	if resolvedRoot == "" && resolvedDB != "" && filepath.Base(resolvedDB) == "campaigns.db" {
		resolvedRoot = filepath.Dir(resolvedDB)
	}
	if resolvedDB == "" {
		return fmt.Errorf("usage: karsi-ctl gc --root <campaign-root> | --db <sqlite-db> [--retention-days 7] [--dry-run]")
	}

	db, err := openDB(resolvedDB)
	if err != nil {
		return err
	}
	defer db.Close()

	ctx := context.Background()
	out := ctlGCReport{
		Root:   resolvedRoot,
		DBPath: resolvedDB,
		DryRun: *dryRun,
	}

	if resolvedRoot != "" {
		ids, lerr := db.ListCampaignIDs(ctx)
		if lerr == nil {
			for _, cid := range ids {
				c, cerr := db.GetCampaign(ctx, cid)
				if cerr != nil || c.State != "closed" {
					continue
				}
				evalDir := filepath.Join(resolvedRoot, cid, "eval")
				cnt, bytesFreed, gerr := cleanClosedCampaignEvalDir(evalDir, *dryRun)
				if gerr != nil {
					return gerr
				}
				if cnt > 0 {
					out.Campaigns = append(out.Campaigns, gcCampaignReport{
						Campaign:       cid,
						RemovedEntries: cnt,
						ReclaimedBytes: bytesFreed,
					})
					out.TotalReclaimed += bytesFreed
				}
			}
		}
	}

	sgc, err := db.VacuumAndPruneTelemetry(ctx, *retention, *dryRun)
	if err != nil {
		return err
	}
	out.StoreGC = sgc
	out.TotalReclaimed += sgc.ReclaimedBytes
	return printJSON(out)
}
