package store

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"
)

// schema13Ledger writes a ledger with one pair whose family only its trajectory knows.
func schema13Ledger(t *testing.T) string {
	t.Helper()
	ctx := context.Background()
	p := filepath.Join(t.TempDir(), "v13.db")
	db, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, Campaign{ID: "c"}); err != nil {
		t.Fatal(err)
	}
	if _, ok, _, err := admitPair(ctx, db, SlowFastPair{CampaignID: "c", BottleneckTag: "b", BeforeSlice: "x", AfterSlice: "y", DiffHunk: "d", ArchTag: "sm_89", Verified: true, Active: true, MonotoneAllShapes: true}); err != nil || !ok {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`INSERT INTO datarsi_trajectories (episode_id, campaign_id, chain_id, family, verdict, original_verdict, template_hash, difficulty_bucket, after_slice, diff_hunk, created_at)
		VALUES ('e', 'c', 'ch', 'tiling', 'GAIN', 'GAIN', 'h', 'b', 'y', 'd', '2026')`); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`ALTER TABLE slow_fast_pairs DROP COLUMN family; PRAGMA user_version = 13;`); err != nil {
		t.Fatal(err)
	}
	db.Close()
	return p
}

func TestSchema14FillsThePairFamilyFromItsTrajectory(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	p := schema13Ledger(t)

	ro, err := OpenReadOnly(p)
	if err != nil {
		t.Fatal(err)
	}
	if pairs, err := ro.QuerySlowFastPairs(ctx, "c", "", "", 5); err != nil || len(pairs) != 1 {
		t.Errorf("a sealed schema 13 ledger is unreadable: %v %v", pairs, err)
	}
	ro.Close()

	db, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	pairs, err := db.QuerySlowFastPairs(ctx, "c", "", "", 5)
	if err != nil || len(pairs) != 1 || pairs[0].Family != "tiling" {
		t.Errorf("after the migration: %+v %v", pairs, err)
	}
}

func TestSchema14SurvivesConcurrentOpens(t *testing.T) {
	t.Parallel()
	p := schema13Ledger(t)
	errs := make(chan error)
	const n = 8
	for range n {
		go func() {
			db, err := Open(p)
			if err == nil {
				err = db.Close()
			}
			errs <- err
		}()
	}
	for range n {
		if err := <-errs; err != nil {
			t.Error(err)
		}
	}
}

func TestSchema14LeavesNoHalfMigration(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	p := schema13Ledger(t)
	raw, err := sql.Open("sqlite", p)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	if _, err := raw.Exec(`CREATE TRIGGER stop BEFORE UPDATE ON slow_fast_pairs BEGIN SELECT RAISE(ABORT, 'stopped'); END;`); err != nil {
		t.Fatal(err)
	}
	if db, err := Open(p); err == nil {
		db.Close()
		t.Fatal("the migration did not reach the fill step")
	}
	if _, err := raw.Exec(`DROP TRIGGER stop;`); err != nil {
		t.Fatal(err)
	}
	db, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if pairs, err := db.QuerySlowFastPairs(ctx, "c", "", "", 5); err != nil || len(pairs) != 1 || pairs[0].Family != "tiling" {
		t.Errorf("a migration that failed once never fills the family: %+v %v", pairs, err)
	}
}
