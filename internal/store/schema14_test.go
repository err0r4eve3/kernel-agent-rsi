package store

import (
	"context"
	"path/filepath"
	"testing"
)

func TestSchema14FillsThePairFamilyFromItsTrajectory(t *testing.T) {
	ctx := context.Background()
	p := filepath.Join(t.TempDir(), "v13.db")
	db, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaign(ctx, Campaign{ID: "c"}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.SaveSlowFastPair(ctx, SlowFastPair{CampaignID: "c", BottleneckTag: "b", BeforeSlice: "x", AfterSlice: "y", DiffHunk: "d", ArchTag: "sm_89", Verified: true, Active: true, MonotoneAllShapes: true, MonotoneChecked: true}); err != nil {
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

	ro, err := OpenReadOnly(p)
	if err != nil {
		t.Fatal(err)
	}
	if pairs, err := ro.QuerySlowFastPairs(ctx, "c", "", "", 5); err != nil || len(pairs) != 1 {
		t.Errorf("a sealed schema 13 ledger is unreadable: %v %v", pairs, err)
	}
	ro.Close()

	if db, err = Open(p); err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	pairs, err := db.QuerySlowFastPairs(ctx, "c", "", "", 5)
	if err != nil || len(pairs) != 1 || pairs[0].Family != "tiling" {
		t.Errorf("after the migration: %+v %v", pairs, err)
	}
}
