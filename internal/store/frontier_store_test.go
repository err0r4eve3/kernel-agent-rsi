package store

import (
	"context"
	"sync"
	"testing"
)

func TestFrontierStorePairsEdgesPlaybookAndContextBudget(t *testing.T) {
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer db.Close()

	// Verify schema version matches SchemaVersion (>= 2).
	var ver int
	if err := db.Raw().QueryRow("PRAGMA user_version;").Scan(&ver); err != nil || ver != SchemaVersion || ver < 2 {
		t.Fatalf("expected user_version=%d (>=2), got %d (err=%v)", SchemaVersion, ver, err)
	}

	// Slow-fast contrast pair.
	if _, err := db.SaveSlowFastPair(ctx, SlowFastPair{
		CampaignID:    "c1",
		BottleneckTag: "lds_residency",
		ArchTag:       "warp64",
		BeforeSlice:   "__shared__ float buf[16384];",
		AfterSlice:    "__shared__ float buf[8192];",
		DiffHunk:      "- buf[16384]\n+ buf[8192]",
		SOLDelta:      0.18,
		SpeedupPct:    21.5,
		Verified:      true,
	}); err != nil {
		t.Fatalf("SaveSlowFastPair failed: %v", err)
	}

	// Experience edges (including negative pitfall).
	if _, err := db.AddExperienceEdge(ctx, ExperienceEdge{
		CampaignID:    "c1",
		BottleneckTag: "lds_residency",
		Strategy:      "r4_tile_unroll",
		Outcome:       "loss",
		FailClass:     "reg_spill",
		SOLDelta:      -0.09,
	}); err != nil {
		t.Fatalf("AddExperienceEdge failed: %v", err)
	}

	// ACE incremental playbook: duplicate add must merge idempotently and bump helpful_count.
	if err := db.ApplyPlaybookDeltas(ctx, []PlaybookDelta{
		{Action: "add", ID: "b1", Scope: "c1", Section: "memory", Content: "Keep LDS <= 32 KiB per CTA for dual-CTA residency"},
		{Action: "add", ID: "b1-dup", Scope: "c1", Section: "memory", Content: "  keep   LDS <= 32 KiB per CTA for dual-CTA residency "},
		{Action: "add", ID: "b2", Scope: "c1", Section: "tile", Content: "Try R=4 output reuse unconditionally"},
		{Action: "bump_harmful", ID: "b2"},
		{Action: "bump_harmful", ID: "b2"},
	}); err != nil {
		t.Fatalf("ApplyPlaybookDeltas failed: %v", err)
	}

	bullets, err := db.ListActivePlaybookBullets(ctx, "c1", 10)
	if err != nil || len(bullets) != 2 {
		t.Fatalf("expected 2 deduplicated bullets, got %d (err=%v)", len(bullets), err)
	}
	if bullets[0].ID != "b1" || bullets[0].HelpfulCount != 2 {
		t.Fatalf("expected merged b1 with helpful=2 first, got %+v", bullets[0])
	}

	// Grow-and-refine pruning must deactivate b2 (helpful=1, harmful=2 => 1-4 = -3 < 0).
	pruned, err := db.PrunePlaybook(ctx, "c1", 10, 2)
	if err != nil || pruned != 1 {
		t.Fatalf("expected 1 pruned bullet, got %d (err=%v)", pruned, err)
	}

	// Active context assembly must strictly obey MaxBytes.
	res, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		CampaignID:    "c1",
		BottleneckTag: "lds_residency",
		ArchTag:       "warp64",
		Scope:         "c1",
		MaxBytes:      180,
		MaxPairs:      2,
		MaxPitfalls:   2,
		MaxBullets:    4,
	})
	if err != nil {
		t.Fatalf("AssembleActiveContext failed: %v", err)
	}
	if res.BytesUsed > 180 {
		t.Fatalf("AssembleActiveContext exceeded MaxBytes=180: used %d", res.BytesUsed)
	}
	if res.PairsIncluded != 1 {
		t.Fatalf("expected 1 slow-fast pair included, got %+v", res)
	}

	// Concurrent write safety check (-race).
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = db.AddExperienceEdge(ctx, ExperienceEdge{
				CampaignID:    "c1",
				BottleneckTag: "concurrent",
				Strategy:      "vec4",
				Outcome:       "gain",
				SOLDelta:      0.02,
			})
		}()
	}
	wg.Wait()
}
