package store

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func TestExtendCampaignBudgetActiveMonotonicAndRejectClosed(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dbPath := filepath.Join(t.TempDir(), "campaigns.db")
	db, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	if err := db.CreateCampaign(ctx, Campaign{ID: "ms-ext", State: "active"}); err != nil {
		t.Fatal(err)
	}
	initSubs := int64(2)
	initWall := int64(600_000)
	if err := db.CreateCampaignContract(ctx, CampaignContract{
		CampaignID:     "ms-ext",
		ConfigJSON:     "{}",
		BaselineSHA256: "bsha",
		MaxSubmissions: &initSubs,
		MaxWallMillis:  &initWall,
	}); err != nil {
		t.Fatal(err)
	}

	// Zero submissions: downward slice into stage 1 is allowed.
	s1Subs := int64(1)
	s1Wall := int64(300_000)
	got, err := db.ExtendCampaignBudget(ctx, "ms-ext", &s1Subs, nil, &s1Wall)
	if err != nil {
		t.Fatalf("slice before submissions failed: %v", err)
	}
	if got.MaxSubmissions == nil || *got.MaxSubmissions != 1 || got.MaxWallMillis == nil || *got.MaxWallMillis != 300_000 {
		t.Fatalf("unexpected stage1 contract: %+v", got)
	}

	// Insert one submission; quota is now full.
	_, created, err := db.ReserveSubmission(ctx, Submission{
		ID: "s0001", CampaignID: "ms-ext", DedupKey: "k1", Purpose: "score",
		ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "sha1",
	})
	if err != nil || !created {
		t.Fatalf("ReserveSubmission s0001: created=%v err=%v", created, err)
	}
	if _, _, err := db.ReserveSubmission(ctx, Submission{
		ID: "s0002", CampaignID: "ms-ext", DedupKey: "k2", Purpose: "score",
		ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "sha2",
	}); err == nil {
		t.Fatal("expected budget exhaustion on second submission before extend")
	}

	// After submission exists: lowering ceiling must fail.
	lowerWall := int64(200_000)
	if _, err := db.ExtendCampaignBudget(ctx, "ms-ext", nil, nil, &lowerWall); err == nil || !strings.Contains(err.Error(), "cannot lower") {
		t.Fatalf("expected downward edit rejected after submission, got: %v", err)
	}

	// Monotonic extension succeeds and is visible from a separate read/write connection.
	extSubs := int64(3)
	extWall := int64(900_000)
	extGPU := int64(450_000)
	if _, err := db.ExtendCampaignBudget(ctx, "ms-ext", &extSubs, &extGPU, &extWall); err != nil {
		t.Fatalf("monotonic extend failed: %v", err)
	}
	db2, err := Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db2.Close()
	c2, err := db2.GetCampaignContract(ctx, "ms-ext")
	if err != nil {
		t.Fatal(err)
	}
	if *c2.MaxSubmissions != 3 || *c2.MaxGPUMillis != 450_000 || *c2.MaxWallMillis != 900_000 {
		t.Fatalf("cross-connection contract mismatch: %+v", c2)
	}
	if _, created, err := db2.ReserveSubmission(ctx, Submission{
		ID: "s0002", CampaignID: "ms-ext", DedupKey: "k2", Purpose: "score",
		ParentID: "root", ParentSHA256: "bsha", SourceSHA256: "sha2",
	}); err != nil || !created {
		t.Fatalf("expected second submission allowed after extend: created=%v err=%v", created, err)
	}

	// Closed campaign must reject budget extension.
	reason := "finished"
	if err := db2.UpdateCampaignProgress(ctx, "ms-ext", nil, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	moreWall := int64(1_200_000)
	if _, err := db2.ExtendCampaignBudget(ctx, "ms-ext", nil, nil, &moreWall); err == nil || !strings.Contains(err.Error(), "closed") {
		t.Fatalf("expected closed campaign extend rejected, got: %v", err)
	}
}
