package store

import (
	"context"
	"path/filepath"
	"slices"
	"testing"
)

func TestQueuedSubmissionPriorityOrderAndConfirmBypassBudget(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(filepath.Join(t.TempDir(), "campaigns.db"))
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer db.Close()

	if err := db.CreateCampaign(ctx, Campaign{ID: "prio-c1"}); err != nil {
		t.Fatalf("CreateCampaign: %v", err)
	}
	maxGPU := int64(1000)
	if err := db.CreateCampaignContract(ctx, CampaignContract{
		CampaignID:     "prio-c1",
		ConfigJSON:     "{}",
		BaselineSHA256: "base",
		MaxGPUMillis:   &maxGPU,
	}); err != nil {
		t.Fatalf("CreateCampaignContract: %v", err)
	}

	enqueue := func(key, purpose, family string) Submission {
		t.Helper()
		sub, created, rerr := db.ReserveSubmission(ctx, Submission{
			CampaignID:   "prio-c1",
			DedupKey:     key,
			Purpose:      purpose,
			Family:       family,
			SourceSHA256: "sha-" + key,
			SourceExt:    ".py",
		})
		if rerr != nil || !created {
			t.Fatalf("ReserveSubmission(%s): created=%v err=%v", key, created, rerr)
		}
		return sub
	}

	ablate1 := enqueue("k-ablate-1", "ablate", "general")
	quick1 := enqueue("k-quick-1", "quick", "general")
	score1 := enqueue("k-score-1", "score", "tiling")
	synth1 := enqueue("k-synth-1", "score", "bucket_router_synthesis")
	score2 := enqueue("k-score-2", "score", "fusion")
	quick2 := enqueue("k-quick-2", "quick", "general")
	confirm1 := enqueue("k-confirm-1", PurposeConfirm, "bucket_router_synthesis")

	want := []string{confirm1.ID, synth1.ID, score1.ID, score2.ID, quick1.ID, quick2.ID, ablate1.ID}

	queued, err := db.ListQueuedByPriority(ctx, "prio-c1")
	if err != nil {
		t.Fatalf("ListQueuedByPriority: %v", err)
	}
	gotListed := make([]string, len(queued))
	for i, s := range queued {
		gotListed[i] = s.ID
	}
	if !slices.Equal(gotListed, want) {
		t.Fatalf("ListQueuedByPriority order mismatch:\n got: %v\nwant: %v", gotListed, want)
	}

	var gotClaimed []string
	for {
		sub, ok, cerr := db.ClaimNextSubmission(ctx, "prio-c1", "job-1")
		if cerr != nil {
			t.Fatalf("ClaimNextSubmission: %v", cerr)
		}
		if !ok {
			break
		}
		gotClaimed = append(gotClaimed, sub.ID)
	}
	if !slices.Equal(gotClaimed, want) {
		t.Fatalf("ClaimNextSubmission order mismatch:\n got: %v\nwant: %v", gotClaimed, want)
	}

	// Queue quick before confirm while budget remains, then finish score1 so GPU budget is exhausted:
	// confirm must still be claimed first without being voided or delayed behind quick.
	qLate := enqueue("k-quick-late", "quick", "general")
	cLate := enqueue("k-confirm-late", PurposeConfirm, "general")
	if _, err := db.FinishSubmission(ctx, score1.ID, SubmissionOutcome{
		State:     SubmissionDone,
		GPUMillis: 1200,
	}); err != nil {
		t.Fatalf("FinishSubmission: %v", err)
	}

	first, ok, err := db.ClaimNextSubmission(ctx, "prio-c1", "job-2")
	if err != nil || !ok {
		t.Fatalf("ClaimNextSubmission confirm under exhausted budget: ok=%v err=%v", ok, err)
	}
	if first.ID != cLate.ID {
		t.Fatalf("expected confirm %s to preempt quick %s under exhausted budget, got %s", cLate.ID, qLate.ID, first.ID)
	}
	_, ok, err = db.ClaimNextSubmission(ctx, "prio-c1", "job-2")
	if err != nil || ok {
		t.Fatalf("expected remaining quick to be voided under exhausted budget, got ok=%v err=%v", ok, err)
	}
	qAfter, err := db.GetSubmission(ctx, qLate.ID)
	if err != nil {
		t.Fatalf("GetSubmission: %v", err)
	}
	if qAfter.State != SubmissionVoid {
		t.Fatalf("expected quick %s to be void after budget exhaustion, got %s", qLate.ID, qAfter.State)
	}
}
