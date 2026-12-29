package campaign

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestPromotedScoreSurvivesWallExpiryButRespectsGPUCeiling(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "grace.sqlite"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	base := write(t, filepath.Join(dir, "base.py"), "k = 0\n")
	judge := write(t, filepath.Join(dir, "judge.py"), "j = 1\n")
	oneSec := int64(1)
	twoSec := int64(2)
	_, err = StartLedger(ctx, db, StartOptions{
		ID:           "grace-c1",
		Dir:          filepath.Join(dir, "camp"),
		BaselinePath: base,
		SealFiles:    []string{judge},
		ConfigJSON:   "{}",
		Budget: Budget{
			MaxWallSeconds: &oneSec,
			MaxGPUSeconds:  &twoSec,
		},
	})
	if err != nil {
		t.Fatalf("StartLedger: %v", err)
	}
	l, contract, err := OpenLedger(ctx, db, filepath.Join(dir, "camp"), "grace-c1")
	if err != nil {
		t.Fatalf("OpenLedger: %v", err)
	}

	src := write(t, filepath.Join(dir, "k_win.py"), "k = 42\n")
	quickSub := reserveSealedSubmission(t, ctx, l, src, PurposeQuick)
	if _, err := l.DB.FinishSubmission(ctx, quickSub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  60,
		ResultJSON: `{"verdict":"PASS_FASTER","all_cases":true}`,
	}); err != nil {
		t.Fatalf("FinishSubmission quick: %v", err)
	}

	promotedScore, _, err := l.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID:   l.ID,
		DedupKey:     "score|" + quickSub.SourceSHA256,
		Purpose:      PurposeScore,
		SourceSHA256: quickSub.SourceSHA256,
		SourceExt:    quickSub.SourceExt,
		CasesJSON:    "[]",
		ExemptReason: "auto_promote_quick",
	})
	if err != nil {
		t.Fatalf("ReserveSubmission promoted score: %v", err)
	}

	// Even after MaxWallMillis has expired (1ms), ClaimNextSubmission claims the promoted score
	// and evalOne lets it finish under ScoreWallCompletionGrace.
	wallExpired := int64(1)
	contract.MaxWallMillis = &wallExpired
	time.Sleep(5 * time.Millisecond)
	claimed, ok, err := l.DB.ClaimNextSubmission(ctx, l.ID, "w-grace-1")
	if err != nil || !ok || claimed.ID != promotedScore.ID {
		t.Fatalf("expected promoted score to be claimed after wall expiry, got ok=%v id=%q err=%v", ok, claimed.ID, err)
	}
	evDone, err := l.evalOne(ctx, contract, claimed, func(runCtx context.Context, _ store.Submission, _ string) (Evaluation, error) {
		select {
		case <-runCtx.Done():
			return Evaluation{}, runCtx.Err()
		case <-time.After(120 * time.Millisecond):
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone, GPUMillis: 120}}, nil
		}
	})
	if err != nil {
		t.Fatalf("evalOne promoted score: %v", err)
	}
	if evDone.State != store.SubmissionDone {
		t.Fatalf("expected promoted score to complete under wall completion grace, got state=%q reason=%q", evDone.State, evDone.Reason)
	}

	// Explicit MaxGPUMillis cap must still truncate a promoted score when GPU budget runs out.
	tightGPU := int64(90) // 60ms already spent by quickSub -> 30ms left
	contract.MaxGPUMillis = &tightGPU
	evCapped, err := l.evalOne(ctx, contract, claimed, func(runCtx context.Context, _ store.Submission, _ string) (Evaluation, error) {
		select {
		case <-runCtx.Done():
			return Evaluation{}, runCtx.Err()
		case <-time.After(150 * time.Millisecond):
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone, GPUMillis: 150}}, nil
		}
	})
	if err != nil {
		t.Fatalf("evalOne promoted score under tight GPU cap: %v", err)
	}
	if evCapped.State != store.SubmissionVoid {
		t.Fatalf("expected explicit MaxGPUMillis cap to truncate promoted score to void, got state=%q", evCapped.State)
	}
}
