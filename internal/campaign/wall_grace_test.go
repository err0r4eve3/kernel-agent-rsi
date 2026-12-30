package campaign

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestPromotedScoreSurvivesWallAndGPUBudgetExpiry(t *testing.T) {
	t.Parallel()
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
		GPUMillis:  2500, // already exceeds MaxGPUSeconds (2s)
		ResultJSON: `{"verdict":"PASS_FASTER","all_cases":true}`,
	}); err != nil {
		t.Fatalf("FinishSubmission quick: %v", err)
	}

	// Wait until the real DB MaxWallSeconds (1s) is genuinely exceeded, not just a local copy.
	time.Sleep(1050 * time.Millisecond)

	promotedScore, _, err := l.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID:   l.ID,
		DedupKey:     "score|" + quickSub.SourceSHA256,
		Purpose:      PurposeScore,
		SourceSHA256: quickSub.SourceSHA256,
		SourceExt:    quickSub.SourceExt,
		CasesJSON:    "[]",
		ExemptReason: store.ExemptAutoPromoteQuick,
	})
	if err != nil {
		t.Fatalf("ReserveSubmission promoted score past GPU+wall cap: %v", err)
	}
	claimed, ok, err := l.DB.ClaimNextSubmission(ctx, l.ID, "w-grace-1")
	if err != nil || !ok || claimed.ID != promotedScore.ID {
		t.Fatalf("expected promoted score to be claimed after GPU+wall expiry, got ok=%v id=%q err=%v", ok, claimed.ID, err)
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
		t.Fatalf("expected promoted score to complete past GPU+wall expiry, got state=%q reason=%q", evDone.State, evDone.Reason)
	}

	preFinishScore, _, err := l.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID:   l.ID,
		DedupKey:     "score|prefinish|" + quickSub.SourceSHA256,
		Purpose:      PurposeScore,
		SourceSHA256: quickSub.SourceSHA256,
		SourceExt:    quickSub.SourceExt,
		CasesJSON:    "[]",
		QuotaExempt:  true,
		ExemptReason: store.ExemptPreFinishQuick,
	})
	if err != nil {
		t.Fatalf("ReserveSubmission pre_finish_quick past GPU+wall cap: %v", err)
	}
	claimedPre, ok, err := l.DB.ClaimNextSubmission(ctx, l.ID, "w-grace-2")
	if err != nil || !ok || claimedPre.ID != preFinishScore.ID {
		t.Fatalf("expected pre_finish_quick to be claimed after GPU+wall expiry, got ok=%v id=%q err=%v", ok, claimedPre.ID, err)
	}
	evPre, err := l.evalOne(ctx, contract, claimedPre, func(runCtx context.Context, _ store.Submission, _ string) (Evaluation, error) {
		select {
		case <-runCtx.Done():
			return Evaluation{}, runCtx.Err()
		case <-time.After(120 * time.Millisecond):
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone, GPUMillis: 120}}, nil
		}
	})
	if err != nil || evPre.State != store.SubmissionDone {
		t.Fatalf("expected pre_finish_quick to complete past GPU+wall expiry, got state=%q err=%v", evPre.State, err)
	}

	// Non-exempt external submissions must still be refused when GPU budget is exhausted.
	if _, _, err := l.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID:   l.ID,
		DedupKey:     "quick|new|" + quickSub.SourceSHA256,
		Purpose:      PurposeQuick,
		SourceSHA256: quickSub.SourceSHA256,
		SourceExt:    quickSub.SourceExt,
		CasesJSON:    "[]",
	}); !errors.Is(err, store.ErrBudgetExhausted) {
		t.Fatalf("expected non-exempt quick past GPU cap to fail with ErrBudgetExhausted, got %v", err)
	}
	// Non-exempt manual score evaluated under an exhausted MaxGPUMillis cap must still truncate to void.
	manualScore := claimed
	manualScore.ExemptReason = ""
	manualScore.QuotaExempt = false
	evCapped, err := l.evalOne(ctx, contract, manualScore, func(runCtx context.Context, _ store.Submission, _ string) (Evaluation, error) {
		select {
		case <-runCtx.Done():
			return Evaluation{}, runCtx.Err()
		case <-time.After(120 * time.Millisecond):
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone, GPUMillis: 120}}, nil
		}
	})
	if err != nil {
		t.Fatalf("evalOne manual score under exhausted GPU cap: %v", err)
	}
	if evCapped.State != store.SubmissionVoid {
		t.Fatalf("expected non-exempt manual score under exhausted GPU cap to truncate to void, got state=%q", evCapped.State)
	}
}

// TestPromotedScoreSurvivesWallOnlyBudgetExpiry isolates the wall-clock grace branch while
// keeping GPU budget plentiful so GPU expiry cannot mask wall-clock enforcement.
func TestPromotedScoreSurvivesWallOnlyBudgetExpiry(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "wall-only.sqlite"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	base := write(t, filepath.Join(dir, "base.py"), "k = 0\n")
	judge := write(t, filepath.Join(dir, "judge.py"), "j = 1\n")
	oneSec := int64(1)
	plentyGPU := int64(60)
	_, err = StartLedger(ctx, db, StartOptions{
		ID:           "grace-wall-only",
		Dir:          filepath.Join(dir, "camp"),
		BaselinePath: base,
		SealFiles:    []string{judge},
		ConfigJSON:   "{}",
		Budget: Budget{
			MaxWallSeconds: &oneSec,
			MaxGPUSeconds:  &plentyGPU,
		},
	})
	if err != nil {
		t.Fatalf("StartLedger: %v", err)
	}
	l, contract, err := OpenLedger(ctx, db, filepath.Join(dir, "camp"), "grace-wall-only")
	if err != nil {
		t.Fatalf("OpenLedger: %v", err)
	}

	src := write(t, filepath.Join(dir, "k_win.py"), "k = 42\n")
	quickSub := reserveSealedSubmission(t, ctx, l, src, PurposeQuick)
	if _, err := l.DB.FinishSubmission(ctx, quickSub.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  50, // well below 60s GPU cap
		ResultJSON: `{"verdict":"PASS_FASTER","all_cases":true}`,
	}); err != nil {
		t.Fatalf("FinishSubmission quick: %v", err)
	}

	// Expire DB wall clock (1s) while GPU budget remains plentiful.
	time.Sleep(1050 * time.Millisecond)

	// Confirm non-exempt quick is rejected specifically due to wall-clock exhaustion.
	if _, _, err := l.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID:   l.ID,
		DedupKey:     "quick|wall-blocked|" + quickSub.SourceSHA256,
		Purpose:      PurposeQuick,
		SourceSHA256: quickSub.SourceSHA256,
		SourceExt:    quickSub.SourceExt,
		CasesJSON:    "[]",
	}); !errors.Is(err, store.ErrBudgetExhausted) || !strings.Contains(err.Error(), "wall clock") {
		t.Fatalf("expected wall-clock ErrBudgetExhausted, got %v", err)
	}

	// Promoted score must still reserve, claim, and complete under ScoreWallCompletionGrace.
	promoted, _, err := l.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID:   l.ID,
		DedupKey:     "score|wall-only|" + quickSub.SourceSHA256,
		Purpose:      PurposeScore,
		SourceSHA256: quickSub.SourceSHA256,
		SourceExt:    quickSub.SourceExt,
		CasesJSON:    "[]",
		ExemptReason: store.ExemptAutoPromoteQuick,
	})
	if err != nil {
		t.Fatalf("ReserveSubmission promoted score past wall-only cap: %v", err)
	}
	claimed, ok, err := l.DB.ClaimNextSubmission(ctx, l.ID, "w-wall-only")
	if err != nil || !ok || claimed.ID != promoted.ID {
		t.Fatalf("ClaimNextSubmission past wall-only cap: ok=%v id=%q err=%v", ok, claimed.ID, err)
	}
	evDone, err := l.evalOne(ctx, contract, claimed, func(runCtx context.Context, _ store.Submission, _ string) (Evaluation, error) {
		select {
		case <-runCtx.Done():
			return Evaluation{}, runCtx.Err()
		case <-time.After(120 * time.Millisecond):
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone, GPUMillis: 120}}, nil
		}
	})
	if err != nil || evDone.State != store.SubmissionDone {
		t.Fatalf("expected promoted score to complete past wall-only cap, got state=%q err=%v", evDone.State, err)
	}

	// Non-exempt manual score must truncate to void under wall-only exhaustion.
	manual := claimed
	manual.ExemptReason = ""
	manual.QuotaExempt = false
	evCapped, err := l.evalOne(ctx, contract, manual, func(runCtx context.Context, _ store.Submission, _ string) (Evaluation, error) {
		select {
		case <-runCtx.Done():
			return Evaluation{}, runCtx.Err()
		case <-time.After(120 * time.Millisecond):
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone, GPUMillis: 120}}, nil
		}
	})
	if err != nil || evCapped.State != store.SubmissionVoid {
		t.Fatalf("expected non-exempt manual score under wall-only cap to truncate to void, got state=%q err=%v", evCapped.State, err)
	}
}
