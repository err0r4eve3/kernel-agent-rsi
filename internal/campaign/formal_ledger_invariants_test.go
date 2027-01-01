package campaign

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func reserveSealedSubmission(t *testing.T, ctx context.Context, l *Ledger, path, purpose string) store.Submission {
	t.Helper()
	sha, ext, err := l.StoreSourceRole(ctx, path, "candidate")
	if err != nil {
		t.Fatalf("StoreSourceRole: %v", err)
	}
	if err := l.SealFiles(ctx, l.SourcePath(sha, ext)); err != nil {
		t.Fatalf("SealFiles: %v", err)
	}
	s, _, err := l.DB.ReserveSubmission(ctx, store.Submission{
		CampaignID:   l.ID,
		DedupKey:     purpose + "|" + sha,
		Purpose:      purpose,
		SourceSHA256: sha,
		SourceExt:    ext,
		CasesJSON:    "[]",
	})
	if err != nil {
		t.Fatalf("ReserveSubmission: %v", err)
	}
	return s
}

func TestLedgerFormalBudgetAndConfirmExemptionInvariants(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "formal.sqlite"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	base := write(t, filepath.Join(dir, "base.py"), "k = 0\n")
	judge := write(t, filepath.Join(dir, "judge.py"), "j = 1\n")
	oneSec := int64(1)
	twoSec := int64(2)
	_, err = StartLedger(ctx, db, StartOptions{
		ID:           "formal-c1",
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
	l, contract, err := OpenLedger(ctx, db, filepath.Join(dir, "camp"), "formal-c1")
	if err != nil {
		t.Fatalf("OpenLedger: %v", err)
	}

	wall260 := int64(260)
	contract.MaxWallMillis = &wall260

	// 1. Confirm runs are always unbounded, even when wall/GPU budgets are finite.
	_, bounded, err := l.TimeLeft(ctx, contract, store.PurposeConfirm)
	if err != nil || bounded {
		t.Fatalf("expected PurposeConfirm to be unbounded, got bounded=%v err=%v", bounded, err)
	}

	// 2. Real cross-goroutine POSIX flock wait time does not consume net TimeLeft.
	src1 := write(t, filepath.Join(dir, "k1.py"), "k = 1\n")
	sub1 := reserveSealedSubmission(t, ctx, l, src1, PurposeQuick)
	_, unlockHolder, err := proc.LockSlot(context.Background(), "formal-slot-1")
	if err != nil {
		t.Fatalf("LockSlot holder: %v", err)
	}
	waitCtx := proc.WithLockContendedHook(ctx, func(string) { time.AfterFunc(220*time.Millisecond, unlockHolder) })
	ev1, err := l.evalOne(waitCtx, contract, sub1, func(runCtx context.Context, _ store.Submission, _ string) (Evaluation, error) {
		_, unlockEval, lerr := proc.LockSlot(runCtx, "formal-slot-1")
		if lerr != nil {
			return Evaluation{}, lerr
		}
		defer unlockEval()
		time.Sleep(60 * time.Millisecond) // 280ms gross > 260ms cap, but ~60ms net < 260ms cap!
		return Evaluation{
			SubmissionOutcome: store.SubmissionOutcome{
				State:      store.SubmissionDone,
				GPUMillis:  60,
				ResultJSON: `{"verdict":"PASS_FASTER"}`,
			},
		}, nil
	})
	if err != nil {
		t.Fatalf("evalOne s01: %v", err)
	}
	if ev1.State != store.SubmissionDone || ev1.GPULockWaitMillis < 150 {
		t.Fatalf("expected lock-wait-excluded evaluation to succeed with recorded wait, got state=%q wait=%dms reason=%q",
			ev1.State, ev1.GPULockWaitMillis, ev1.Reason)
	}

	// 3. Overrunning remaining net wall budget truncates non-confirm submission to void.
	src2 := write(t, filepath.Join(dir, "k2.py"), "k = 2\n")
	sub2 := reserveSealedSubmission(t, ctx, l, src2, PurposeScore)
	ev2, err := l.evalOne(ctx, contract, sub2, func(runCtx context.Context, _ store.Submission, _ string) (Evaluation, error) {
		select {
		case <-runCtx.Done():
			return Evaluation{}, runCtx.Err()
		case <-time.After(600 * time.Millisecond):
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone}}, nil
		}
	})
	if err != nil {
		t.Fatalf("evalOne s02: %v", err)
	}
	if ev2.State != store.SubmissionVoid {
		t.Fatalf("expected budget overrun to truncate to void, got state=%q reason=%q", ev2.State, ev2.Reason)
	}
}
