package search

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestLedgerExcludesGPULockWaitFromBudgetAndWall(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	devIdx := 4400 + int(lifecycleDevice.Add(1))
	root := t.TempDir()
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	basePath := filepath.Join(root, "base.c")
	if err := os.WriteFile(basePath, []byte("int f(int x){return x;}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	maxGPU := int64(1)
	maxWall := int64(2)
	l, err := campaign.StartLedger(ctx, db, campaign.StartOptions{
		ID:           "lock-test",
		Dir:          filepath.Join(root, "lock-test"),
		BaselinePath: basePath,
		ConfigJSON:   "{}",
		SealFiles:    []string{basePath},
		Budget: campaign.Budget{
			MaxGPUSeconds:  &maxGPU,
			MaxWallSeconds: &maxWall,
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	sha, ext, err := l.StoreSourceRole(ctx, basePath, "candidate")
	if err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID:   "lock-test",
		DedupKey:     "k-lock-1",
		Purpose:      campaign.PurposeScore,
		ParentID:     "root",
		SourceSHA256: sha,
		SourceExt:    ext,
		CasesJSON:    "[0]",
	})
	if err != nil {
		t.Fatal(err)
	}
	// Hold isolated GPU slot externally for 700ms, far above the 250ms below, because a loaded machine starts the worker late, so RunWorker blocks on LockDevice.
	_, unlockExt, err := adapter.LockDevice(ctx, devIdx)
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		time.Sleep(700 * time.Millisecond)
		unlockExt()
	}()
	if err := l.RunWorker(ctx, "job-1", func(rctx context.Context, s store.Submission, src string) (campaign.Evaluation, error) {
		_, unlock, lerr := adapter.LockDevice(rctx, devIdx)
		if lerr != nil {
			return campaign.Evaluation{}, lerr
		}
		defer unlock()
		time.Sleep(60 * time.Millisecond)
		return campaign.Evaluation{
			SubmissionOutcome: store.SubmissionOutcome{
				State:      store.SubmissionDone,
				ResultJSON: `{"verdict":"NO_GAIN"}`,
			},
		}, nil
	}); err != nil {
		t.Fatal(err)
	}
	got, err := db.GetSubmission(ctx, sub.ID)
	if err != nil {
		t.Fatal(err)
	}
	if got.State != store.SubmissionDone {
		t.Fatalf("submission failed or timed out: state=%s reason=%s", got.State, got.Reason)
	}
	if got.GPULockWaitMillis < 250 {
		t.Fatalf("expected GPULockWaitMillis >= 250, got %d (gpu_ms=%d)", got.GPULockWaitMillis, got.GPUMillis)
	}
	if got.GPUMillis >= 250 {
		t.Fatalf("expected net GPUMillis < 250 (excluding lock wait), got %d (wait=%d)", got.GPUMillis, got.GPULockWaitMillis)
	}
	u, err := db.GetCampaignUsage(ctx, "lock-test")
	if err != nil {
		t.Fatal(err)
	}
	if u.GPULockWaitMillis < 250 || u.GPUMillis >= 250 {
		t.Fatalf("unexpected usage: %+v", u)
	}
}
