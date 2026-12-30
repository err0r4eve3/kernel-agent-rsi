package search

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestLiveSubmissionPhaseReportsWaitingGPU(t *testing.T) {
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ctx := context.Background()
	oc := &openCampaign{
		Ledger: &campaign.Ledger{ID: "camp", Dir: dir, DB: db},
	}
	sub := store.Submission{
		ID:           "camp-s0001",
		State:        store.SubmissionRunning,
		Purpose:      campaign.PurposeQuick,
		SourceSHA256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
	}
	if err := db.UpsertSchedulerJob(ctx, store.SchedulerJob{
		JobID:      "camp-s0001-gpu-1",
		CampaignID: "camp",
		Kind:       "gpu",
		Slot:       "slot-0",
		State:      "QUEUED",
	}); err != nil {
		t.Fatal(err)
	}
	if p := oc.liveSubmissionPhase(sub); p != "waiting_gpu" {
		t.Fatalf("expected waiting_gpu phase while scheduler job is QUEUED, got %q", p)
	}
	if err := db.UpsertSchedulerJob(ctx, store.SchedulerJob{
		JobID:      "camp-s0001-gpu-1",
		CampaignID: "camp",
		Kind:       "gpu",
		Slot:       "slot-0",
		State:      "RUNNING",
	}); err != nil {
		t.Fatal(err)
	}
	if p := oc.liveSubmissionPhase(sub); p != "timing" {
		t.Fatalf("expected timing phase once scheduler job enters RUNNING, got %q", p)
	}
}

func TestSchedulerScreenSkipsHeldGPUSlotOnT0Reject(t *testing.T) {
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "ctrl.py")
	bad := filepath.Join(dir, "bad.py")
	if err := os.WriteFile(ctrl, []byte("import torch\ndef run(x):\n    return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bad, []byte("import subprocess\ndef run(x):\n    return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ver, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer ver.Close()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	_, releaseHeld, err := proc.LockSlot(context.Background(), "slot-83")
	if err != nil {
		t.Fatal(err)
	}
	defer releaseHeld()

	r := &optimizeRun{
		sched:      scheduler.New(nil, db),
		campaignID: "camp-t0",
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	sc := funnel.NewScreenConfig(ctx, ctrl, bad, []int{1})
	sc.Verifier = ver
	sc.DeviceIndex = 83
	sc.OutputDir = filepath.Join(dir, "out")
	sc.SharedCacheRoot = filepath.Join(dir, "shared")
	sc.Policy = &verify.PreflightPolicy{Language: "triton", TargetBackend: "rocm"}

	rep, err := r.screen(ctx, sc)
	if err != nil {
		t.Fatalf("expected T0 rejection without waiting on held GPU slot, got err=%v", err)
	}
	if rep.Passed || rep.StageReached != "T0" {
		t.Fatalf("expected T0 rejection, got passed=%v stage=%q reason=%q", rep.Passed, rep.StageReached, rep.Reason)
	}
	if jobs, jerr := db.ListSchedulerJobs(context.Background(), "camp-t0", 10); jerr != nil || len(jobs) != 0 {
		t.Fatalf("expected 0 GPU scheduler_jobs for T0 reject, got %d (%v)", len(jobs), jerr)
	}
}
