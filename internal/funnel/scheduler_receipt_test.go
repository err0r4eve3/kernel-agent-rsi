package funnel

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestRunScreenWithSchedulerPersistsJobReceiptAndContendedLockWaitSpan(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ctx := context.Background()
	const campID = "camp-screen-sched"
	if err := db.EnsureCampaign(ctx, campID, campID); err != nil {
		t.Fatal(err)
	}

	ctrl := filepath.Join(dir, "ctrl.c")
	cand := filepath.Join(dir, "cand.c")
	_ = os.WriteFile(ctrl, []byte("int k(int x) { return x; }\n"), 0o644)
	_ = os.WriteFile(cand, []byte("int k(int x) { return x + 1; }\n"), 0o644)

	bridge := filepath.Join(dir, "bridge.py")
	_ = os.WriteFile(bridge, []byte("#!/usr/bin/env python3\nimport json\nprint(json.dumps({'schema':'kernel-agent-rsi-adapter/v1','correct':True,'error_stage':'none','samples_us':[10.0,10.0,10.0],'native_signature':'sig1'}))\n"), 0o755)
	ar := &adapter.Runner{BridgeCmd: []string{"python3", bridge}}

	const dev = 941
	_, unlock, err := scheduler.LockDevice(ctx, dev)
	if err != nil {
		t.Fatal(err)
	}
	waitCtx := proc.WithLockContendedHook(ctx, func(string) { time.AfterFunc(120*time.Millisecond, unlock) })

	sched, pre := scheduler.NewCampaignJobScheduler(db, scheduler.CampaignProbeOptions{
		CampaignID:   campID,
		DeviceIndex:  dev,
		MinFreeMemMB: 1,
	})
	cfg := NewScreenConfig(waitCtx, ctrl, cand, []int{1})
	cfg.CampaignID = campID
	cfg.DeviceIndex = dev
	cfg.Adapter = ar
	cfg.T1Only = true
	cfg.SkipT0 = true
	cfg.OutputDir = filepath.Join(dir, "out")

	rep, err := RunScreenWithScheduler(cfg, sched, pre...)
	if err != nil {
		t.Fatalf("RunScreenWithScheduler: %v", err)
	}
	raw, _ := json.Marshal(rep)
	if len(raw) == 0 {
		t.Fatal("empty screen report")
	}

	jobs, err := db.ListSchedulerJobs(ctx, campID, 10)
	if err != nil {
		t.Fatal(err)
	}
	var sawGPUJob, sawLockWait bool
	for _, j := range jobs {
		if j.Slot == store.GPULockWaitMeterSlot && j.DurationMs >= 50 {
			sawLockWait = true
		} else if j.Kind == "gpu" && j.State == "SUCCEEDED" && j.PreflightStatus == "pass" {
			sawGPUJob = true
		}
	}
	if !sawGPUJob || !sawLockWait {
		t.Fatalf("expected SUCCEEDED screen scheduler_jobs receipt and >=50ms lock-wait span, got %+v", jobs)
	}
}
