package profiler

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestLiveProfilerWithSchedulerPersistsJobReceiptAndContendedLockWaitSpan(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ctx := context.Background()
	const campID = "camp-prof-sched"
	if err := db.EnsureCampaign(ctx, campID, campID); err != nil {
		t.Fatal(err)
	}

	emitter := filepath.Join(dir, "emit_prof.py")
	emitterSrc := `#!/usr/bin/env python3
import json, sys
out = sys.argv[1]
open(out, "w").write(json.dumps({
    "backend": "custom",
    "kernels": [{"name": "kern", "duration_us": 25.0, "achieved_occupancy_pct": 62.5}],
}))
`
	if err := os.WriteFile(emitter, []byte(emitterSrc), 0o755); err != nil {
		t.Fatal(err)
	}

	const dev = 942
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
	profCtx := WithScheduler(waitCtx, sched, campID, pre...)
	rawProf, err := captureLive(RunConfig{
		Ctx:         profCtx,
		Backend:     BackendCustom,
		DeviceIndex: dev,
		CustomCmd:   []string{"python3", emitter, "{out_file}"},
		Command:     []string{"true"},
	})
	if err != nil || len(rawProf.Kernels) != 1 {
		t.Fatalf("captureLive failed: raw=%+v err=%v", rawProf, err)
	}

	jobs, err := db.ListSchedulerJobs(ctx, campID, 10)
	if err != nil {
		t.Fatal(err)
	}
	var sawProfJob, sawLockWait bool
	for _, j := range jobs {
		if j.Slot == store.GPULockWaitMeterSlot && j.DurationMs >= 50 {
			sawLockWait = true
		} else if j.Kind == "profile" && j.State == "SUCCEEDED" && j.PreflightStatus == "pass" {
			sawProfJob = true
		}
	}
	if !sawProfJob || !sawLockWait {
		t.Fatalf("expected SUCCEEDED profile scheduler_jobs receipt and >=50ms lock-wait span, got %+v", jobs)
	}
}
