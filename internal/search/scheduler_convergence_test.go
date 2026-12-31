package search

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestInspectOnceDefersOnBusySlotAndRecordsLockWaitSpan(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-busy-inspect", State: "active"}); err != nil {
		t.Fatal(err)
	}

	const busyDev = 99421
	_, unlock, err := adapter.LockDevice(ctx, busyDev)
	if err != nil {
		t.Fatalf("LockDevice: %v", err)
	}
	defer unlock()

	campDir := filepath.Join(tmp, "camp-busy-inspect")
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := OptimizeConfig{
		Cases:         []int{1},
		DeviceIndices: []int{busyDev},
		Adapter:       &adapter.Runner{BridgeCmd: []string{"/bin/true"}},
	}

	start := time.Now()
	if err := inspectOnceWithTimeout(ctx, db, "camp-busy-inspect", cfg, campDir, 120*time.Millisecond); err != nil {
		t.Fatalf("expected non-fatal deferral when GPU stays busy, got err=%v", err)
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Fatalf("inspectOnce blocked for %v instead of deferring at half-timeout", elapsed)
	}
	if _, err := os.Stat(filepath.Join(campDir, "workloads.json")); !os.IsNotExist(err) {
		t.Fatalf("workloads.json must not be written when deferred, stat err=%v", err)
	}

	jobs, err := db.ListSchedulerJobs(ctx, "camp-busy-inspect", 10)
	if err != nil {
		t.Fatalf("ListSchedulerJobs: %v", err)
	}
	foundLockWait := false
	foundInspectReceipt := false
	for _, j := range jobs {
		if strings.Contains(j.JobID, "inspect-lock-") && j.Slot == store.GPULockWaitMeterSlot && j.DurationMs > 0 {
			foundLockWait = true
		}
		if strings.Contains(j.JobID, "-inspect-") && j.Kind == string(scheduler.ResourceGPU) && j.State == "FAILED" {
			foundInspectReceipt = true
		}
	}
	if !foundLockWait || !foundInspectReceipt {
		t.Fatalf("expected persisted inspect lock-wait span and FAILED inspect receipt, got %+v", jobs)
	}
}

func TestRunProfileRecordsRealLockWaitSpansViaUnifiedScheduler(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "camp-prof-wait", State: "active"}); err != nil {
		t.Fatal(err)
	}

	srcPath := filepath.Join(tmp, "k.cu")
	if err := os.WriteFile(srcPath, []byte("__global__ void k(){}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	const dev = 99422
	_, unlock, err := adapter.LockDevice(ctx, dev)
	if err != nil {
		t.Fatalf("LockDevice: %v", err)
	}
	go func() {
		time.Sleep(75 * time.Millisecond)
		unlock()
	}()

	pReg := probe.NewRegistry().WithStore(db).WithCampaign("camp-prof-wait", "")
	r := &optimizeRun{
		cfg: OptimizeConfig{
			Cases:      []int{1},
			ProfileCmd: []string{"/bin/sh", "-c", "echo hotspot_ok"},
		},
		outDir:     tmp,
		defaultDev: dev,
		probeReg:   pReg,
		sched:      scheduler.New(pReg, db),
		ledgerDB:   db,
		campaignID: "camp-prof-wait",
	}

	backend, text, reason := r.runProfile(ctx, srcPath, []int{1}, "resident")
	if backend != "profile_cmd" || !strings.Contains(text, "hotspot_ok") {
		t.Fatalf("unexpected runProfile output: backend=%q text=%q reason=%q", backend, text, reason)
	}

	jobs, err := db.ListSchedulerJobs(ctx, "camp-prof-wait", 10)
	if err != nil {
		t.Fatalf("ListSchedulerJobs: %v", err)
	}
	foundWait := false
	for _, j := range jobs {
		if strings.HasPrefix(j.JobID, "prof-lock-") && j.Slot == store.GPULockWaitMeterSlot && j.DurationMs >= 30 {
			foundWait = true
		}
	}
	if !foundWait {
		t.Fatalf("expected non-zero prof-lock-* gpu_lock_wait span in scheduler_jobs, got %+v", jobs)
	}
}
