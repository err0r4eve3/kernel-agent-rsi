package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// releaseAfterWait calls unlock once a caller that uses the returned context has waited for a lock slot for hold.
// A timer from the start of the call would also count the work before the wait, which grows with the machine load.
func releaseAfterWait(ctx context.Context, hold time.Duration, unlock func()) context.Context {
	var waited atomic.Int64
	go func() {
		defer unlock()
		for end := time.Now().Add(time.Minute); waited.Load() < hold.Milliseconds() && time.Now().Before(end); {
			select {
			case <-ctx.Done():
				return
			case <-time.After(10 * time.Millisecond):
			}
		}
	}()
	return proc.WithLockWaitTracker(ctx, &waited)
}

func TestSweepAndCloseExactBudgetAccounting(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "campaigns")
	devIdx := 4200 + int(lifecycleDevice.Add(1))

	harnessSh := filepath.Join(dir, "harness.sh")
	script := `#!/bin/sh
src="$2"
case "$1" in
compile) cp "$src" "$3" ;;
check) exit 0 ;;
bench)
  lat=$(sed -n 's/.*latency_us = \([0-9]*\).*/\1/p' "$src")
  if [ -z "$lat" ]; then lat=100; fi
  sleep 0.06
  echo "{\"samples_us\":[${lat}.0,${lat}.0,${lat}.0,${lat}.0],\"gpu_event_us\":${lat}.0,\"wall_us\":${lat}.0,\"pre_call_flushes\":4}"
  ;;
inspect) echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[256],"dtype":"float32","numel":256}]}]}' ;;
esac
`
	if err := os.WriteFile(harnessSh, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{harnessSh, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{harnessSh, "check", "{source}"},
		BenchCmd:   []string{harnessSh, "bench", "{source}", "{timing_mode}", "{flush_bytes}"},
		InspectCmd: []string{harnessSh, "inspect", "{cases}"},
	})
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	basePath := filepath.Join(dir, "base.c")
	baseSrc := "static const int latency_us = 100;\nint k(int a) { return a + latency_us; }\n"
	if err := os.WriteFile(basePath, []byte(baseSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	cli := buildCLIForSearch(t)

	svc := &CampaignService{
		WorkerCmd: idleWorkerCmd,
		Root:      root,
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1},
					TimingMode:    "cold",
					FlushBytes:    4096,
					PairedProcs:   4,
					PairedSamples: 4,
					SkipT0:        true,
					DeviceIndices: []int{devIdx},
					MemoryRoot:    "disabled",
					ArchSpec:      &verify.ArchSpec{Name: "cpu-test"},
				},
			}, []string{harnessSh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}

	// Part A: Sweep waiting on GPU lock longer than MaxWallSeconds (5s limit, 5.25s external lock hold)
	// must NOT treat lock wait as wall-budget exhaustion, and must record the lock-wait span in DB.
	// The 5s start when the sweep starts: next to parallel suites, the start of the campaign alone can take them.
	maxWall, startWall := int64(5), int64(600)
	maxGPU := int64(30)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "c-sweep-lock",
		Baseline:       basePath,
		MaxWallSeconds: &startWall,
		MaxGPUSeconds:  &maxGPU,
	}); err != nil {
		t.Fatalf("Start(c-sweep-lock): %v", err)
	}

	_, unlockExt, err := adapter.LockDevice(ctx, devIdx)
	if err != nil {
		t.Fatal(err)
	}
	dbCheck, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer dbCheck.Close()
	uStart, err := dbCheck.GetCampaignUsage(ctx, "c-sweep-lock")
	if err != nil {
		t.Fatal(err)
	}
	limitMs := uStart.WallMillis + 1000*maxWall
	if _, err := dbCheck.Raw().Exec(`UPDATE campaign_contracts SET max_wall_ms = ? WHERE campaign_id = 'c-sweep-lock'`, limitMs); err != nil {
		t.Fatal(err)
	}
	sweepWaitCtx := releaseAfterWait(ctx, 5250*time.Millisecond, unlockExt)

	maxTrials := 1
	rawSweep, err := svc.Sweep(sweepWaitCtx, tools.CampaignSweepArgs{
		Campaign:  "c-sweep-lock",
		Mode:      "knobs",
		Parent:    "root",
		Params:    map[string][]string{"latency_us": {"40"}},
		MaxTrials: &maxTrials,
	})
	if err != nil {
		t.Fatalf("Sweep blocked on GPU lock > MaxWallSeconds should succeed after deducting lock wait, got err: %v", err)
	}
	sweepRep, ok := rawSweep.(CampaignSweepReply)
	if !ok {
		t.Fatalf("unexpected Sweep reply type %T", rawSweep)
	}
	if sweepRep.TrialsEvaluated < 1 {
		t.Fatalf("expected >=1 sweep trial evaluated after lock wait, got %d", sweepRep.TrialsEvaluated)
	}
	if sweepRep.Budget.GPULockWaitSeconds < maxWall {
		t.Fatalf("expected Sweep budget to record >=5s lock wait, got %ds (budget=%+v)", sweepRep.Budget.GPULockWaitSeconds, sweepRep.Budget)
	}
	uSweep, err := dbCheck.GetCampaignUsage(ctx, "c-sweep-lock")
	if err != nil {
		t.Fatal(err)
	}
	if uSweep.GPULockWaitMillis < 1000*maxWall || uSweep.WallMillis >= limitMs {
		t.Fatalf("expected sweep usage lock_wait>=5000ms and net wall<%dms, got %+v", limitMs, uSweep)
	}

	// Part B: Sealed report.json on Finish (with real score + confirm) matches subsequent DB reads 1-for-1,
	// and separates ConfirmGPUSeconds from search GPUSecondsUsed.
	maxWallClose := int64(120)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "c-exact-close",
		Baseline:       basePath,
		MaxWallSeconds: &maxWallClose,
		MaxGPUSeconds:  &maxGPU,
	}); err != nil {
		t.Fatalf("Start(c-exact-close): %v", err)
	}

	candPath := filepath.Join(dir, "fast.c")
	if err := os.WriteFile(candPath, []byte(fmt.Sprintf("static const int latency_us = %d;\nint k(int a) { return a + latency_us; }\n", 25)), 0o644); err != nil {
		t.Fatal(err)
	}
	zero := 0
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-exact-close", Path: candPath, Parent: "root",
		Purpose: "score", Family: "vec", Hypothesis: "4x faster",
		WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("Submit(score): %v", err)
	}
	// Inject 1.15s external lock contention before score worker runs so GPULockWaitSeconds >= 1.
	_, unlockScore, err := adapter.LockDevice(ctx, devIdx)
	if err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(releaseAfterWait(ctx, 1150*time.Millisecond, unlockScore), "c-exact-close", "w-score"); err != nil {
		t.Fatalf("Worker(score): %v", err)
	}

	// First Finish schedules the confirm re-test (since FastWait == -1, Worker runs in-process next).
	waitZero := 0
	rawFirst, err := svc.Finish(ctx, tools.CampaignFinishArgs{
		Campaign:    "c-exact-close",
		WaitSeconds: &waitZero,
	})
	if err != nil {
		t.Fatalf("Finish(1): %v", err)
	}
	firstRep := rawFirst.(CampaignReport)
	if firstRep.State == "active" {
		if err := svc.Worker(ctx, "c-exact-close", "w-confirm"); err != nil {
			t.Fatalf("Worker(confirm): %v", err)
		}
		rawFirst, err = svc.Finish(ctx, tools.CampaignFinishArgs{
			Campaign:    "c-exact-close",
			WaitSeconds: &waitZero,
		})
		if err != nil {
			t.Fatalf("Finish(2): %v", err)
		}
		firstRep = rawFirst.(CampaignReport)
	}
	if firstRep.State != "closed" {
		t.Fatalf("expected closed campaign, got state=%s conclusion=%s", firstRep.State, firstRep.Conclusion)
	}
	if firstRep.Champion == nil || firstRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED champion, got %+v", firstRep.Champion)
	}

	// Read sealed report.json from disk and re-read from DB via Finish on closed campaign.
	sealedBytes, err := os.ReadFile(filepath.Join(root, "c-exact-close", "report.json"))
	if err != nil {
		t.Fatalf("read sealed report.json: %v", err)
	}
	var sealedRep CampaignReport
	if err := json.Unmarshal(sealedBytes, &sealedRep); err != nil {
		t.Fatalf("unmarshal sealed report.json: %v", err)
	}
	rawReread, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c-exact-close"})
	if err != nil {
		t.Fatalf("Finish(reread): %v", err)
	}
	rereadRep := rawReread.(CampaignReport)

	if sealedRep.Budget.WallSecondsUsed != firstRep.Budget.WallSecondsUsed ||
		sealedRep.Budget.WallSecondsUsed != rereadRep.Budget.WallSecondsUsed {
		t.Fatalf("WallSecondsUsed mismatch: sealed=%d finish=%d reread=%d",
			sealedRep.Budget.WallSecondsUsed, firstRep.Budget.WallSecondsUsed, rereadRep.Budget.WallSecondsUsed)
	}
	if sealedRep.Budget.RawWallSeconds != rereadRep.Budget.RawWallSeconds {
		t.Fatalf("RawWallSeconds mismatch: sealed=%d reread=%d",
			sealedRep.Budget.RawWallSeconds, rereadRep.Budget.RawWallSeconds)
	}
	if sealedRep.Budget.GPULockWaitSeconds != rereadRep.Budget.GPULockWaitSeconds ||
		sealedRep.Budget.GPULockWaitSeconds < 1 {
		t.Fatalf("GPULockWaitSeconds mismatch or missing: sealed=%d reread=%d",
			sealedRep.Budget.GPULockWaitSeconds, rereadRep.Budget.GPULockWaitSeconds)
	}
	if sealedRep.Budget.ConfirmGPUSeconds != rereadRep.Budget.ConfirmGPUSeconds ||
		sealedRep.Budget.ConfirmGPUSeconds <= 0 {
		t.Fatalf("ConfirmGPUSeconds mismatch or zero: sealed=%d reread=%d",
			sealedRep.Budget.ConfirmGPUSeconds, rereadRep.Budget.ConfirmGPUSeconds)
	}
	if sealedRep.Budget.GPUSecondsUsed != rereadRep.Budget.GPUSecondsUsed {
		t.Fatalf("GPUSecondsUsed mismatch: sealed=%d reread=%d",
			sealedRep.Budget.GPUSecondsUsed, rereadRep.Budget.GPUSecondsUsed)
	}
	dbClosed, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	uClosed, err := dbClosed.GetCampaignUsage(ctx, "c-exact-close")
	dbClosed.Close()
	if err != nil {
		t.Fatal(err)
	}
	if uClosed.GPULockWaitMillis < 1000 || uClosed.ConfirmGPUMillis <= 0 {
		t.Fatalf("expected closed DB usage lock_wait>=1000ms and confirm_gpu_ms>0, got %+v", uClosed)
	}
}
