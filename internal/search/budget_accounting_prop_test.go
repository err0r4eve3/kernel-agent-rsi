package search

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TestBudgetAccountingAcrossSubmitSweepAndProfile enforces the budget-accounting class invariant:
// (1) Profile GPU milliseconds and GPU lock-wait milliseconds are both summed by GetCampaignUsage;
// (2) Sweep rejects immediately when GPU usage meets or exceeds a sub-second or exact MaxGPUMillis cap
//
//	and when accumulated lock-wait exhausts MaxWallSeconds;
//
// (3) ZeroGPUT0 evaluation skips baseline GPU profiling when T0 fails.
func TestBudgetAccountingAcrossSubmitSweepAndProfile(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	// 1. Sub-second MaxGPUMillis accounting across profile GPU + lock wait + sweep meters.
	// Keep MaxWallMillis well above elapsed wall time so GPU exhaustion is tested in isolation.
	maxGPUMs := int64(500)
	maxWallMs := int64(60000)
	if err := db.CreateCampaign(ctx, store.Campaign{
		ID:    "budget-prop",
		State: "active",
	}); err != nil {
		t.Fatal(err)
	}
	baseUTC := time.Now().UTC().Add(-2 * time.Second)
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "budget-prop",
		ConfigJSON:     `{}`,
		BaselineSHA256: "b",
		MaxGPUMillis:   &maxGPUMs,
		MaxWallMillis:  &maxWallMs,
		StartedAt:      baseUTC.Format(time.RFC3339Nano),
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.RecordProfileGPUMillis(ctx, "budget-prop", "prof-1", 320); err != nil {
		t.Fatalf("RecordProfileGPUMillis: %v", err)
	}
	if err := db.RecordSweepGPUMillis(ctx, "budget-prop", "sweep-1", 210); err != nil {
		t.Fatalf("RecordSweepGPUMillis: %v", err)
	}
	if err := db.RecordGPULockWaitSpans(ctx, "budget-prop", "lock-1", "", []proc.TimeSpan{
		{Start: baseUTC, End: baseUTC.Add(400 * time.Millisecond)},
	}); err != nil {
		t.Fatalf("RecordGPULockWaitSpans: %v", err)
	}
	usage, err := db.GetCampaignUsage(ctx, "budget-prop")
	if err != nil {
		t.Fatalf("GetCampaignUsage: %v", err)
	}
	if usage.GPUMillis != 530 {
		t.Fatalf("expected GPUMillis = 320+210 = 530, got %d", usage.GPUMillis)
	}
	if usage.GPULockWaitMillis != 400 {
		t.Fatalf("expected GPULockWaitMillis = 400, got %d", usage.GPULockWaitMillis)
	}
	if usage.WallMillis >= maxWallMs {
		t.Fatalf("precondition failed: WallMillis (%d) must be below MaxWallMillis (%d) to isolate GPU cap", usage.WallMillis, maxWallMs)
	}
	oc := &openCampaign{
		Ledger: &campaign.Ledger{ID: "budget-prop", DB: db},
		contract: store.CampaignContract{
			CampaignID:    "budget-prop",
			MaxGPUMillis:  &maxGPUMs,
			MaxWallMillis: &maxWallMs,
		},
	}
	if err := oc.checkTimeBudget(ctx, nil); !errors.Is(err, store.ErrBudgetExhausted) {
		t.Fatalf("expected sub-second GPU cap (530ms >= 500ms) to report exhausted while wall=%dms < %dms", usage.WallMillis, maxWallMs)
	}

	// 2. Sweep entry refuses immediately when GPU budget is exhausted even with <1s cap.
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	bridge := filepath.Join(dir, "bridge.py")
	script := `#!/usr/bin/env python3
import json, sys
if sys.argv[1] == "case-info":
    print(json.dumps({"cases": [{"case": 1, "name": "c1"}]}))
else:
    print(json.dumps({"correct": True, "samples_us": [100.0, 100.0], "median_us": 100.0}))
`
	if err := os.WriteFile(bridge, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specJSON, _ := json.Marshal(map[string]any{
		"case_info_cmd": []string{bridge, "case-info", "--cases", "{cases}"},
		"bench_cmd":     []string{bridge, "measure", "--source", "{source}", "--case", "{case}", "--samples", "{samples}"},
		"check_cmd":     []string{bridge, "measure", "--source", "{source}", "--case", "{case}", "--samples", "2"},
		"reference_cmd": []string{bridge, "measure", "--source", "{source}", "--case", "{case}", "--samples", "2"},
	})
	if err := os.WriteFile(specPath, specJSON, 0o644); err != nil {
		t.Fatal(err)
	}
	ctrlPath := filepath.Join(dir, "ctrl.c")
	if err := os.WriteFile(ctrlPath, []byte("int BLOCK = 64;\nint f(void) { return BLOCK; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{
		Root: filepath.Join(dir, "campaigns"),
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   ctrlPath,
					Cases:         []int{1},
					DeviceIndices: []int{2900 + int(lifecycleDevice.Add(1))},
					TimingMode:    "warm",
					Monitor:       "noop",
					MemoryRoot:    "none",
				},
			}, []string{bridge}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Verifier = vc
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridge}}
			return cfg, func() {}, nil
		},
	}
	maxGPUSec := int64(1)
	maxWallSec := int64(2)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "lock-and-gpu", MaxGPUSeconds: &maxGPUSec, MaxWallSeconds: &maxWallSec}); err != nil {
		t.Fatal(err)
	}
	o2, close2, err := svc.open(ctx, "lock-and-gpu")
	if err != nil {
		t.Fatal(err)
	}
	// Backdate started_at by 4s so raw wall clock (~4000ms) genuinely exceeds MaxWallSeconds (2000ms).
	pastStart := time.Now().UTC().Add(-4 * time.Second)
	if _, err := o2.DB.Raw().ExecContext(ctx, `UPDATE campaign_contracts SET started_at = ? WHERE campaign_id = ?`, pastStart.Format(time.RFC3339Nano), o2.ID); err != nil {
		close2()
		t.Fatalf("backdate started_at: %v", err)
	}
	o2.contract.StartedAt = pastStart.Format(time.RFC3339Nano)
	if err := o2.checkTimeBudget(ctx, nil); !errors.Is(err, store.ErrBudgetExhausted) {
		close2()
		t.Fatalf("precondition failed: expected raw wall (~4s) >= MaxWallSeconds (2s) to report exhausted before lock-wait deduction")
	}
	// Record 3s of past lock wait; net WallMillis (~1s) drops below MaxWallSeconds (2s) so shared-GPU contention does not false-expire.
	if err := o2.DB.RecordGPULockWaitSpans(ctx, o2.ID, "lock-over", "", []proc.TimeSpan{
		{Start: pastStart, End: pastStart.Add(3 * time.Second)},
	}); err != nil {
		close2()
		t.Fatal(err)
	}
	u2, err := o2.DB.GetCampaignUsage(ctx, o2.ID)
	if err != nil {
		close2()
		t.Fatal(err)
	}
	if u2.RawWallMillis < 2000 || u2.WallMillis >= 2000 {
		close2()
		t.Fatalf("expected RawWallMillis>=2000 and net WallMillis<2000 after 3s lock-wait deduction, got raw=%d net=%d lock=%d", u2.RawWallMillis, u2.WallMillis, u2.GPULockWaitMillis)
	}
	if err := o2.checkTimeBudget(ctx, nil); err != nil {
		close2()
		t.Fatalf("expected 3000ms lock wait to be excluded from net wall clock budget (raw=%dms net=%dms)", u2.RawWallMillis, u2.WallMillis)
	}
	// Once metered profile GPU reaches MaxGPUMillis (1000ms), Sweep must refuse immediately at entry.
	if err := o2.DB.RecordProfileGPUMillis(ctx, o2.ID, "prof-cap", 1000); err != nil {
		close2()
		t.Fatal(err)
	}
	if err := o2.checkTimeBudget(ctx, nil); !errors.Is(err, store.ErrBudgetExhausted) {
		close2()
		t.Fatalf("expected GPU exhaustion when profile GPU meter (1000ms) hits MaxGPUMillis (1000ms)")
	}
	close2()
	if err := o2.checkTimeBudget(ctx, nil); err == nil || errors.Is(err, store.ErrBudgetExhausted) { // its database is closed now
		t.Fatalf("a usage that cannot be read let the sweep start: %v", err)
	}
	if _, err := svc.Sweep(ctx, tools.CampaignSweepArgs{Campaign: "lock-and-gpu", Mode: "knobs"}); !errors.Is(err, store.ErrBudgetExhausted) {
		t.Fatalf("expected Sweep to return ErrBudgetExhausted after profile GPU hits cap, got %v", err)
	}

	// 3. ZeroGPUT0 evaluation skips baseline GPU profiling when T0 fails.
	profMarker := filepath.Join(dir, "prof-called.log")
	profSh := filepath.Join(dir, "prof.sh")
	if err := os.WriteFile(profSh, []byte("#!/bin/sh\necho called >> "+profMarker+"\necho hot_loop=80%\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	r, err := openCampaignRun(ctx, OptimizeConfig{
		ControlPath:   ctrlPath,
		Cases:         []int{1},
		ProfileCmd:    []string{profSh},
		MemoryRoot:    "none",
		OutputDir:     filepath.Join(dir, "t0-eval"),
		Store:         db,
		CampaignID:    "budget-prop",
		Verifier:      vc,
		Adapter:       &adapter.Runner{BridgeCmd: []string{"python3", bridge}},
		DeviceIndices: []int{2950 + int(lifecycleDevice.Add(1))},
		SkipT0:        false,
		ObjectiveMode: "geomean",
		TimingMode:    "warm",
		PairedProcs:   2,
		PairedSamples: 2,
		FlushBytes:    1024,
	})
	if err != nil {
		t.Fatal(err)
	}
	if so, err := r.evalQuick(ctx, "import os\nos.system('bad')\n", []int{1}); err != nil {
		t.Fatalf("evalQuick T0 reject: %v", err)
	} else if !so.ZeroGPUT0 || so.GPUMillis != 0 {
		t.Fatalf("expected ZeroGPUT0=true and GPUMillis=0 on T0 reject, got %+v", so)
	}
	if _, serr := os.Stat(profMarker); serr == nil {
		t.Fatal("T0-rejected quick eval unexpectedly invoked profile_cmd")
	}
}
