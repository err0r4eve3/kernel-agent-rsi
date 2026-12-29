package search

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestConfirmChampionClearsEarlyStopLambda(t *testing.T) {
	t.Setenv(proc.GPULockDirEnv, t.TempDir())
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	dir := t.TempDir()
	ctrlPath := filepath.Join(dir, "ctrl.py")
	candSrc := "# fast_cand\ndef run(x):\n    return x\n"
	candPath := filepath.Join(dir, "cand.py")
	if err := os.WriteFile(ctrlPath, []byte("def run(x):\n    return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(candPath, []byte(candSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	// On single-shot T1 (default ScreenSamples == 3), cases 1..3 suffer transient slowness (180us vs 100us)
	// that trips T1 EarlyStopLambda chunk stopping when EarlyStopLambda is non-nil; on full paired T2
	// (PairedSamples == 5), every case 1..6 achieves a clean -45% speedup (55us vs 100us).
	bridge := filepath.Join(dir, "bridge.py")
	script := `#!/usr/bin/env python3
import hashlib, json, sys
args = sys.argv[2:]
kv = {args[i][2:]: args[i + 1] for i in range(0, len(args) - 1, 2) if args[i].startswith("--")}
src = open(kv["source"], "rb").read()
sha = hashlib.sha256(src).hexdigest()
text = src.decode()
case_id = int(kv.get("case", "1"))
samples = int(kv.get("samples", "3"))
flush = int(kv.get("flush-bytes", "4096"))
if "fast_cand" in text:
    if samples == 3 and case_id <= 3:
        lat = 180.0
    else:
        lat = 55.0
    sig = "sig-fast"
else:
    lat = 100.0
    sig = "sig-ctrl"
print(json.dumps({
    "source_sha256": sha,
    "native_signature": sig,
    "correct": True,
    "compile_ok": True,
    "samples_us": [lat] * samples,
    "median_us": lat,
    "gpu_event_us": lat,
    "wall_us": lat,
    "cold_protocol": {
        "schema": "kernel-agent-rsi-cold/v1",
        "timing_mode": "cold",
        "samples": samples,
        "flush_bytes": flush,
        "pre_call_flushes": samples,
        "aggregation": "median",
    },
    "environment_protocol": {
        "schema": "kernel-agent-rsi-env/v1",
        "backend": "noop",
        "before_percent": 0,
        "after_percent": 0,
    },
}))
`
	if err := os.WriteFile(bridge, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	optCfg := DefaultCampaignOptimizeConfig()
	optCfg.ControlPath = ctrlPath
	optCfg.Cases = []int{1, 2, 3, 4, 5, 6}
	optCfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridge}}
	optCfg.Verifier = vc
	optCfg.SkipT0 = true
	optCfg.PairedProcs = 4   // confirmPairs(4) -> 8 procs (4 pairs >= min_pairs=4)
	optCfg.PairedSamples = 5 // distinct from T1 ScreenSamples (3)
	optCfg.FlushBytes = 4096

	preSC := optCfg.BuildScreenConfig(context.Background(), candPath)
	if preSC.EarlyStopLambda == nil {
		t.Fatalf("expected BuildScreenConfig to set EarlyStopLambda by default")
	}

	r, err := newRunState(context.Background(), optCfg)
	if err != nil {
		t.Fatal(err)
	}
	r.outDir = dir
	r.cacheFile = filepath.Join(dir, "cache.json")
	if !r.arch.Record(Candidate{
		ID:         "c1",
		ParentID:   "root",
		SourcePath: candPath,
		Valid:      true,
		Verdict:    "GAIN",
		SpeedupPct: 45.0,
	}, candSrc) {
		t.Fatalf("failed to record candidate")
	}

	if err := r.confirmChampion(context.Background()); err != nil {
		t.Fatalf("confirmChampion: %v", err)
	}
	champ := r.arch.Best()
	if champ == nil || champ.ID != "c1" || champ.Confirmed == nil || !*champ.Confirmed {
		t.Fatalf("expected champion c1 confirmed without T1 early-stop, got %+v", champ)
	}
}

func TestProfileMeteringChargesOnceAndChargesOnEmptyTimeout(t *testing.T) {
	t.Setenv(proc.GPULockDirEnv, t.TempDir())
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	maxGPU := int64(60_000)
	if err := db.CreateCampaign(ctx, store.Campaign{
		ID:    "prof-meter-once",
		State: "active",
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "prof-meter-once",
		BaselineSHA256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
		ConfigJSON:     "{}",
		MaxGPUMillis:   &maxGPU,
		StartedAt:      time.Now().UTC().Format(time.RFC3339Nano),
	}); err != nil {
		t.Fatal(err)
	}

	ctrlSrc := "int k(int x){return x;}\n"
	ctrlPath := filepath.Join(dir, "ctrl.c")
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	bridge := filepath.Join(dir, "bridge.py")
	if err := os.WriteFile(bridge, []byte("#!/usr/bin/env python3\nprint('{\"correct\":true,\"samples_us\":[10.0],\"median_us\":10.0}')\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	profOk := filepath.Join(dir, "prof_ok.sh")
	if err := os.WriteFile(profOk, []byte("#!/bin/sh\nsleep 0.12\necho 'hotspot: kernel_a 95%'\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	campDir := filepath.Join(dir, "camp")
	sha := hashContent(ctrlSrc)
	sourcesDir := filepath.Join(campDir, "sources")
	if err := os.MkdirAll(sourcesDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sourcesDir, sha+".c"), []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	sub := store.Submission{
		ID:           "s0001",
		CampaignID:   "prof-meter-once",
		State:        store.SubmissionDone,
		SourceSHA256: sha,
		SourceExt:    ".c",
		ResultJSON:   `{"verdict":"GAIN"}`,
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	devIdx := 4300 + int(lifecycleDevice.Add(1))
	svc := &CampaignService{
		Root: dir,
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.CampaignID = "prof-meter-once"
			cfg.Store = db
			cfg.Verifier = vc
			cfg.ControlPath = ctrlPath
			cfg.Cases = []int{1}
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridge}}
			cfg.MemoryRoot = "none"
			cfg.OutputDir = filepath.Join(dir, "run")
			cfg.DeviceIndices = []int{devIdx}
			return cfg, func() {}, nil
		},
	}
	o := &openCampaign{
		Ledger:   &campaign.Ledger{ID: "prof-meter-once", Dir: campDir, DB: db},
		contract: store.CampaignContract{CampaignID: "prof-meter-once", BaselineSHA256: sha},
		spec:     CampaignSpec{Optimize: OptimizeConfig{ControlPath: ctrlPath, ProfileCmd: []string{profOk, "{source}", "{case}"}}},
		baseline: ctrlPath,
	}

	// 1. Exercise outer captureHotspotIfNeeded -> inner runProfile: must record ONE scheduler_jobs row (no double-count).
	t0 := time.Now()
	var out SubmissionReply
	svc.captureHotspotIfNeeded(ctx, o, sub, true, []int{1}, "profile_cmd", &out)
	wall1Ms := time.Since(t0).Milliseconds()
	if out.HotspotProfile == "" {
		t.Fatalf("expected profile text captured by captureHotspotIfNeeded")
	}
	jobs1, err := db.ListSchedulerJobs(ctx, "prof-meter-once", 50)
	if err != nil {
		t.Fatal(err)
	}
	profRows1 := 0
	for _, j := range jobs1 {
		if j.Slot == store.ProfileGPUMeterSlot {
			profRows1++
		}
	}
	if profRows1 != 1 {
		t.Fatalf("expected exactly 1 ProfileGPUMeterSlot row (no outer+inner double count), got %d", profRows1)
	}
	u1, err := db.GetCampaignUsage(ctx, "prof-meter-once")
	if err != nil {
		t.Fatal(err)
	}
	if u1.GPUMillis < 100 || u1.GPUMillis > wall1Ms+30 {
		t.Fatalf("expected single profile charge in [100, %d]ms, got GPUMillis=%d", wall1Ms+30, u1.GPUMillis)
	}

	// 2. Empty/failed profile_cmd (120ms, prints nothing): must still charge GPU milliseconds!
	profTimeout := filepath.Join(dir, "prof_empty.sh")
	if err := os.WriteFile(profTimeout, []byte("#!/bin/sh\nsleep 0.12\nexit 1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	o.spec.Optimize.ProfileCmd = []string{profTimeout, "{source}", "{case}"}
	sub2 := sub
	sub2.ID = "s0002"
	var out2 SubmissionReply
	svc.captureHotspotIfNeeded(ctx, o, sub2, true, []int{1}, "profile_cmd", &out2)
	u2, err := db.GetCampaignUsage(ctx, "prof-meter-once")
	if err != nil {
		t.Fatal(err)
	}
	if u2.GPUMillis-u1.GPUMillis < 100 {
		t.Fatalf("expected failed/timed-out profile_cmd to still charge >=100ms GPU time, delta=%dms (before=%d after=%d)", u2.GPUMillis-u1.GPUMillis, u1.GPUMillis, u2.GPUMillis)
	}
}
