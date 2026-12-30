package search

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TestAdditiveQueueDriftRecheckDirectParentABBA reproduces the exact rope-r2 pruning bug:
// an additive driver/queue floor shift (+15us) compresses candidate-vs-root speedup ratio
// (165/42 = 3.93x -> 74.55%) below an earlier quiet-host parent-vs-root ratio (150/35 = 4.29x -> 76.67%),
// even though the child is strictly faster than the parent at the current operating point (42us vs 50us).
// Direct parent-vs-candidate ABBA recheck must rescue the faster child while still rejecting a truly slower child.
func TestAdditiveQueueDriftRecheckDirectParentABBA(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	driftFlag := filepath.Join(dir, "additive_drift_on")
	workerPy := filepath.Join(dir, "drift_resident.py")
	script := fmt.Sprintf("#!/usr/bin/env python3\nimport json, os, sys\nDRIFT_FLAG = %q\n", driftFlag) + `
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    src = open(req["source_path"]).read()
    cases = req.get("cases") or [req.get("case", 1)]
    samples = max(2, int(req.get("samples") or 4))
    flush_bytes = int(req.get("flush_bytes") or 1024)
    add_us = 15.0 if os.path.exists(DRIFT_FLAG) else 0.0

    if "PARENT_KERNEL" in src:
        base_us, sig = 35.0, "sig-parent"
    elif "FASTER_CHILD" in src:
        base_us, sig = 27.0, "sig-fast-child"
    elif "SLOWER_CHILD" in src:
        base_us, sig = 41.0, "sig-slow-child"
    else:
        base_us, sig = 150.0, "sig-ctrl"

    def make_case(cid):
        us = base_us + add_us
        return {
            "source_sha256": "sha-" + sig,
            "native_signature": sig,
            "correct": True,
            "compile_ok": True,
            "samples_us": [us] * samples,
            "median_us": us,
            "gpu_event_us": us,
            "wall_us": us + 10.0,
            "n_regs": 24,
            "n_spills": 0,
            "shared_bytes": 0,
            "corner_checks_passed": True,
            "cache_dir": req.get("cache_dir") or ("/tmp/" + sig),
            "cold_protocol": {
                "schema": "kernel-agent-rsi-cold/v1",
                "timing_mode": req.get("timing_mode", "cold"),
                "samples": samples,
                "flush_bytes": flush_bytes,
                "pre_call_flushes": samples,
                "aggregation": "median",
            },
            "environment_protocol": {
                "schema": "kernel-agent-rsi-env/v1",
                "backend": "noop",
                "before_percent": 0,
                "after_percent": 0,
            },
        }

    if req.get("cases"):
        print(json.dumps({"id": rid, "ok": True, "results": {str(c): make_case(c) for c in cases}}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": make_case(cases[0])}))
    sys.stdout.flush()
`
	if err := os.WriteFile(workerPy, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	rw := &adapter.ResidentWorker{Cmd: []string{"python3", workerPy}}
	defer rw.Close()

	ctrlPath := filepath.Join(dir, "control.py")
	parentPath := filepath.Join(dir, "parent.py")
	fasterChildPath := filepath.Join(dir, "faster_child.py")
	slowerChildPath := filepath.Join(dir, "slower_child.py")
	_ = os.WriteFile(ctrlPath, []byte("# CONTROL_KERNEL\nx = 1\n"), 0o644)
	_ = os.WriteFile(parentPath, []byte("# PARENT_KERNEL\nx = 2\n"), 0o644)
	_ = os.WriteFile(fasterChildPath, []byte("# FASTER_CHILD\nx = 3\n"), 0o644)
	_ = os.WriteFile(slowerChildPath, []byte("# SLOWER_CHILD\nx = 4\n"), 0o644)

	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	ledgerDir := filepath.Join(dir, "camp-drift")
	l, err := campaign.StartLedger(context.Background(), db, campaign.StartOptions{
		ID:           "camp-drift",
		Dir:          ledgerDir,
		BaselinePath: ctrlPath,
		ConfigJSON:   "{}",
		SealFiles:    []string{workerPy},
	})
	if err != nil {
		t.Fatal(err)
	}
	l.WorkerCmd = idleWorkerCmd

	// Write tiny-tensor workloads.json (12 KB) to verify physical_roofline_pct < 1% and launch_bound=true.
	wlJSON := `{"available":true,"cases":[{"case":1,"tensors":[{"name":"qkv","dtype":"float16","numel":6144}]},{"case":2,"tensors":[{"name":"qkv","dtype":"float16","numel":6144}]}]}`
	_ = os.WriteFile(filepath.Join(ledgerDir, "workloads.json"), []byte(wlJSON), 0o644)

	bw960, lf14 := 960.0, 14.0
	baseCfg := OptimizeConfig{
		ControlPath:      ctrlPath,
		Cases:            []int{1, 2},
		Adapter:          &adapter.Runner{},
		T1Resident:       rw,
		SearchResidentT2: true,
		Verifier:         vc,
		SkipT0:           true,
		TimingMode:       "cold",
		FlushBytes:       1024,
		PairedProcs:      3,
		PairedSamples:    2,
		Monitor:          "noop",
		DeviceIndices:    []int{4600 + int(lifecycleDevice.Add(1))},
		ArchSpec: &verify.ArchSpec{
			Name:              "gfx1100",
			CopyBandwidthGBPS: &bw960,
			LaunchFloorUs:     &lf14,
		},
	}
	cfg := campaignRunConfig(baseCfg, l, hashContent("# CONTROL_KERNEL\nx = 1\n"))

	// 1) Quiet host: score parent (150us -> 35us = +76.667% gain). Also verify quick physical_roofline_pct & launch_bound.
	subQuick, _, err := l.Submit(context.Background(), campaign.SubmitRequest{
		Path: parentPath, Purpose: campaign.PurposeQuick, ParentID: "root", Family: "fusion",
	})
	if err != nil {
		t.Fatal(err)
	}
	evQuick, err := evalSubmission(context.Background(), cfg, subQuick, l.SourcePath(subQuick.SourceSHA256, subQuick.SourceExt))
	if err != nil {
		t.Fatal(err)
	}
	var qRes map[string]any
	if err := json.Unmarshal([]byte(evQuick.ResultJSON), &qRes); err != nil {
		t.Fatal(err)
	}
	physPct, hasPhys := qRes["physical_roofline_pct"].(float64)
	launchBound, _ := qRes["launch_bound"].(bool)
	if !hasPhys || physPct <= 0 || physPct >= 1.0 || !launchBound {
		t.Fatalf("expected physical_roofline_pct in (0, 1.0) and launch_bound=true for 12KB micro-kernel, got phys=%v launch_bound=%v res=%+v", qRes["physical_roofline_pct"], qRes["launch_bound"], qRes)
	}

	subParent, _, err := l.Submit(context.Background(), campaign.SubmitRequest{
		Path: parentPath, Purpose: campaign.PurposeScore, ParentID: "root", Family: "fusion",
	})
	if err != nil {
		t.Fatal(err)
	}
	evParent, err := evalSubmission(context.Background(), cfg, subParent, l.SourcePath(subParent.SourceSHA256, subParent.SourceExt))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(context.Background(), subParent.ID, evParent.SubmissionOutcome); err != nil {
		t.Fatal(err)
	}
	evParent.OnAccepted(context.Background())

	// 2) Turn ON +15us additive host/queue floor drift!
	// Now control=165us, parent=50us, faster_child=42us.
	// Unpaired vs-root ratio of faster_child is (1 - 42/165) = 74.545% < parent's cached 76.667%!
	// Direct parent-vs-child ABBA must measure 50us -> 42us (+16.0%) and rescue faster_child as GAIN.
	if err := os.WriteFile(driftFlag, []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	subFast, _, err := l.Submit(context.Background(), campaign.SubmitRequest{
		Path: fasterChildPath, Purpose: campaign.PurposeScore, ParentID: subParent.ID, Family: "micro_fastpath",
	})
	if err != nil {
		t.Fatal(err)
	}
	evFast, err := evalSubmission(context.Background(), cfg, subFast, l.SourcePath(subFast.SourceSHA256, subFast.SourceExt))
	if err != nil {
		t.Fatal(err)
	}
	var fastScore ScoreOutcome
	if err := json.Unmarshal([]byte(evFast.ResultJSON), &fastScore); err != nil {
		t.Fatal(err)
	}
	if !fastScore.Accepted || fastScore.Verdict != "GAIN" || fastScore.ParentGainPct <= 10.0 {
		t.Fatalf("expected direct parent ABBA recheck to rescue faster_child as GAIN (>10%% vs parent), got %+v", fastScore)
	}

	// 3) Truly slower child (41+15 = 56us vs parent 35+15 = 50us) must still be rejected as REGRESSION_VS_PARENT.
	subSlow, _, err := l.Submit(context.Background(), campaign.SubmitRequest{
		Path: slowerChildPath, Purpose: campaign.PurposeScore, ParentID: subParent.ID, Family: "bad_unroll",
	})
	if err != nil {
		t.Fatal(err)
	}
	evSlow, err := evalSubmission(context.Background(), cfg, subSlow, l.SourcePath(subSlow.SourceSHA256, subSlow.SourceExt))
	if err != nil {
		t.Fatal(err)
	}
	var slowScore ScoreOutcome
	if err := json.Unmarshal([]byte(evSlow.ResultJSON), &slowScore); err != nil {
		t.Fatal(err)
	}
	if slowScore.Accepted || slowScore.Verdict != "REGRESSION_VS_PARENT" {
		t.Fatalf("expected truly slower child to remain REGRESSION_VS_PARENT, got %+v", slowScore)
	}
}

// TestSweepRejectsMarginalNoiseBucketRouter verifies that campaign_sweep does NOT synthesize a
// multi-variant Python dictionary router when complementary single-run differences yield <1.5% gain.
func TestSweepRejectsMarginalNoiseBucketRouter(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	ctx := context.Background()
	dir := t.TempDir()

	resPy := filepath.Join(dir, "marginal_res.py")
	resCode := `#!/usr/bin/env python3
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    src = open(req["source_path"]).read()
    cases = req.get("cases") or [req.get("case", 1)]
    samples = max(2, int(req.get("samples") or 2))

    is_router = "select_bucket_slot" in src
    is_a = "BLOCK = 256" in src and not is_router
    is_b = "BLOCK = 512" in src and not is_router

    def lat_for(cid):
        cid = int(cid)
        if is_router:
            # Synthesized router only saves 0.4% geomean over specA (< 1.5% threshold).
            return {1: 9.92, 2: 10.00}[cid]
        if is_a:
            return {1: 9.90, 2: 10.10}[cid]
        if is_b:
            return {1: 10.10, 2: 9.95}[cid]
        return 25.0

    def make_case(cid):
        us = lat_for(cid)
        return {
            "source_sha256": "sha-" + str(us),
            "native_signature": "sig-" + str(us),
            "correct": True,
            "compile_ok": True,
            "samples_us": [us] * samples,
            "median_us": us,
            "gpu_event_us": us,
            "wall_us": us + 5.0,
            "corner_checks_passed": True,
            "cache_dir": req.get("cache_dir") or ("/tmp/m-" + str(us)),
            "cold_protocol": {
                "schema": "kernel-agent-rsi-cold/v1",
                "timing_mode": "cold",
                "samples": samples,
                "flush_bytes": 1024,
                "pre_call_flushes": samples,
                "aggregation": "median",
            },
            "environment_protocol": {
                "schema": "kernel-agent-rsi-env/v1",
                "backend": "noop",
                "before_percent": 0,
                "after_percent": 0,
            },
        }

    if req.get("cases"):
        print(json.dumps({"id": rid, "ok": True, "results": {str(c): make_case(c) for c in cases}}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": make_case(cases[0])}))
    sys.stdout.flush()
`
	if err := os.WriteFile(resPy, []byte(resCode), 0o755); err != nil {
		t.Fatal(err)
	}

	makeKern := func(hdr, launchBlock string) string {
		return "import torch\nimport torch.nn as nn\nimport triton\nimport triton.language as tl\n" + hdr + "\n@triton.jit\ndef _k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):\n    pid = tl.program_id(0)\n    offs = pid * BLOCK + tl.arange(0, BLOCK)\n    m = offs < n\n    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x):\n        o = torch.empty_like(x)\n        _k[(1,)](x, o, x.numel(), BLOCK=" + launchBlock + ")\n        return o\n"
	}
	ctrlPath := filepath.Join(dir, "ref.py")
	specA := filepath.Join(dir, "a.py")
	specB := filepath.Join(dir, "b.py")
	_ = os.WriteFile(ctrlPath, []byte(makeKern("# CTRL", "256")), 0o644)
	_ = os.WriteFile(specA, []byte(makeKern("BLOCK = 256", "256")), 0o644)
	_ = os.WriteFile(specB, []byte(makeKern("BLOCK = 512", "512")), 0o644)

	root := filepath.Join(dir, "camps")
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"rocm","vendor":"AMD","device_name":"RX 7900 XTX","arch":"gfx1100","device_count":1}`)
	svc := &CampaignService{
		Root:     root,
		FastWait: -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			ws32 := uint64(32)
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:      ctrlPath,
					Cases:            []int{1, 2},
					LintPolicy:       &verify.PreflightPolicy{Language: "triton", TargetBackend: "rocm", TargetWarpSize: &ws32},
					ArchSpec:         &verify.ArchSpec{Name: "gfx1100"},
					Monitor:          "mock",
					SearchResidentT2: true,
					TimingMode:       "cold",
					FlushBytes:       1024,
					PairedProcs:      3,
					PairedSamples:    2,
				},
			}, []string{resPy}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{}
			rw := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
			cfg.T1Resident = rw
			cfg.Verifier = vc
			return cfg, func() { rw.Close() }, nil
		},
		WorkerCmd: idleWorkerCmd,
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "no-noise-router"}); err != nil {
		t.Fatal(err)
	}
	wl := `{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","dtype":"float16","shape":[1,256],"numel":256}]},{"case":2,"tensors":[{"name":"x","dtype":"float16","shape":[16,256],"numel":4096}]}]}`
	_ = os.WriteFile(filepath.Join(root, "no-noise-router", "workloads.json"), []byte(wl), 0o644)

	var subIDs []string
	for _, p := range []string{specA, specB} {
		subRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "no-noise-router", Path: p, Parent: "root", Purpose: campaign.PurposeScore, Family: "tiling",
		})
		if err != nil {
			t.Fatal(err)
		}
		sid := subRaw.(SubmissionReply).ID
		subIDs = append(subIDs, sid)
		if err := svc.Worker(ctx, "no-noise-router", "job-"+sid); err != nil {
			t.Fatal(err)
		}
	}
	// Verify both specialists actually completed and entered the pool before sweep synthesis.
	dbCheck, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	for _, sid := range subIDs {
		sub, serr := dbCheck.GetSubmission(ctx, sid)
		if serr != nil || sub.State != store.SubmissionDone || !strings.Contains(sub.ResultJSON, `"verdict":"GAIN"`) {
			dbCheck.Close()
			t.Fatalf("expected specialist %s to complete as GAIN before sweep, got state=%q result=%s err=%v", sid, sub.State, sub.ResultJSON, serr)
		}
	}
	dbCheck.Close()

	swRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign: "no-noise-router", Mode: "synthesize", Promote: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	sw := swRaw.(CampaignSweepReply)
	if len(sw.Trials) != 1 || sw.Trials[0].ID != "bucket-router" || !sw.Trials[0].AllCorrect {
		t.Fatalf("expected Sweep(mode=synthesize) to build and evaluate bucket-router from both GAIN specialists before rejecting on marginal gain, got trials=%+v", sw.Trials)
	}
	if sw.Synthesized || sw.PromotedSubmission != nil {
		t.Fatalf("expected <1.5%% marginal router to be rejected (Synthesized=false, PromotedSubmission=nil), got %+v", sw)
	}
}

func TestSolFloorsUsMapsNonContiguousSubsetCasesByOneBasedID(t *testing.T) {
	dir := t.TempDir()
	ctrlPath := filepath.Join(dir, "reference.py")
	if err := os.WriteFile(ctrlPath, []byte("def run(x): return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	roofJSON := `{
  "shapes": {
    "0": {"semantic_Q_read_bytes": 1000000, "semantic_Q_write_bytes": 0, "semantic_W_flops": 0},
    "1": {"semantic_Q_read_bytes": 2000000, "semantic_Q_write_bytes": 0, "semantic_W_flops": 0},
    "2": {"semantic_Q_read_bytes": 30000000, "semantic_Q_write_bytes": 0, "semantic_W_flops": 0},
    "3": {"semantic_Q_read_bytes": 40000000, "semantic_Q_write_bytes": 0, "semantic_W_flops": 0},
    "4": {"semantic_Q_read_bytes": 500000000, "semantic_Q_write_bytes": 0, "semantic_W_flops": 0}
  }
}`
	if err := os.WriteFile(filepath.Join(dir, "roofline.json"), []byte(roofJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	bw := 1000.0 // 1000 GB/s => 1,000,000 B = 1.0 us
	r := &optimizeRun{
		baselineUs: map[int]float64{3: 100.0, 5: 1000.0},
		headroomUs: map[int]float64{},
		cfg: OptimizeConfig{
			ControlPath: ctrlPath,
			Cases:       []int{3, 5},
			ArchSpec:    &verify.ArchSpec{CopyBandwidthGBPS: &bw},
		},
	}
	floors := r.solFloorsUs()
	if math.Abs(floors[3]-30.0) > 1e-6 || math.Abs(floors[5]-500.0) > 1e-6 {
		t.Fatalf("expected 1-based subset cases [3,5] to map to 30.0 us and 500.0 us, got %+v", floors)
	}
}

func TestSweepSynthesizeSkipsPyTorchRootAndHarvestsNoisyScoreSpecialists(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	ctx := context.Background()
	dir := t.TempDir()
	resPy, bridgePy := writeM4ResidentAndBridge(t, dir)

	// ControlPath uses PyTorch torch.matmul (which fails T0 KP21 if Sweep mistakenly screens "root").
	pytorchRef := "# CONTROL_KERNEL\nimport torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x):\n        return torch.matmul(x, x.T)\n"
	mkModel := func(marker string) string {
		return "import torch\nimport torch.nn as nn\nimport triton\nimport triton.language as tl\n" + marker + "\n@triton.jit\ndef _k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):\n    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n    m = offs < N\n    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x):\n        out = torch.empty_like(x)\n        _k[(1,)](x, out, x.numel(), BLOCK=128)\n        return out\n"
	}
	ctrlPath := filepath.Join(dir, "reference.py")
	smallFast := filepath.Join(dir, "small128.py")
	largeFast := filepath.Join(dir, "large512.py")
	_ = os.WriteFile(ctrlPath, []byte(pytorchRef), 0o644)
	_ = os.WriteFile(smallFast, []byte(mkModel("BLOCK = 128")), 0o644)
	_ = os.WriteFile(largeFast, []byte(mkModel("BLOCK = 512")), 0o644)

	root := filepath.Join(dir, "camps")
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"cuda","vendor":"NVIDIA","device_name":"NVIDIA L4","arch":"sm_89","device_count":1}`)
	svc := &CampaignService{
		Root:     root,
		FastWait: -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:   ctrlPath,
					Cases:         []int{1, 2, 3, 4},
					LintPolicy:    &verify.PreflightPolicy{Language: "triton"},
					Monitor:       "mock",
					TimingMode:    "cold",
					FlushBytes:    1024,
					PairedProcs:   3,
					PairedSamples: 2,
				},
			}, []string{resPy, bridgePy}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridgePy}, SupportsMultiCase: true}
			rw := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
			cfg.T1Resident = rw
			cfg.Verifier = vc
			return cfg, func() { rw.Close() }, nil
		},
		WorkerCmd: []string{"/bin/sh", "-c", "sleep 2"},
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "glm53-noisy-synth"}); err != nil {
		t.Fatal(err)
	}
	wl := adapter.WorkloadReport{
		Available: true,
		Cases: []adapter.WorkloadCase{
			{Case: 1, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{1, 128}, DType: "bfloat16", NumEl: 128}}},
			{Case: 2, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{16, 128}, DType: "bfloat16", NumEl: 2048}}},
			{Case: 3, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{512, 1024}, DType: "bfloat16", NumEl: 524288}}},
			{Case: 4, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{4096, 1024}, DType: "bfloat16", NumEl: 4194304}}},
		},
	}
	wb, _ := json.MarshalIndent(wl, "", "  ")
	_ = os.WriteFile(filepath.Join(root, "glm53-noisy-synth", "workloads.json"), wb, 0o644)

	subARaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "glm53-noisy-synth", Path: smallFast, Parent: "root", Purpose: campaign.PurposeScore, Family: "small_tile",
	})
	if err != nil {
		t.Fatal(err)
	}
	subAID := subARaw.(SubmissionReply).ID
	if err := svc.Worker(ctx, "glm53-noisy-synth", "w1"); err != nil {
		t.Fatal(err)
	}

	subBRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "glm53-noisy-synth", Path: largeFast, Parent: subAID, Purpose: campaign.PurposeScore, Family: "large_tile",
	})
	if err != nil {
		t.Fatal(err)
	}
	subBID := subBRaw.(SubmissionReply).ID
	if err := svc.Worker(ctx, "glm53-noisy-synth", "w2"); err != nil {
		t.Fatal(err)
	}

	// Simulate L4 72W SW power-cap throttle marking Specialist B's top-level verdict "NOISY"
	// even though every shape passed correctness and cases 3 & 4 won GAIN.
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	err = db.WithTx(ctx, func(conn *sql.Conn) error {
		var rj string
		if e := conn.QueryRowContext(ctx, `SELECT result_json FROM campaign_submissions WHERE campaign_id = ? AND id = ?`, "glm53-noisy-synth", subBID).Scan(&rj); e != nil {
			return e
		}
		if !strings.Contains(rj, `"verdict":"REGRESSION_VS_PARENT"`) {
			return fmt.Errorf("expected specialist B initial verdict REGRESSION_VS_PARENT before NOISY rewrite, got %s", rj)
		}
		rj = strings.Replace(rj, `"verdict":"REGRESSION_VS_PARENT"`, `"verdict":"NOISY"`, 1)
		res, e := conn.ExecContext(ctx, `UPDATE campaign_submissions SET result_json = ?, retryable = 1 WHERE campaign_id = ? AND id = ?`, rj, "glm53-noisy-synth", subBID)
		if e != nil {
			return e
		}
		if n, _ := res.RowsAffected(); n != 1 {
			return fmt.Errorf("expected 1 row updated for specialist B, got %d", n)
		}
		var verifyRJ string
		if e := conn.QueryRowContext(ctx, `SELECT result_json FROM campaign_submissions WHERE campaign_id = ? AND id = ?`, "glm53-noisy-synth", subBID).Scan(&verifyRJ); e != nil {
			return e
		}
		if !strings.Contains(verifyRJ, `"verdict":"NOISY"`) {
			return fmt.Errorf("persisted specialist B result_json missing NOISY verdict: %s", verifyRJ)
		}
		return nil
	})
	_ = db.Close()
	if err != nil {
		t.Fatal(err)
	}

	swRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign: "glm53-noisy-synth", Mode: "synthesize", Promote: false,
	})
	if err != nil {
		t.Fatal(err)
	}
	sw := swRaw.(CampaignSweepReply)
	for _, tr := range sw.Trials {
		if tr.ID == "root" {
			t.Fatalf("expected Sweep(mode=synthesize) to skip PyTorch reference 'root', saw trial %+v", tr)
		}
	}
	if !sw.Synthesized || !sw.AllShapesCorrect || sw.GeomeanSpeedup < 4.15 {
		t.Fatalf("expected Sweep(mode=synthesize) to harvest all-correct NOISY score specialist and synthesize >=4.15x bucket router, got %+v", sw)
	}
	if sw.RoutingTable[3] != subBID || sw.RoutingTable[4] != subBID {
		t.Fatalf("expected NOISY specialist B (%s) selected for large cases 3 & 4 in RoutingTable, got %+v", subBID, sw.RoutingTable)
	}
}
