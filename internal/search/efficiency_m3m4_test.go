package search

import (
	"context"
	"database/sql"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestMicroKernelMedianSmootherAvoidsSinglePointJitterFragmentation(t *testing.T) {
	cases := []int{1, 2, 3, 4, 5, 6}
	baseUs := map[int]float64{1: 20, 2: 20, 3: 20, 4: 40, 5: 40, 6: 40}
	wls := []adapter.WorkloadCase{
		{Case: 1, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{1, 128}, NumEl: 128}}},
		{Case: 2, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{4, 128}, NumEl: 512}}},
		{Case: 3, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{16, 128}, NumEl: 2048}}},
		{Case: 4, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{256, 128}, NumEl: 32768}}},
		{Case: 5, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{1024, 128}, NumEl: 131072}}},
		{Case: 6, Tensors: []adapter.WorkloadTensor{{Name: "x", Shape: []int64{4096, 128}, NumEl: 524288}}},
	}
	makeKern := func(block string) string {
		return `import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = ` + block + `

@triton.jit
def _k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(triton.cdiv(x.numel(), BLOCK),)](x, out, x.numel(), BLOCK=BLOCK)
        return out
`
	}

	// Specialist A wins the <15 us micro-kernel regime overall (5.2us, 6.4us jitter spike, 5.3us),
	// whereas Specialist B wins the large regime (10.0us, 10.5us, 11.0us vs 24–26us) and happens to
	// measure 6.1us on middle micro-shape 2 due to 0.3us timing quantum noise.
	// Without <15 us 3-point median smoothing, DP either fragments into 4 segments (failing maxSegments=3 / switchPenalty)
	// or misroutes case 2. With 3-point smoothing, cases {1,2,3} stay routed cleanly to A and {4,5,6} to B!
	res, ok, err := SynthesizePythonBucketRouter(cases, baseUs, wls, []PythonSpecialist{
		{
			ID:              "small_fast",
			Source:          makeKern("128"),
			NativeSignature: "sig-128",
			CaseLatenciesUs: map[int]float64{1: 5.2, 2: 6.4, 3: 5.3, 4: 24.0, 5: 25.0, 6: 26.0},
		},
		{
			ID:              "large_fast",
			Source:          makeKern("512"),
			NativeSignature: "sig-512",
			CaseLatenciesUs: map[int]float64{1: 7.4, 2: 6.1, 3: 7.5, 4: 10.0, 5: 10.5, 6: 11.0},
		},
	})
	if err != nil || !ok {
		t.Fatalf("expected clean 2-regime micro-kernel synthesis, got ok=%v err=%v", ok, err)
	}
	if res.CaseToVariantID[1] != "small_fast" || res.CaseToVariantID[2] != "small_fast" || res.CaseToVariantID[3] != "small_fast" {
		t.Fatalf("expected <15us smoother to keep cases 1..3 in small_fast without single-point jitter split, got %v", res.CaseToVariantID)
	}
	if res.CaseToVariantID[4] != "large_fast" || res.CaseToVariantID[5] != "large_fast" || res.CaseToVariantID[6] != "large_fast" {
		t.Fatalf("expected cases 4..6 in large_fast, got %v", res.CaseToVariantID)
	}
}

func TestInlineNextStateComplementarySignalCrossRouteSweepAndPreFinishQuotaExempt(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// Resident worker (T1 single-shot) purposefully adds +35% warm/JIT penalty to the synthesized router
	// ("select_bucket_slot") so T1 single-shot GeomeanSpeedup (~2.95x) looks SLOWER than paired-T2 bestGeo (3.00x),
	// reproducing the exact cold/warm route mismatch from last night's 7 missed campaigns!
	// Meanwhile, paired T2 bridge ("m4_bridge.py") measures the true paired latencies [6, 8, 15, 40] -> 4.229x.
	resPy := filepath.Join(dir, "t1_mismatched_resident.py")
	resBody := `#!/usr/bin/env python3
import hashlib, json, sys

def t1_us(src: str, cid: int) -> float:
    ctrl = {1: 30.0, 2: 32.0, 3: 60.0, 4: 160.0}[cid]
    if "CONTROL_KERNEL" in src:
        return ctrl
    if "select_bucket_slot" in src:
        # Simulated T1 cold-JIT inflation on synthesized router: looks ~2.4x on T1 (< single best 2.74x),
        # even though both constituent specialists were already proven in paired T2!
        return {1: 12.0, 2: 14.0, 3: 26.0, 4: 68.0}[cid]
    if "BLOCK = 128" in src:
        return {1: 6.0, 2: 8.0, 3: 35.0, 4: 95.0}[cid]
    if "BLOCK = 512" in src:
        return {1: 18.0, 2: 16.0, 3: 15.0, 4: 40.0}[cid]
    return ctrl

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    src = open(req["source_path"]).read()
    compile(src, req["source_path"], "exec")
    sha = hashlib.sha256(src.encode()).hexdigest()
    samples = max(2, int(req.get("samples") or 2))
    flush = int(req.get("flush_bytes") or 1024)
    def mk(c):
        c = int(c)
        us = t1_us(src, c)
        return {
            "source_sha256": sha, "native_signature": "sig-" + sha[:12],
            "correct": True, "compile_ok": True, "corner_checks_passed": True,
            "samples_us": [us]*samples, "median_us": us, "gpu_event_us": us,
            "cache_dir": req.get("cache_dir") or ("/tmp/" + sha[:8]),
            "cold_protocol": {"schema": "kernel-agent-rsi-cold/v1", "timing_mode": "cold", "samples": samples, "flush_bytes": flush, "pre_call_flushes": samples, "aggregation": "median"},
            "environment_protocol": {"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0},
        }
    if req.get("cases"):
        print(json.dumps({"id": rid, "ok": True, "results": {str(c): mk(c) for c in req["cases"]}}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": mk(req.get("case", 1))}))
    sys.stdout.flush()
`
	if err := os.WriteFile(resPy, []byte(resBody), 0o755); err != nil {
		t.Fatal(err)
	}
	_, bridgePy := writeM4ResidentAndBridge(t, dir)

	ctrlPath := filepath.Join(dir, "mla_paged_decode.py")
	mkModel := func(marker string) string {
		return `import torch
import torch.nn as nn
import triton
import triton.language as tl

` + marker + `

@triton.jit
def _k(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        _k[(1,)](x, out, x.numel(), BLOCK=128)
        return out
`
	}
	if err := os.WriteFile(ctrlPath, []byte(mkModel("# CONTROL_KERNEL\nBLOCK = 256")), 0o644); err != nil {
		t.Fatal(err)
	}
	largeFastPath := filepath.Join(dir, "cand_large512.py")
	if err := os.WriteFile(largeFastPath, []byte(mkModel("BLOCK = 512")), 0o644); err != nil {
		t.Fatal(err)
	}
	smallFastPath := filepath.Join(dir, "cand_small128.py")
	if err := os.WriteFile(smallFastPath, []byte(mkModel("BLOCK = 128")), 0o644); err != nil {
		t.Fatal(err)
	}

	kbDir, _ := filepath.Abs("../../kb")
	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatalf("kb.Load(%s): %v", kbDir, err)
	}
	hwDir, _ := filepath.Abs("../../hardware")
	root := filepath.Join(dir, "campaigns")
	memRoot := filepath.Join(root, "memory")
	t.Setenv("KARSI_MOCK_ENV_FINGERPRINT_JSON", `{"backend":"cuda","vendor":"NVIDIA","device_name":"NVIDIA A100","arch":"sm_80","device_count":1}`)

	svc := &CampaignService{
		Root:     root,
		FastWait: -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:      ctrlPath,
					Cases:            []int{1, 2, 3, 4},
					LintPolicy:       &verify.PreflightPolicy{Language: "triton"},
					HardwareDir:      hwDir,
					MemoryRoot:       memRoot,
					Monitor:          "mock",
					SearchResidentT2: false,
					TimingMode:       "cold",
					FlushBytes:       1024,
					PairedProcs:      3,
					PairedSamples:    2,
				},
			}, []string{resPy, bridgePy}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{"python3", bridgePy}, SupportsMultiCase: true}
			rw := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
			cfg.T1Resident = rw
			cfg.Verifier = vc
			cfg.KBStore = kbs
			ms, err := memory.Open(cfg.MemoryRoot, vc)
			if err != nil {
				rw.Close()
				return cfg, nil, err
			}
			cfg.MemoryStore = ms
			return cfg, func() {
				ms.Close()
				rw.Close()
			}, nil
		},
		WorkerCmd: idleWorkerCmd,
	}

	startRaw, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "eff-m3m4"})
	if err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	opening := startRaw.(CampaignNextView)
	// 1. Verify opening CampaignNextView populates arch-filtered RecommendedKBCards (<=4 cards, zero gfx1100/maca contamination).
	if len(opening.RecommendedKBCards) == 0 || len(opening.RecommendedKBCards) > 4 {
		t.Fatalf("expected 1..4 arch-filtered RecommendedKBCards on opening view, got %v", opening.RecommendedKBCards)
	}
	for _, line := range opening.RecommendedKBCards {
		if strings.Contains(line, "gfx1100-") || strings.Contains(line, "maca-") {
			t.Fatalf("sm_80 opening RecommendedKBCards leaked cross-arch card: %s", line)
		}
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
	if err := os.WriteFile(filepath.Join(root, "eff-m3m4", "workloads.json"), wb, 0o644); err != nil {
		t.Fatal(err)
	}

	// 2. Submit Specialist A (BLOCK=128: geomean 2.757x, fast on cases 1 & 2) -> becomes reigning champion.
	subARaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "eff-m3m4", Path: smallFastPath, Parent: "root", Purpose: "score", Family: "small_tile",
	})
	if err != nil {
		t.Fatal(err)
	}
	subAID := subARaw.(SubmissionReply).ID
	if err := svc.Worker(ctx, "eff-m3m4", "w1"); err != nil {
		t.Fatal(err)
	}
	resARaw, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "eff-m3m4", Submission: subAID})
	if err != nil {
		t.Fatal(err)
	}
	resA := resARaw.(SubmissionReply)
	if resA.NextState == nil || resA.NextState.BestID != subAID || resA.NextState.ParentID != subAID || resA.NextState.BestGainPct <= 50.0 {
		t.Fatalf("expected inline NextState pointing to new champion %s, got %+v", subAID, resA.NextState)
	}

	// 3. Submit Specialist B (BLOCK=512: geomean 2.702x < 2.757x -> REGRESSION_VS_PARENT,
	//    but wins Case 3 [15 vs 35 us] & Case 4 [40 vs 95 us] by >=55%!).
	//    Verify SubmissionReply.NextState emits ComplementaryWinCases=[3,4] and SynthesisHeadroomPct >= 50%!
	subBRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "eff-m3m4", Path: largeFastPath, Parent: subAID, Purpose: "score", Family: "large_tile",
	})
	if err != nil {
		t.Fatal(err)
	}
	subBID := subBRaw.(SubmissionReply).ID
	if err := svc.Worker(ctx, "eff-m3m4", "w2"); err != nil {
		t.Fatal(err)
	}
	resBRaw, err := svc.Result(ctx, tools.CampaignResultArgs{Campaign: "eff-m3m4", Submission: subBID})
	if err != nil {
		t.Fatal(err)
	}
	resB := resBRaw.(SubmissionReply)
	if resB.NextState == nil || len(resB.NextState.ComplementaryWinCases) != 2 ||
		resB.NextState.ComplementaryWinCases[0] != 3 || resB.NextState.ComplementaryWinCases[1] != 4 ||
		resB.NextState.SynthesisHeadroomPct < 50.0 {
		t.Fatalf("expected ComplementaryWinCases=[3 4] and SynthesisHeadroomPct>=50%% on mixed-effect regression, got %+v", resB.NextState)
	}
	if !strings.Contains(resB.NextStep, "Complementary specialist") {
		t.Fatalf("expected NextStep to highlight complementary specialist synthesis, got %q", resB.NextStep)
	}

	// 4. Verify campaign_sweep(mode="synthesize", promote=false) succeeds even when T1 single-shot timing
	//    on the synthesized router is inflated (2.4x < T2 bestGeo 2.739x), using okVerify + paired-T2 ExpectedGeomean (4.229x)!
	swRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign: "eff-m3m4", Mode: "synthesize", Promote: false,
	})
	if err != nil {
		t.Fatalf("Sweep(mode=synthesize) failed: %v", err)
	}
	swRep := swRaw.(CampaignSweepReply)
	if !swRep.Synthesized || !swRep.AllShapesCorrect || swRep.GeomeanSpeedup < 4.15 {
		t.Fatalf("expected cross-route-safe synthesize to succeed with >=4.15x ExpectedGeomean, got %+v", swRep)
	}

	// 5. Insert an unrelated QuotaExempt submission (e.g. auto-promoted score or system record with Family != "bucket_router_synthesis")
	//    and verify Finish() STILL runs tryPreFinishAutoSynthesize and confirms the ~4.23x synthesized router!
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	err = db.WithTx(ctx, func(conn *sql.Conn) error {
		_, e := conn.ExecContext(ctx,
			`UPDATE campaign_submissions SET quota_exempt = 1 WHERE campaign_id = ? AND id = ?`,
			"eff-m3m4", subBID,
		)
		return e
	})
	_ = db.Close()
	if err != nil {
		t.Fatal(err)
	}

	zero := 0
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "eff-m3m4", WaitSeconds: &zero})
	if err != nil {
		t.Fatalf("Finish failed: %v", err)
	}
	// Pump worker until auto-synthesized score + confirmation complete.
	for i := 0; i < 6; i++ {
		if rep, ok := finRaw.(CampaignReport); ok && rep.State == "closed" && rep.Champion != nil {
			break
		}
		if err := svc.Worker(ctx, "eff-m3m4", "w-fin"); err != nil {
			t.Fatalf("Worker failed: %v", err)
		}
		finRaw, err = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "eff-m3m4", WaitSeconds: &zero})
		if err != nil {
			t.Fatalf("Finish poll failed: %v", err)
		}
	}
	finRep, ok := finRaw.(CampaignReport)
	if !ok || finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED CampaignReport after pre-finish auto-synthesis, got %#v", finRaw)
	}
	// Without auto-synthesis, GainPct would be ~63.5% (2.74x). With auto-synthesis, GainPct is ~76.4% (4.23x)!
	if finRep.Champion.GainPct < 72.0 {
		t.Fatalf("expected pre-finish auto-synthesis to promote ~76.4%% (4.23x) router despite unrelated QuotaExempt record, got %.2f%% (%+v)", finRep.Champion.GainPct, finRep.Champion)
	}
}

func TestSingleLineCaseWorkloadsAndBottleneckSaturationSignature(t *testing.T) {
	dir := t.TempDir()
	oc := &openCampaign{Ledger: &campaign.Ledger{Dir: dir}}
	var cases []adapter.WorkloadCase
	for i := 1; i <= 6; i++ {
		cases = append(cases, adapter.WorkloadCase{
			Case: i,
			Tensors: []adapter.WorkloadTensor{
				{Name: "q", Shape: []int64{int64(i), 32, 128}, DType: "bfloat16"},
				{Name: "k_cache", Shape: []int64{int64(i), 4096, 2, 128}, DType: "bfloat16"},
				{Name: "v_cache", Shape: []int64{int64(i), 4096, 2, 128}, DType: "bfloat16"},
				{Name: "cache_seqlens", Shape: []int64{int64(i)}, DType: "int32"},
				{Name: "attn_gate", Shape: []int64{int64(i), 4096}, DType: "bfloat16"},
			},
		})
	}
	wb, _ := json.Marshal(adapter.WorkloadReport{Available: true, Cases: cases})
	if err := os.WriteFile(filepath.Join(dir, "workloads.json"), wb, 0o644); err != nil {
		t.Fatal(err)
	}
	lines, _ := oc.workloads()
	if len(lines) != 6 {
		t.Fatalf("expected 6 compact 1-line-per-case workload entries (no truncation at 24 tensors), got %d: %v", len(lines), lines)
	}
	if !strings.HasPrefix(lines[5], "case 6:") || !strings.Contains(lines[5], "attn_gate") {
		t.Fatalf("expected case 6 inline with all 5 tensors, got %q", lines[5])
	}

	// Verify hardware-counter-free UnifiedBottleneckSignature & 75% saturation mask.
	bSpill, _, _ := classifySubmissionBottleneck(`{"n_spills":1404,"n_regs":256,"gpu_event_us":165.4,"physical_roofline_pct":28.5}`)
	if bSpill != "REGISTER_OR_SRAM_SPILL" {
		t.Fatalf("expected REGISTER_OR_SRAM_SPILL, got %q", bSpill)
	}
	bVar, roof, sat := classifySubmissionBottleneck(`{"n_spills":0,"gpu_event_us":95.0,"physical_roofline_pct":52.0,"buckets":[{"bucket":"B0_TINY","speedup_vs_root":4.2,"physical_roofline_pct":18.0},{"bucket":"B3_LARGE","speedup_vs_root":19.5,"physical_roofline_pct":78.4}]}`)
	if bVar != "VARLEN_TAIL_IMBALANCE" || roof != 52.0 || len(sat) != 1 || !strings.HasPrefix(sat[0], "B3_LARGE") {
		t.Fatalf("unexpected bottleneck signature: bound=%q roof=%.1f sat=%v", bVar, roof, sat)
	}
	// Also verify ScoreOutcome JSON (where physical_roofline_pct lives inside buckets[]) derives roofPct & MEM_BANDWIDTH_BOUND.
	bScore, roofScore, _ := classifySubmissionBottleneck(`{"verdict":"FASTER","gpu_event_us":82.0,"buckets":[{"bucket":"B0_SMALL","speedup_vs_root":6.0,"physical_roofline_pct":48.0},{"bucket":"B2_LARGE","speedup_vs_root":8.5,"physical_roofline_pct":64.0}]}`)
	if bScore != "MEM_BANDWIDTH_BOUND" || roofScore != 56.0 {
		t.Fatalf("expected ScoreOutcome bucket fallback MEM_BANDWIDTH_BOUND/56.0, got bound=%q roof=%.1f", bScore, roofScore)
	}

	// Regression for Wave 2 fi-dsa-l4-h1: sparse -1 padded index tensors must discount unused KV cache pool pages
	// in solFloorsUs() so a 10% sparse workload does not falsely report 100% ROOFLINE_SATURATED.
	dsaDir := t.TempDir()
	dsaWL := `{
  "cases": [{
    "case": 1,
    "axes": {"num_tokens": 12, "topk": 2048, "page_size": 64},
    "tensors": [
      {"name": "ckv_cache", "shape": [6000, 64, 1, 512], "dtype": "bfloat16", "numel": 196608000},
      {"name": "sparse_indices", "shape": [12, 2048], "dtype": "int32", "numel": 24576, "valid_fraction": 0.10, "valid_rule": "index >= 0"}
    ]
  }]
}`
	if err := os.WriteFile(filepath.Join(dsaDir, "workloads.json"), []byte(dsaWL), 0o644); err != nil {
		t.Fatal(err)
	}
	bw300 := 300.0
	dsaRun := &optimizeRun{
		outDir: dsaDir,
		cfg:    OptimizeConfig{Cases: []int{1}, ArchSpec: &verify.ArchSpec{CopyBandwidthGBPS: &bw300}},
	}
	floors := dsaRun.solFloorsUs()
	// 10% of 24,576 indices = 2,458 valid tokens * 512 * 2B = ~2.52 MB + 98 KB indices -> ~8.7 us at 300 GB/s (NOT ~84 MB / 280 us!).
	if floors[1] <= 5.0 || floors[1] >= 20.0 {
		t.Fatalf("expected sparse valid_fraction-discounted floor in (5, 20) us at 300 GB/s, got %.3f us", floors[1])
	}
}
