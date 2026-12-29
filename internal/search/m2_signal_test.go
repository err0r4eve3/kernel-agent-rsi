package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func writeM2ResidentAdapter(t *testing.T, dir string) string {
	t.Helper()
	script := filepath.Join(dir, "m2_resident.py")
	body := `#!/usr/bin/env python3
import json, os, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    src = open(req["source_path"]).read()
    is_ctrl = "CONTROL_KERNEL" in src
    is_corner_fail = "MOE_EAGER_FALLBACK" in src
    cases = req.get("cases") or [req.get("case", 1)]
    samples = max(2, int(req.get("samples") or 4))
    flush_bytes = int(req.get("flush_bytes") or 1024)

    def make_case(cid):
        cid = int(cid)
        if is_corner_fail:
            return {
                "source_sha256": "sha-corner-bad",
                "correct": False,
                "compile_ok": True,
                "n_regs": 64,
                "n_spills": 0,
                "shared_bytes": 4096,
                "corner_checks_passed": False,
                "corner_error": "corner_check[moe_topk_gating_softmax:grouped_8x4_n256]: Triton candidate fell back to slow PyTorch eager (aten::softmax, aten::topk)",
                "check_stderr": "corner_check[moe_topk_gating_softmax:grouped_8x4_n256]: Triton candidate fell back to slow PyTorch eager (aten::softmax, aten::topk)",
                "error_stage": "corner_check",
                "cache_dir": req.get("cache_dir") or "/tmp/corner-bad",
            }
        # 4 cases with very different scales:
        # Control: [20, 40, 100, 1000] us (total = 1160 us)
        # Candidate: [8, 16, 40, 1010] us (total = 1074 us, wait: make candidate [5, 10, 25, 1150] -> total_time 1190 SLOWER than 1160,
        # OR make all 4 cases faster in geomean: [8, 16, 50, 950] -> every case GAIN, geomean much higher than total_time!)
        ctrl_map = {1: 20.0, 2: 40.0, 3: 100.0, 4: 1000.0}
        cand_map = {1: 8.0, 2: 16.0, 3: 50.0, 4: 900.0}
        us = ctrl_map.get(cid, 50.0) if is_ctrl else cand_map.get(cid, 25.0)
        return {
            "source_sha256": "sha-ctrl" if is_ctrl else "sha-cand",
            "native_signature": "sig-ctrl" if is_ctrl else "sig-cand",
            "correct": True,
            "compile_ok": True,
            "samples_us": [us] * samples,
            "median_us": us,
            "gpu_event_us": us,
            "wall_us": us + 49.0,
            "n_regs": 32 if is_ctrl else 72,
            "n_spills": 0,
            "shared_bytes": 0 if is_ctrl else 8192,
            "corner_checks_passed": True,
            "cache_dir": req.get("cache_dir") or ("/tmp/ctrl" if is_ctrl else "/tmp/cand"),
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
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return script
}

func TestM2CampaignQuickAndScorePureGPUEventGeomeanMetadataSOLAndCorners(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	workerPy := writeM2ResidentAdapter(t, dir)
	rw := &adapter.ResidentWorker{Cmd: []string{"python3", workerPy}}
	defer rw.Close()

	ctrlPath := filepath.Join(dir, "control.py")
	candGood := filepath.Join(dir, "cand_good.py")
	candCornerBad := filepath.Join(dir, "cand_corner_bad.py")
	_ = os.WriteFile(ctrlPath, []byte("# CONTROL_KERNEL\nx = 1\n"), 0o644)
	_ = os.WriteFile(candGood, []byte("# FAST_TRITON\nx = 2\n"), 0o644)
	_ = os.WriteFile(candCornerBad, []byte("# MOE_EAGER_FALLBACK\nx = 3\n"), 0o644)

	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	ledgerDir := filepath.Join(dir, "camp-m2")
	l, err := campaign.StartLedger(context.Background(), db, campaign.StartOptions{
		ID:           "camp-m2",
		Dir:          ledgerDir,
		BaselinePath: ctrlPath,
		ConfigJSON:   "{}",
		SealFiles:    []string{workerPy},
	})
	if err != nil {
		t.Fatal(err)
	}
	l.WorkerCmd = []string{"/usr/bin/true"}

	// Leave ObjectiveMode empty to verify campaignRunConfig defaults to "geomean".
	baseCfg := OptimizeConfig{
		ControlPath:      ctrlPath,
		Cases:            []int{1, 2, 3, 4},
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
	}
	cfg := campaignRunConfig(baseCfg, l, hashContent("# CONTROL_KERNEL\nx = 1\n"))
	if cfg.ObjectiveMode != "geomean" {
		t.Fatalf("expected campaign default ObjectiveMode=geomean, got %q", cfg.ObjectiveMode)
	}

	// 1. Quick submission returns gpu_event_us, n_regs, n_spills, shared_bytes, 4-bucket SOL%, and corner_checks_passed.
	subQuick, _, err := l.Submit(context.Background(), campaign.SubmitRequest{
		Path: candGood, Purpose: campaign.PurposeQuick, ParentID: "root", Family: "fusion",
	})
	if err != nil {
		t.Fatal(err)
	}
	evQuick, err := evalSubmission(context.Background(), cfg, subQuick, l.SourcePath(subQuick.SourceSHA256, subQuick.SourceExt))
	if err != nil {
		t.Fatal(err)
	}
	var quickRes map[string]any
	if err := json.Unmarshal([]byte(evQuick.ResultJSON), &quickRes); err != nil {
		t.Fatal(err)
	}
	if quickRes["verdict"] != "PASS_FASTER" || quickRes["objective"] != "geomean" {
		t.Fatalf("unexpected quick verdict/objective: %+v", quickRes)
	}
	for _, key := range []string{"gpu_event_us", "wall_us", "n_regs", "n_spills", "shared_bytes", "corner_checks_passed", "weighted_sol_pct", "buckets"} {
		if _, ok := quickRes[key]; !ok {
			t.Fatalf("quick report missing %q: %+v", key, quickRes)
		}
	}
	if int(quickRes["n_regs"].(float64)) != 72 || int(quickRes["shared_bytes"].(float64)) != 8192 || quickRes["corner_checks_passed"] != true {
		t.Fatalf("unexpected quick compile/corner metadata: %+v", quickRes)
	}
	if len(quickRes["buckets"].([]any)) != 4 {
		t.Fatalf("expected 4 SOL buckets in quick report, got %+v", quickRes["buckets"])
	}

	// 2. Corner failure (moe grouped routing fallback) is intercepted in both quick and score.
	subCorner, _, err := l.Submit(context.Background(), campaign.SubmitRequest{
		Path: candCornerBad, Purpose: campaign.PurposeScore, ParentID: "root", Family: "moe_routing",
	})
	if err != nil {
		t.Fatal(err)
	}
	evCorner, err := evalSubmission(context.Background(), cfg, subCorner, l.SourcePath(subCorner.SourceSHA256, subCorner.SourceExt))
	if err != nil {
		t.Fatal(err)
	}
	var cornerScore ScoreOutcome
	if err := json.Unmarshal([]byte(evCorner.ResultJSON), &cornerScore); err != nil {
		t.Fatal(err)
	}
	if cornerScore.Accepted || cornerScore.Verdict != "INCORRECT" || cornerScore.CornerChecksPassed == nil || *cornerScore.CornerChecksPassed {
		t.Fatalf("expected corner check rejection in score, got %+v", cornerScore)
	}

	// 3. Full-shape score promotes by pure-kernel gpu_event_us geomean (48.05% reduction vs 15.69% total_time reduction!).
	subScore, _, err := l.Submit(context.Background(), campaign.SubmitRequest{
		Path: candGood, Purpose: campaign.PurposeScore, ParentID: "root", Family: "fusion",
	})
	if err != nil {
		t.Fatal(err)
	}
	evScore, err := evalSubmission(context.Background(), cfg, subScore, l.SourcePath(subScore.SourceSHA256, subScore.SourceExt))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(context.Background(), subScore.ID, evScore.SubmissionOutcome); err != nil {
		t.Fatal(err)
	}
	var scoreRes ScoreOutcome
	if err := json.Unmarshal([]byte(evScore.ResultJSON), &scoreRes); err != nil {
		t.Fatal(err)
	}
	if !scoreRes.Accepted || scoreRes.ObjectiveMode != "geomean" || len(scoreRes.Cases) != 4 {
		t.Fatalf("expected accepted geomean score on all 4 shapes, got %+v", scoreRes)
	}
	// Geomean ratio = ((8/20)*(16/40)*(50/100)*(900/1000))^(1/4) = (0.4*0.4*0.5*0.9)^0.25 = 0.072^0.25 = 0.5180 -> gain ~48.2% (whereas total_time gain is only (1160-974)/1160 = 16.0%)!
	if scoreRes.GainPct < 47.0 || scoreRes.GainPct > 49.5 {
		t.Fatalf("expected geomean gain ~48.2%% (not total_time ~16.0%%), got %.3f%% (%+v)", scoreRes.GainPct, scoreRes)
	}
	if scoreRes.NRegs == nil || *scoreRes.NRegs != 72 || scoreRes.SharedBytes == nil || *scoreRes.SharedBytes != 8192 {
		t.Fatalf("expected compile metadata on ScoreOutcome, got %+v", scoreRes)
	}
	if len(scoreRes.Buckets) != 4 || scoreRes.WeightedSOLPct <= 50.0 {
		t.Fatalf("expected 4-bucket SOL%% > 50%% on ScoreOutcome, got %.2f%% (%+v)", scoreRes.WeightedSOLPct, scoreRes.Buckets)
	}
	_ = fmt.Sprint(scoreRes.GPUEventUs)
}
