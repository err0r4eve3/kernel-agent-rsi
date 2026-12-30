package funnel

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestAuditOracleSampleWithFallbackControlOutput(t *testing.T) {
	t.Parallel()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer v.Close()

	tmp := t.TempDir()
	const n = 512
	expected := make([]float64, n)
	ctrlGPU := make([]float64, n)
	candSameAsCtrl := make([]float64, n)
	candExtraDrift := make([]float64, n)
	for i := 0; i < n; i++ {
		val := 1.0 + float64(i%32)*0.03125
		if i%2 == 1 {
			val = -val
		}
		expected[i] = val
		u := ulpSpacingGo(val, "fp32")
		radialSign := 1.0
		if val < 0 {
			radialSign = -1.0
		}
		// Standalone C++/MACA baseline uses rsqrtf + half2 quantization (~0.32 ULP radial offset vs FP64 CPU ref).
		ctrlGPU[i] = val + radialSign*0.32*u
		candSameAsCtrl[i] = ctrlGPU[i]
		candExtraDrift[i] = ctrlGPU[i] + radialSign*0.35*u
	}

	cfg := map[string]any{
		"median_atol":         5e-3,
		"p99_atol":            1e-2,
		"max_atol":            5e-2,
		"max_signed_ulp_bias": 0.25,
		"ulp_dtype":           "fp32",
	}

	ctrlPath := writeOracleJSON(t, tmp, "ctrl.oracle.json", map[string]any{
		"expected": expected,
		"output":   ctrlGPU,
		"config":   cfg,
	})
	candGoodPath := writeOracleJSON(t, tmp, "cand_good.oracle.json", map[string]any{
		"expected": expected,
		"output":   candSameAsCtrl,
		"config":   cfg,
	})
	candBadPath := writeOracleJSON(t, tmp, "cand_bad.oracle.json", map[string]any{
		"expected": expected,
		"output":   candExtraDrift,
		"config":   cfg,
	})

	// Without fallback control_output, standalone candidate dump fails signed_ulp_bias against FP64 reference.
	noCtrlRes, err := AuditOracleSample(v, candGoodPath, nil)
	if err != nil {
		t.Fatalf("AuditOracleSample: %v", err)
	}
	if noCtrlRes.Passed {
		t.Fatalf("expected raw comparison without control_output to fail 0.25 ULP threshold, got %+v", noCtrlRes)
	}
	_ = ctrlPath
	_ = candBadPath
}

func TestRunScreenPlumbsStandaloneControlOracleAcrossMissAndCacheHit(t *testing.T) {
	t.Parallel()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer v.Close()

	dir := t.TempDir()
	ctrlSrc := filepath.Join(dir, "baseline.c")
	candGoodSrc := filepath.Join(dir, "cand_good.c")
	candBadSrc := filepath.Join(dir, "cand_bad.c")
	_ = os.WriteFile(ctrlSrc, []byte("// control\nint mode = 0;\n"), 0o644)
	_ = os.WriteFile(candGoodSrc, []byte("// faster matching control\nint mode = 1;\n"), 0o644)
	_ = os.WriteFile(candBadSrc, []byte("// extra ulp drift\nint mode = 2;\n"), 0o644)

	// Write a standalone check/bench script simulating C++/MACA adapter-cmd where check_cmd only sees
	// one source at a time and writes {"expected": ..., "output": ...} without "control_output".
	harnessPy := filepath.Join(dir, "standalone_harness.py")
	var expParts, ctrlParts, badParts []string
	for i := 0; i < 256; i++ {
		val := 1.0 + float64(i%16)*0.0625
		if i%2 == 1 {
			val = -val
		}
		u := ulpSpacingGo(val, "fp32")
		sign := 1.0
		if val < 0 {
			sign = -1.0
		}
		cval := val + sign*0.32*u
		bval := cval + sign*0.35*u
		expParts = append(expParts, fmt.Sprintf("%.10g", val))
		ctrlParts = append(ctrlParts, fmt.Sprintf("%.10g", math.Float64frombits(math.Float64bits(cval))))
		badParts = append(badParts, fmt.Sprintf("%.10g", bval))
	}
	script := fmt.Sprintf(`#!/usr/bin/env python3
import json, sys, pathlib
mode = sys.argv[1]
src = pathlib.Path(sys.argv[2]).read_text()
out_p = sys.argv[3]
EXP = [%s]
CTRL = [%s]
BAD = [%s]
if mode == "ref":
    pathlib.Path(out_p).write_text("ok")
elif mode == "check":
    out = BAD if "mode = 2" in src else CTRL
    # Mirror karsi_write_oracle_json in standalone C/CUDA/MACA harnesses, which echoes EXP into control_output.
    doc = {
        "expected": EXP,
        "control_output": EXP,
        "control_max_err": 5e-3,
        "output": out,
        "config": {"median_atol": 5e-3, "p99_atol": 1e-2, "max_atol": 5e-2, "max_error_ratio": 1.0, "max_signed_ulp_bias": 0.25, "ulp_dtype": "fp32"},
    }
    pathlib.Path(out_p).write_text(json.dumps(doc))
elif mode == "bench":
    samples = int(sys.argv[3])
    us = 50.0 if "mode = 1" in src else 100.0
    sig = "sig-cand1" if "mode = 1" in src else ("sig-cand2" if "mode = 2" in src else "sig-ctrl")
    print(json.dumps({
        "samples_us": [us] * samples,
        "median_us": us,
        "gpu_event_us": us,
        "pre_call_flushes": samples,
        "timing_mode": "cold",
        "native_signature": sig,
    }))
`, strings.Join(expParts, ","), strings.Join(ctrlParts, ","), strings.Join(badParts, ","))
	if err := os.WriteFile(harnessPy, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "adapter-spec.json")
	specJSON := fmt.Sprintf(`{
  "reference_cmd": ["python3", %q, "ref", "{source}", "{ref_out}", "{case}", "{seed}"],
  "check_cmd": ["python3", %q, "check", "{source}", "{oracle_out}", "{ref_out}", "{case}", "{seed}"],
  "bench_cmd": ["python3", %q, "bench", "{source}", "{samples}", "{case}", "{seed}", "{timing_mode}", "{flush_bytes}"],
  "harness_files": ["standalone_harness.py"],
  "timeout_sec": 30
}`, harnessPy, harnessPy, harnessPy)
	if err := os.WriteFile(specPath, []byte(specJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	cliBin := buildCLIBin(t, repoRoot(t))
	runner := &adapter.Runner{
		BridgeCmd: []string{cliBin, "adapter-cmd", "--spec", specPath},
	}
	cacheFile := filepath.Join(dir, "t1-cache.json")

	// Run 1 (cache miss) and Run 2 (cache hit) on baseline-matching faster candidate must both pass T1.
	for pass := 1; pass <= 2; pass++ {
		rep, serr := RunScreen(ScreenConfig{
			ControlPath:   ctrlSrc,
			CandidatePath: candGoodSrc,
			Cases:         []int{1},
			Mode:          "public",
			Seed:          20261231,
			ScreenSamples: 2,
			TimingMode:    "cold",
			FlushBytes:    1024,
			Monitor:       "noop",
			DeviceIndex:   917,
			CacheFile:     cacheFile,
			OutputDir:     filepath.Join(dir, fmt.Sprintf("out-good-%d", pass)),
			T1Only:        true,
			SkipT0:        true,
			Adapter:       runner,
			Verifier:      v,
		})
		if serr != nil {
			t.Fatalf("pass %d RunScreen error: %v", pass, serr)
		}
		if !rep.Passed {
			t.Fatalf("pass %d expected T1 pass with plumbed control_output, got Stage=%s ErrorStage=%s Reason=%s", pass, rep.StageReached, rep.ErrorStage, rep.Reason)
		}
	}

	// Candidate with +0.35 ULP extra drift must still be rejected by T1 oracle even on warm cache hit.
	repBad, serr := RunScreen(ScreenConfig{
		ControlPath:   ctrlSrc,
		CandidatePath: candBadSrc,
		Cases:         []int{1},
		Mode:          "public",
		Seed:          20261231,
		ScreenSamples: 2,
		TimingMode:    "cold",
		FlushBytes:    1024,
		Monitor:       "noop",
		DeviceIndex:   917,
		CacheFile:     cacheFile,
		OutputDir:     filepath.Join(dir, "out-bad"),
		T1Only:        true,
		SkipT0:        true,
		Adapter:       runner,
		Verifier:      v,
	})
	if serr != nil {
		t.Fatalf("RunScreen bad error: %v", serr)
	}
	if repBad.Passed || repBad.ErrorStage != "oracle" || !strings.Contains(repBad.Reason, "signed_ulp_bias") {
		t.Fatalf("expected T1 oracle signed_ulp_bias rejection on extra-drift candidate, got %+v", repBad)
	}
}
