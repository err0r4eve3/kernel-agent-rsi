package funnel

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestMultiShapeEarlyStopAndSelectiveCaseTopUpSavesOver50Pct(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	dir := t.TempDir()
	countsPath := filepath.Join(dir, "counts.json")
	workerPy := filepath.Join(dir, "selective_worker.py")
	body := fmt.Sprintf(`#!/usr/bin/env python3
import json, os, sys

counts_path = %q
counts = {}

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    src = req.get("source_path", "")
    is_ctrl = "control" in os.path.basename(src)
    samples = max(2, int(req.get("samples") or 2))
    flush_bytes = int(req.get("flush_bytes") or 1024)
    cases = req.get("cases") or [int(req.get("case") or 1)]
    results = {}
    for c in cases:
        cid = int(c)
        k = str(cid)
        counts[k] = counts.get(k, 0) + 1
        call_no = counts[k]
        if is_ctrl:
            us = 100.0
            env_after = 0
        elif cid == 8:
            # Initial 3-pair window (calls <= 10: 2 T1 + 2 preflight + 6 T2) hits a transient GPU env spike
            # so case 8 is downgraded to NOISY and MUST trigger selective topUpT2; extra pairs are clean!
            us = 91.0
            env_after = 65 if (5 <= call_no <= 10) else 0
        else:
            # Cases 1..7 are cleanly 25%% faster with quiet env -> decided GAIN in initial 3-pair window!
            us = 75.0
            env_after = 0
        results[str(cid)] = {
            "source_sha256": "sha-ctrl" if is_ctrl else "sha-cand",
            "native_signature": "sig-ctrl" if is_ctrl else "sig-cand",
            "correct": True,
            "compile_ok": True,
            "samples_us": [us] * samples,
            "median_us": us,
            "gpu_event_us": us,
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
                "backend": "nvidia-smi" if env_after > 0 else "noop",
                "before_percent": 0,
                "after_percent": env_after,
            },
        }
    with open(counts_path, "w") as f:
        json.dump(counts, f)
    if req.get("cases"):
        print(json.dumps({"id": rid, "ok": True, "results": results}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": results[str(cases[0])]}))
    sys.stdout.flush()
`, countsPath)
	if err := os.WriteFile(workerPy, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}

	rw := &adapter.ResidentWorker{Cmd: []string{"python3", workerPy}}
	defer rw.Close()

	ctrl, cand := filepath.Join(dir, "control.py"), filepath.Join(dir, "cand.py")
	_ = os.WriteFile(ctrl, []byte("a = 1\n"), 0o644)
	_ = os.WriteFile(cand, []byte("a = 2\n"), 0o644)

	cases := []int{1, 2, 3, 4, 5, 6, 7, 8}
	rep, err := RunScreen(ScreenConfig{
		ControlPath: ctrl, CandidatePath: cand, Cases: cases,
		Adapter: &adapter.Runner{}, T1Resident: rw, ResidentT2: true,
		Verifier: vc, Monitor: "noop", TimingMode: "cold", FlushBytes: 1024,
		PairedProcs: 4, PairedSamples: 4, AdaptiveT2: true, SkipT0: true,
		ObjectiveMode: "geomean", DeviceIndex: nextFunnelDevice(),
		CacheFile: filepath.Join(dir, "cache.json"), OutputDir: filepath.Join(dir, "out"),
	})
	if err != nil {
		t.Fatalf("RunScreen failed: %v", err)
	}
	if rep.StageReached != "T2" {
		t.Fatalf("expected T2, got %s (%s)", rep.StageReached, rep.Reason)
	}

	raw, err := os.ReadFile(countsPath)
	if err != nil {
		t.Fatal(err)
	}
	var counts map[string]int
	if err := json.Unmarshal(raw, &counts); err != nil {
		t.Fatal(err)
	}
	totalCalls := 0
	for _, v := range counts {
		totalCalls += v
	}
	// Naive 8-pair T2 escalation across 8 cases = (2 T1 + 2 preflight + 16 T2) * 8 = 160 case evaluations.
	// With initial 3-pair window + selective top-up on case 8 only: 7*(2+2+6) + 1*(2+2+16) = 90 or 8*(2+2+6) = 80 (<= 56% of 160, >=44-50% T2 slot savings!).
	// Specifically in T2 timing slots alone: naive 8-pair = 16*8 = 128 T2 case-slots; ours = 6*7 + 16*1 = 58 (54.7% reduction) or 6*8 = 48 (62.5% reduction)!
	t2CaseSlots := totalCalls - 4*len(cases) // subtract 2 T1 + 2 T2 preflight per case
	const naiveT2Slots = 16 * 8              // 128
	if t2CaseSlots > naiveT2Slots/2 {
		t.Fatalf("expected >=50%% T2 case-slot reduction vs naive 8-pair escalation (%d), got %d T2 case-slots (counts=%v)",
			naiveT2Slots, t2CaseSlots, counts)
	}
	if !rep.PromotionStats.T2AdaptiveEscalated {
		t.Fatalf("expected T2AdaptiveEscalated=true when case 8 selectively topped up, got %+v", rep.PromotionStats)
	}
	if counts["8"] != 20 {
		t.Fatalf("expected uncertain case 8 to execute 20 slots (2 T1 + 2 pre + 16 T2), got %d (counts=%v)", counts["8"], counts)
	}
	for _, k := range []string{"1", "2", "3", "4", "5", "6", "7"} {
		if counts[k] != 10 {
			t.Fatalf("decided case %s (%d) must stay at 10 slots (2 T1 + 2 pre + 6 T2), counts=%v", k, counts[k], counts)
		}
	}
}

func TestMultiShapeSingleLuckyGainWithMajorityInconclusiveForcesTopUp(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	dir := t.TempDir()
	countsPath := filepath.Join(dir, "counts_maj.json")
	workerPy := filepath.Join(dir, "maj_worker.py")
	body := fmt.Sprintf(`#!/usr/bin/env python3
import json, os, sys
counts_path = %q
counts = {}
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    is_ctrl = "control" in os.path.basename(req.get("source_path", ""))
    samples = max(2, int(req.get("samples") or 2))
    flush_bytes = int(req.get("flush_bytes") or 1024)
    cases = req.get("cases") or [int(req.get("case") or 1)]
    results = {}
    for c in cases:
        cid = int(c)
        k = str(cid)
        counts[k] = counts.get(k, 0) + 1
        if is_ctrl:
            us = 100.0
        elif cid == 1:
            us = 70.0
        else:
            # Tiny 0.1%% difference stays INCONCLUSIVE across all pairs (<0.5%% floor).
            us = 99.9
        results[k] = {
            "source_sha256": "sha-ctrl" if is_ctrl else "sha-cand",
            "native_signature": "sig-ctrl" if is_ctrl else "sig-cand",
            "correct": True,
            "compile_ok": True,
            "samples_us": [us] * samples,
            "median_us": us,
            "gpu_event_us": us,
            "cache_dir": req.get("cache_dir") or ("/tmp/ctrl" if is_ctrl else "/tmp/cand"),
            "cold_protocol": {"schema": "kernel-agent-rsi-cold/v1", "timing_mode": "cold", "samples": samples, "flush_bytes": flush_bytes, "pre_call_flushes": samples, "aggregation": "median"},
            "environment_protocol": {"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0},
        }
    with open(counts_path, "w") as f:
        json.dump(counts, f)
    if req.get("cases"):
        print(json.dumps({"id": rid, "ok": True, "results": results}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": results[str(cases[0])]}))
    sys.stdout.flush()
`, countsPath)
	if err := os.WriteFile(workerPy, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	rw := &adapter.ResidentWorker{Cmd: []string{"python3", workerPy}}
	defer rw.Close()

	ctrl, cand := filepath.Join(dir, "control.py"), filepath.Join(dir, "cand.py")
	_ = os.WriteFile(ctrl, []byte("a = 1\n"), 0o644)
	_ = os.WriteFile(cand, []byte("a = 2\n"), 0o644)

	rep, err := RunScreen(ScreenConfig{
		ControlPath: ctrl, CandidatePath: cand, Cases: []int{1, 2, 3, 4, 5, 6, 7, 8},
		Adapter: &adapter.Runner{}, T1Resident: rw, ResidentT2: true,
		Verifier: vc, Monitor: "noop", TimingMode: "cold", FlushBytes: 1024,
		PairedProcs: 4, PairedSamples: 4, AdaptiveT2: true, SkipT0: true,
		ObjectiveMode: "geomean", DeviceIndex: nextFunnelDevice(),
		CacheFile: filepath.Join(dir, "cache.json"), OutputDir: filepath.Join(dir, "out"),
	})
	if err != nil {
		t.Fatalf("RunScreen failed: %v", err)
	}
	if !rep.PromotionStats.T2AdaptiveEscalated {
		t.Fatalf("expected majority-INCONCLUSIVE multi-shape run to escalate top-up instead of early-stopping on 1 lucky GAIN")
	}
	raw, _ := os.ReadFile(countsPath)
	var counts map[string]int
	_ = json.Unmarshal(raw, &counts)
	if counts["1"] != 10 || counts["2"] != 20 {
		t.Fatalf("expected decided case 1=10 slots and undecided case 2=20 slots, got %v", counts)
	}
}

func TestConfirmationSequentialEarlyStopOnHugeGainPreservesFullWindowOnMarginal(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	runConfirm := func(candCase1Us, candCase2Us float64) ScreenReport {
		dir := t.TempDir()
		script := filepath.Join(dir, "adapter.sh")
		body := fmt.Sprintf(`#!/bin/sh
action="$1"; shift
while [ $# -gt 0 ]; do
  case "$1" in
    --source) src="$2"; shift 2 ;;
    --cases|--case) cases="$2"; shift 2 ;;
    *) shift ;;
  esac
done
mk_one() {
  c="$1"
  case "$src" in
    *control*) side=ctrl; us=100 ;;
    *)
      side=cand
      if [ "$c" = "1" ]; then us=%.1f; else us=%.1f; fi
      ;;
  esac
  printf '{"source_sha256":"sha-%%s","native_signature":"sig-%%s","correct":true,"samples_us":[%%s,%%s,%%s,%%s],"median_us":%%s,"cache_dir":"/tmp/%%s","cold_protocol":{"schema":"%s","flush_bytes":1024,"samples":4,"pre_call_flushes":4,"aggregation":"median"},"environment_protocol":{"schema":"%s","backend":"mock","before_percent":0,"after_percent":0}}' "$side" "$side" "$us" "$us" "$us" "$us" "$us" "$side"
}
case "$action" in
  *-multi)
    out=""; IFS=,
    for c in $cases; do
      one=$(mk_one "$c")
      out="$out${out:+,}\"$c\":$one"
    done
    printf '{"results":{%%s}}\n' "$out" ;;
  *) mk_one "$cases"; printf '\n' ;;
esac
`, candCase1Us, candCase2Us, adapter.ColdSchema, adapter.EnvironmentSchema)
		if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
		ar := &adapter.Runner{BridgeCmd: []string{"sh", script}, SupportsMultiCase: true}
		ctrl, cand := filepath.Join(dir, "control.py"), filepath.Join(dir, "cand.py")
		_ = os.WriteFile(ctrl, []byte("a = 1\n"), 0o644)
		_ = os.WriteFile(cand, []byte("a = 2\n"), 0o644)
		rep, rerr := RunScreen(ScreenConfig{
			ControlPath: ctrl, CandidatePath: cand, Cases: []int{1, 2},
			Adapter: ar, Verifier: vc, Monitor: "noop", TimingMode: "cold", FlushBytes: 1024,
			PairedProcs: 8, PairedSamples: 4, Confirmation: true, SkipT0: true,
			ObjectiveMode: "geomean",
			CacheFile:     filepath.Join(dir, "cache.json"), OutputDir: filepath.Join(dir, "out"),
		})
		if rerr != nil {
			t.Fatalf("RunScreen(%.1f, %.1f) failed: %v", candCase1Us, candCase2Us, rerr)
		}
		return rep
	}

	// 1. Unanimous >=2.0x gain across all shapes (100us -> 25us on both shapes) stops cleanly after 4 pairs (8 T2 procs).
	huge := runConfirm(25.0, 25.0)
	if !huge.Passed || huge.PromotionStats.T2ProcsExecuted != 8 {
		t.Fatalf("expected unanimous >=2.0x confirmation to pass in 8 T2 procs (4 pairs), got passed=%v stats=%+v", huge.Passed, huge.PromotionStats)
	}

	// 2. Marginal 1.25x gain (100us -> 80us, GainPct=20% < 50%) completes all 8 pairs (16 T2 procs).
	marginal := runConfirm(80.0, 80.0)
	if !marginal.Passed || marginal.PromotionStats.T2ProcsExecuted != 16 {
		t.Fatalf("expected <2.0x confirmation to complete full 16 T2 procs (8 pairs), got passed=%v stats=%+v", marginal.Passed, marginal.PromotionStats)
	}

	// 3. Mixed shape gain (Case 1 = 5.0x [20us], Case 2 = 1.25x [80us], aggregate geomean = 2.50x >= 2.0x)
	// MUST NOT early-stop because Case 2 is below 2.0x (<50% reduction): must complete all 8 pairs (16 T2 procs).
	mixed := runConfirm(20.0, 80.0)
	if !mixed.Passed || mixed.PromotionStats.T2ProcsExecuted != 16 {
		t.Fatalf("expected mixed 5.0x + 1.25x confirmation to top up to full 16 T2 procs, got passed=%v stats=%+v", mixed.Passed, mixed.PromotionStats)
	}
}
