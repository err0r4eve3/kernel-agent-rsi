package funnel

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func writeResidentWorkerForFunnel(t *testing.T, dir string, candUs float64) string {
	t.Helper()
	script := filepath.Join(dir, "res_worker.py")
	body := fmt.Sprintf(`#!/usr/bin/env python3
import json, os, sys

pid_file = os.path.join(%q, "worker.pid")
with open(pid_file, "w") as f:
    f.write(str(os.getpid()) + "\n")

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    src = req.get("source_path", "")
    is_ctrl = "control" in os.path.basename(src)
    us = 100.0 if is_ctrl else %f
    samples = max(2, int(req.get("samples") or 2))
    flush_bytes = int(req.get("flush_bytes") or 1024)
    # Trigger clock drift or foreign intrusion mid-run if requested.
    cnt_file = os.path.join(%q, "slot.cnt")
    n = int(open(cnt_file).read().strip()) + 1 if os.path.exists(cnt_file) else 1
    open(cnt_file, "w").write(str(n))
    one = {
        "source_sha256": "sha-ctrl" if is_ctrl else "sha-cand",
        "native_signature": "sig-ctrl" if is_ctrl else "sig-cand",
        "correct": True,
        "compile_ok": True,
        "samples_us": [us] * samples,
        "median_us": us,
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
        print(json.dumps({"id": rid, "ok": True, "results": {str(c): dict(one) for c in req["cases"]}}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": one}))
    sys.stdout.flush()
`, dir, candUs, dir)
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return script
}

func installFakeSMIForBackends(t *testing.T, dir, mode string) {
	t.Helper()
	pidFile := filepath.Join(dir, "worker.pid")
	cntFile := filepath.Join(dir, "slot.cnt")
	// PID 1 (init/launchd) is guaranteed to exist and NOT belong to the resident worker's PGID.
	foreignPID := 1

	nvScript := fmt.Sprintf(`#!/bin/sh
slot=$(cat %q 2>/dev/null || echo 0)
case "$*" in
  *--query-compute-apps=pid*)
    [ -f %q ] && cat %q
    if [ %q = "intrude" ] && [ "$slot" -ge 9 ]; then
      echo "%d"
    fi
    ;;
  *--query-gpu=utilization.gpu,clocks.sm*)
    clk=2040
    if [ %q = "clock_drift" ] && [ "$slot" -ge 9 ]; then
      clk=1200
    fi
    echo "35, $clk, 45, 0x0000000000000000"
    ;;
  *)
    echo "0"
    ;;
esac
`, cntFile, pidFile, pidFile, mode, foreignPID, mode)

	rocmScript := fmt.Sprintf(`#!/bin/sh
slot=$(cat %q 2>/dev/null || echo 0)
case "$*" in
  *--showpids*)
    echo "PID   PROCESS NAME"
    if [ -f %q ]; then echo "$(cat %q) python3"; fi
    if [ %q = "intrude" ] && [ "$slot" -ge 9 ]; then
      echo "%d foreign"
    fi
    ;;
  *--showsclk*)
    clk=2400
    if [ %q = "clock_drift" ] && [ "$slot" -ge 9 ]; then
      clk=1500
    fi
    echo "GPU[0] : sclk clock level: 1 (${clk}Mhz)"
    ;;
  *)
    echo "device,GPU use (%%)"
    echo "card0,10"
    ;;
esac
`, cntFile, pidFile, pidFile, mode, foreignPID, mode)

	mxScript := fmt.Sprintf(`#!/bin/sh
slot=$(cat %q 2>/dev/null || echo 0)
case "$*" in
  *--show-process*)
    if [ -f %q ]; then
      echo "PID: $(cat %q)"
    else
      echo "No running process"
    fi
    if [ %q = "intrude" ] && [ "$slot" -ge 9 ]; then
      echo "PID: %d"
    fi
    ;;
  *--show-clock*)
    clk=1800
    if [ %q = "clock_drift" ] && [ "$slot" -ge 9 ]; then
      clk=1100
    fi
    echo "Clock: ${clk} MHz"
    ;;
  *)
    echo "GPU Usage: 5%%"
    ;;
esac
`, cntFile, pidFile, pidFile, mode, foreignPID, mode)

	for name, body := range map[string]string{
		"nvidia-smi": nvScript,
		"rocm-smi":   rocmScript,
		"mx-smi":     mxScript,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
}

func TestResidentT2ExcludesOwnPGIDAndMarksJitterNoisyInsteadOfRegression(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	for _, backend := range []string{"nvidia-smi", "rocm-smi", "mx-smi"} {
		t.Run(backend+"/clean_excludes_worker_pgid", func(t *testing.T) {
			dir := t.TempDir()
			installFakeSMIForBackends(t, dir, "clean")
			workerPy := writeResidentWorkerForFunnel(t, dir, 75.0)
			rw := &adapter.ResidentWorker{Cmd: []string{"python3", workerPy}}
			defer rw.Close()

			ctrl, cand := filepath.Join(dir, "control.py"), filepath.Join(dir, "cand.py")
			_ = os.WriteFile(ctrl, []byte("a = 1\n"), 0o644)
			_ = os.WriteFile(cand, []byte("a = 2\n"), 0o644)

			rep, err := RunScreen(ScreenConfig{
				ControlPath: ctrl, CandidatePath: cand, Cases: []int{1, 2},
				Adapter: &adapter.Runner{}, T1Resident: rw, ResidentT2: true,
				Verifier: vc, Monitor: backend, TimingMode: "cold", FlushBytes: 1024,
				PairedProcs: 3, PairedSamples: 2, SkipT0: true,
				CacheFile: filepath.Join(dir, "cache.json"), OutputDir: filepath.Join(dir, "out"),
			})
			if err != nil {
				t.Fatalf("RunScreen failed: %v", err)
			}
			if !rep.Passed || rep.Aggregate == nil || rep.Aggregate.WorstVerdict != "GAIN" {
				t.Fatalf("expected clean resident T2 GAIN under %s, got passed=%v agg=%+v verdicts=%+v",
					backend, rep.Passed, rep.Aggregate, rep.Verdicts)
			}
		})

		for _, jitter := range []string{"clock_drift", "intrude"} {
			t.Run(backend+"/"+jitter+"_becomes_NOISY_not_REGRESSION", func(t *testing.T) {
				dir := t.TempDir()
				installFakeSMIForBackends(t, dir, jitter)
				// Candidate is slower (125us vs 100us control) so without telemetry protection it would be REGRESSION!
				workerPy := writeResidentWorkerForFunnel(t, dir, 125.0)
				rw := &adapter.ResidentWorker{Cmd: []string{"python3", workerPy}}
				defer rw.Close()

				ctrl, cand := filepath.Join(dir, "control.py"), filepath.Join(dir, "cand.py")
				_ = os.WriteFile(ctrl, []byte("a = 1\n"), 0o644)
				_ = os.WriteFile(cand, []byte("a = 2\n"), 0o644)

				rep, err := RunScreen(ScreenConfig{
					ControlPath: ctrl, CandidatePath: cand, Cases: []int{1, 2},
					Adapter: &adapter.Runner{}, T1Resident: rw, ResidentT2: true,
					Verifier: vc, Monitor: backend, TimingMode: "cold", FlushBytes: 1024,
					PairedProcs: 3, PairedSamples: 2, SkipT0: true,
					CacheFile: filepath.Join(dir, "cache.json"), OutputDir: filepath.Join(dir, "out"),
				})
				if err != nil {
					t.Fatalf("RunScreen failed: %v", err)
				}
				if rep.Passed {
					t.Fatalf("noisy resident T2 run must not pass: %+v", rep)
				}
				if rep.StageReached != "T2" {
					t.Fatalf("expected %s/%s to reach T2 (not fail early at %q): %+v", backend, jitter, rep.StageReached, rep)
				}
				if len(rep.Verdicts) != 2 {
					t.Fatalf("expected 2 T2 case verdicts on %s/%s, got %d: %+v", backend, jitter, len(rep.Verdicts), rep.Verdicts)
				}
				if rep.Aggregate == nil || !rep.Aggregate.HasNoisy || rep.Aggregate.WorstVerdict != "NOISY" {
					t.Fatalf("expected aggregate NOISY on %s/%s, got %+v", backend, jitter, rep.Aggregate)
				}
				for _, v := range rep.Verdicts {
					if v.Verdict != "NOISY" {
						t.Fatalf("expected NOISY (not REGRESSION or CHECK_MEASUREMENT) on %s/%s, got %s (%v)",
							backend, jitter, v.Verdict, v.Reasons)
					}
				}
			})
		}
	}
}
