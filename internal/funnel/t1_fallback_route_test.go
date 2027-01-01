package funnel

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestT1FallbackKeepsTimingRoutesSeparate(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	writeIsolatedBridge := func(t *testing.T, dir string, ctrlUs, candUs float64) string {
		t.Helper()
		p := filepath.Join(dir, "iso_bridge.py")
		body := fmt.Sprintf(`#!/usr/bin/env python3
import json, os, sys

src = ""
case_id = 1
ns = 2
i = 1
while i < len(sys.argv):
    if sys.argv[i] == "--source" and i + 1 < len(sys.argv):
        src = sys.argv[i+1]; i += 2
    elif sys.argv[i] == "--case" and i + 1 < len(sys.argv):
        case_id = int(sys.argv[i+1]); i += 2
    elif sys.argv[i] == "--samples" and i + 1 < len(sys.argv):
        ns = max(2, int(sys.argv[i+1])); i += 2
    else:
        i += 1

is_ctrl = "control" in os.path.basename(src)
us = %f if is_ctrl else %f
samples = [us] * ns
print(json.dumps({
    "source_sha256": "sha-ctrl" if is_ctrl else "sha-cand",
    "native_signature": "sig-ctrl" if is_ctrl else "sig-cand",
    "correct": True,
    "compile_ok": True,
    "samples_us": samples,
    "median_us": us,
    "cold_protocol": {
        "schema": "kernel-agent-rsi-cold/v1",
        "timing_mode": "cold",
        "samples": len(samples),
        "flush_bytes": 1024,
        "pre_call_flushes": len(samples),
        "aggregation": "median"
    },
    "environment_protocol": {
        "schema": "kernel-agent-rsi-env/v1",
        "backend": "noop",
        "before_percent": 0,
        "after_percent": 0
    }
}))
`, ctrlUs, candUs)
		if err := os.WriteFile(p, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	writeCrashingResident := func(t *testing.T, dir string, resCtrlUs float64, crashOn string) string {
		t.Helper()
		p := filepath.Join(dir, "crash_resident.py")
		body := fmt.Sprintf(`#!/usr/bin/env python3
import json, os, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    src = req.get("source_path", "")
    is_ctrl = "control" in os.path.basename(src)
    if (%q == "control" and is_ctrl) or (%q == "candidate" and not is_ctrl):
        sys.stderr.write("simulated resident worker crash\n")
        sys.stderr.flush()
        os._exit(1)
    us = %f
    one = {
        "source_sha256": "sha-ctrl" if is_ctrl else "sha-cand",
        "native_signature": "sig-ctrl" if is_ctrl else "sig-cand",
        "correct": True,
        "compile_ok": True,
        "samples_us": [us, us],
        "median_us": us,
        "cold_protocol": {
            "schema": "kernel-agent-rsi-cold/v1",
            "timing_mode": req.get("timing_mode", "cold"),
            "samples": 2,
            "flush_bytes": int(req.get("flush_bytes") or 1024),
            "pre_call_flushes": 2,
            "aggregation": "median"
        },
        "environment_protocol": {
            "schema": "kernel-agent-rsi-env/v1",
            "backend": "noop",
            "before_percent": 0,
            "after_percent": 0
        }
    }
    if req.get("cases"):
        print(json.dumps({"id": rid, "ok": True, "results": {str(c): dict(one) for c in req["cases"]}}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": one}))
    sys.stdout.flush()
`, crashOn, crashOn, resCtrlUs)
		if err := os.WriteFile(p, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	t.Run("crash_on_candidate_remeasures_control_on_isolated_route", func(t *testing.T) {
		dir := t.TempDir()
		ctrl := filepath.Join(dir, "control.py")
		cand := filepath.Join(dir, "cand.py")
		_ = os.WriteFile(ctrl, []byte("x = 1\n"), 0o644)
		_ = os.WriteFile(cand, []byte("x = 2\n"), 0o644)

		// Resident control is 10us; isolated control is 25us and isolated candidate is 20us (+25% faster).
		// If T1 mixed resident control (10us) with isolated candidate (20us), candidate would look 2x SLOWER (-50%)!
		isoPy := writeIsolatedBridge(t, dir, 25.0, 20.0)
		resPy := writeCrashingResident(t, dir, 10.0, "candidate")
		ar := &adapter.Runner{BridgeCmd: []string{"python3", isoPy}}
		rw := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
		defer rw.Close()

		cachePath := filepath.Join(dir, "t1-cache.json")
		rep, err := RunScreen(ScreenConfig{
			ControlPath:   ctrl,
			CandidatePath: cand,
			Cases:         []int{1},
			Mode:          "screen",
			Seed:          100,
			Adapter:       ar,
			T1Resident:    rw,
			ResidentT2:    false,
			Verifier:      vc,
			Monitor:       "noop",
			TimingMode:    "cold",
			FlushBytes:    1024,
			ScreenSamples: 2,
			PairedProcs:   3,
			PairedSamples: 2,
			SkipT0:        true,
			CacheFile:     cachePath,
			OutputDir:     filepath.Join(dir, "out"),
		})
		if err != nil {
			t.Fatalf("RunScreen failed: %v", err)
		}
		if len(rep.T1Summary) != 1 {
			t.Fatalf("expected 1 T1Summary row, got %+v", rep.T1Summary)
		}
		if !strings.Contains(rep.ResidentDropped, "resident") {
			t.Errorf("the report does not say why the resident worker is gone: %q", rep.ResidentDropped)
		}
		got := rep.T1Summary[0]
		if math.Abs(got.ControlUs-25.0) > 1e-6 || math.Abs(got.CandidateUs-20.0) > 1e-6 {
			t.Fatalf("T1 mixed timing routes! expected isolated pair (25.0, 20.0), got (%v, %v)", got.ControlUs, got.CandidateUs)
		}
		if got.LogSpeedup <= 0 {
			t.Fatalf("expected positive T1 log speedup after route-consistent fallback, got %v", got.LogSpeedup)
		}

		// Verify cache keys stay strictly separated: resident key holds 10.0 (from resident), isolated key holds 25.0.
		bc, err := LoadBaselineCache(cachePath)
		if err != nil {
			t.Fatal(err)
		}
		ctrlSHA, err := proc.SHA256File(ctrl)
		if err != nil {
			t.Fatal(err)
		}
		proto, err := ar.ExecutionFingerprint()
		if err != nil {
			t.Fatal(err)
		}
		isoFP := "noop:0|" + proto
		resFP := isoFP + "|" + strings.Join(rw.Cmd, "\x00")
		isoKey := CacheKey(ctrlSHA, 1, "screen", 101, "cold", 1024, isoFP)
		resKey := CacheKey(ctrlSHA, 1, "screen", 101, "cold", 1024, resFP)

		isoEnt, okIso := bc.Entries[isoKey]
		if !okIso || math.Abs(isoEnt.MedianUs-25.0) > 1e-6 {
			t.Fatalf("expected isolated cache key to store 25.0us, got ok=%v ent=%+v", okIso, isoEnt)
		}
		if resEnt, okRes := bc.Entries[resKey]; okRes && math.Abs(resEnt.MedianUs-10.0) > 1e-6 {
			t.Fatalf("resident cache key contaminated with non-resident value: %+v", resEnt)
		}
	})

	t.Run("crash_on_control_never_writes_resident_cache_key", func(t *testing.T) {
		dir := t.TempDir()
		ctrl := filepath.Join(dir, "control.py")
		cand := filepath.Join(dir, "cand.py")
		_ = os.WriteFile(ctrl, []byte("x = 1\n"), 0o644)
		_ = os.WriteFile(cand, []byte("x = 2\n"), 0o644)

		isoPy := writeIsolatedBridge(t, dir, 25.0, 20.0)
		resPy := writeCrashingResident(t, dir, 10.0, "control")
		ar := &adapter.Runner{BridgeCmd: []string{"python3", isoPy}}
		rw := &adapter.ResidentWorker{Cmd: []string{"python3", resPy}}
		defer rw.Close()

		cachePath := filepath.Join(dir, "t1-cache.json")
		_, err := RunScreen(ScreenConfig{
			ControlPath:   ctrl,
			CandidatePath: cand,
			Cases:         []int{1},
			Mode:          "screen",
			Seed:          100,
			Adapter:       ar,
			T1Resident:    rw,
			Verifier:      vc,
			Monitor:       "noop",
			TimingMode:    "cold",
			FlushBytes:    1024,
			ScreenSamples: 2,
			PairedProcs:   3,
			PairedSamples: 2,
			SkipT0:        true,
			CacheFile:     cachePath,
			OutputDir:     filepath.Join(dir, "out"),
		})
		if err != nil {
			t.Fatalf("RunScreen failed: %v", err)
		}
		bc, err := LoadBaselineCache(cachePath)
		if err != nil {
			t.Fatal(err)
		}
		ctrlSHA, _ := proc.SHA256File(ctrl)
		proto, _ := ar.ExecutionFingerprint()
		isoFP := "noop:0|" + proto
		resFP := isoFP + "|" + strings.Join(rw.Cmd, "\x00")
		isoKey := CacheKey(ctrlSHA, 1, "screen", 101, "cold", 1024, isoFP)
		resKey := CacheKey(ctrlSHA, 1, "screen", 101, "cold", 1024, resFP)

		if _, okRes := bc.Entries[resKey]; okRes {
			t.Fatalf("resident cache key must not be written when resident crashed on control: %+v", bc.Entries[resKey])
		}
		if isoEnt, okIso := bc.Entries[isoKey]; !okIso || math.Abs(isoEnt.MedianUs-25.0) > 1e-6 {
			t.Fatalf("expected isolated cache key to store 25.0us, got ok=%v ent=%+v", okIso, isoEnt)
		}
	})
}
