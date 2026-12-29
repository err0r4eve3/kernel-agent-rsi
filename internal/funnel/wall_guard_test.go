package funnel

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestHostOverheadGamingGuardBlocksFakeDeviceSpeedup(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	dir := t.TempDir()
	write := func(name, body string, mode os.FileMode) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), mode); err != nil {
			t.Fatal(err)
		}
		return p
	}
	ctrl := write("ctrl.py", "def run(x):\n    return x * 2\n", 0o644)
	gamed := write("gamed.py", "def run(x):\n    # host_gamed\n    return x + x\n", 0o644)
	clean := write("clean.py", "def run(x):\n    # clean_fast\n    return x + x\n", 0o644)

	bridge := write("bridge.py", `#!/usr/bin/env python3
import hashlib, json, sys

action = sys.argv[1]
args = sys.argv[2:]
kv = {}
i = 0
while i < len(args):
    if args[i].startswith("--") and i + 1 < len(args):
        kv[args[i][2:]] = args[i + 1]
        i += 2
    else:
        i += 1

src = open(kv["source"], "rb").read()
sha = hashlib.sha256(src).hexdigest()
text = src.decode()
samples = int(kv.get("samples", "4"))
flush = int(kv.get("flush-bytes", "1024"))

if "host_gamed" in text:
    gpu_us, wall_us, sig = 75.0, 210.0, "sig-gamed"
elif "clean_fast" in text:
    gpu_us, wall_us, sig = 75.0, 86.0, "sig-clean"
else:
    gpu_us, wall_us, sig = 100.0, 112.0, "sig-ctrl"

print(json.dumps({
    "source_sha256": sha,
    "native_signature": sig,
    "correct": True,
    "compile_ok": True,
    "samples_us": [gpu_us] * samples,
    "median_us": gpu_us,
    "gpu_event_us": gpu_us,
    "wall_us": wall_us,
    "cache_dir": "/tmp/" + sig,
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
`, 0o755)

	runner := &adapter.Runner{BridgeCmd: []string{"python3", bridge}}

	// 1. Candidate hides +123us host overhead behind batched L2 flushes (wall_us 112 -> 210us): MUST NOT pass as GAIN.
	repGamed, err := RunScreen(ScreenConfig{
		Verifier:      vc,
		Adapter:       runner,
		ControlPath:   ctrl,
		CandidatePath: gamed,
		Cases:         []int{1},
		Mode:          "quick",
		TimingMode:    "cold",
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024,
		SkipT0:        true,
		OutputDir:     filepath.Join(dir, "out-gamed"),
	})
	if err != nil {
		t.Fatalf("RunScreen gamed: %v", err)
	}
	if repGamed.Passed {
		t.Fatalf("expected host-overhead gamed candidate to be blocked, got Passed=true (%+v)", repGamed)
	}
	joinedReasons := fmt.Sprintf("%+v", repGamed.Verdicts)
	if !strings.Contains(joinedReasons, "host_overhead_gaming") {
		t.Fatalf("expected host_overhead_gaming reason in verdict, got %s", joinedReasons)
	}

	// 2. Genuine speedup on both gpu_event_us (100 -> 75us) and wall_us (112 -> 86us): MUST pass as GAIN.
	repClean, err := RunScreen(ScreenConfig{
		Verifier:      vc,
		Adapter:       runner,
		ControlPath:   ctrl,
		CandidatePath: clean,
		Cases:         []int{1},
		Mode:          "quick",
		TimingMode:    "cold",
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024,
		SkipT0:        true,
		OutputDir:     filepath.Join(dir, "out-clean"),
	})
	if err != nil {
		t.Fatalf("RunScreen clean: %v", err)
	}
	if !repClean.Passed {
		t.Fatalf("expected clean end-to-end speedup to pass, got Passed=false (%s / %+v)", repClean.Reason, repClean.Verdicts)
	}
}

func TestExtractELFTextHashIncludesBothHostTextAndFatbin(t *testing.T) {
	dir := t.TempDir()
	buildELF := func(name string, textBytes, fatbinBytes []byte) string {
		buf := buildTestELF64(2, true, textBytes, ".mc_fatbin", 2, fatbinBytes)
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, buf, 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	base := buildELF("base.bin", []byte{0x90, 0x90, 0xc3}, []byte("FATBIN_KERNEL_V1"))
	hostChanged := buildELF("host_changed.bin", []byte{0x48, 0x31, 0xc0, 0xc3}, []byte("FATBIN_KERNEL_V1"))
	devChanged := buildELF("dev_changed.bin", []byte{0x90, 0x90, 0xc3}, []byte("FATBIN_KERNEL_V2"))

	hBase, ok := extractELFTextHash(base)
	if !ok || hBase == "" {
		t.Fatalf("extractELFTextHash(base) failed")
	}
	hHost, ok := extractELFTextHash(hostChanged)
	if !ok || hHost == hBase {
		t.Fatalf("host .text change must alter ELF hash even when .mc_fatbin is identical (base=%s host=%s)", hBase, hHost)
	}
	hDev, ok := extractELFTextHash(devChanged)
	if !ok || hDev == hBase {
		t.Fatalf("device .mc_fatbin change must alter ELF hash even when host .text is identical (base=%s dev=%s)", hBase, hDev)
	}
}
