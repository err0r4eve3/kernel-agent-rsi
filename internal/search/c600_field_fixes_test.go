package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func writeColdBimodalBridge(t *testing.T, dir string, stateFile string, flushLog string, sleepMs int) string {
	t.Helper()
	bridgePy := filepath.Join(dir, "bimodal_bridge.py")
	body := `#!/usr/bin/env python3
import hashlib, json, os, sys, time

args = sys.argv[1:]
action = args[0]
src_path = ""
cases = [1]
samples = 2
flush = 0
i = 1
while i < len(args):
    if args[i] == "--source": src_path = args[i+1]; i += 2
    elif args[i] == "--case": cases = [int(args[i+1])]; i += 2
    elif args[i] == "--cases": cases = [int(x) for x in args[i+1].split(",") if x]; i += 2
    elif args[i] == "--samples": samples = max(2, int(args[i+1])); i += 2
    elif args[i] == "--flush-bytes": flush = int(args[i+1]); i += 2
    else: i += 1

if action == "case-info":
    print(json.dumps({"cases": [{"id": c, "flops": 1000, "bytes": 1000} for c in cases]}))
    sys.exit(0)

if ` + "`" + `` + "`" + ` != "":
    pass
`
	body = `#!/usr/bin/env python3
import hashlib, json, os, sys, time

STATE_FILE = ` + strconvQuote(stateFile) + `
FLUSH_LOG = ` + strconvQuote(flushLog) + `
SLEEP_SEC = ` + jsonNumber(float64(sleepMs)/1000.0) + `

args = sys.argv[1:]
action = args[0]
src_path = ""
cases = [1]
samples = 2
flush = 0
i = 1
while i < len(args):
    if args[i] == "--source": src_path = args[i+1]; i += 2
    elif args[i] == "--case": cases = [int(args[i+1])]; i += 2
    elif args[i] == "--cases": cases = [int(x) for x in args[i+1].split(",") if x]; i += 2
    elif args[i] == "--samples": samples = max(2, int(args[i+1])); i += 2
    elif args[i] == "--flush-bytes": flush = int(args[i+1]); i += 2
    else: i += 1

if action == "case-info":
    print(json.dumps({"cases": [{"id": c, "flops": 1000, "bytes": 1000} for c in cases]}))
    sys.exit(0)

if SLEEP_SEC > 0:
    time.sleep(SLEEP_SEC)

if FLUSH_LOG:
    with open(FLUSH_LOG, "a") as fp:
        fp.write(f"{flush}\n")

mode = "fast"
if STATE_FILE and os.path.exists(STATE_FILE):
    mode = open(STATE_FILE).read().strip()

src = open(src_path).read()
sha = hashlib.sha256(src.encode()).hexdigest()

def latency_us(code: str) -> float:
    base = 200.0 if mode == "slow" else 100.0
    if "BLOCK = 256" in code:
        return base * 0.65
    if "BLOCK = 512" in code:
        return base * 0.55
    return base

def mk(c):
    us = latency_us(src)
    return {
        "source_sha256": sha,
        "native_signature": "sig-" + sha[:12],
        "correct": True,
        "compile_ok": True,
        "corner_checks_passed": True,
        "samples_us": [us] * samples,
        "median_us": us,
        "gpu_event_us": us,
        "cache_dir": "/tmp/" + sha[:8],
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
    }

if action.endswith("-multi"):
    print(json.dumps({"results": {str(c): mk(c) for c in cases}}))
else:
    print(json.dumps(mk(cases[0])))
`
	if err := os.WriteFile(bridgePy, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return bridgePy
}

func strconvQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

func jsonNumber(v float64) string {
	b, _ := json.Marshal(v)
	return string(b)
}

func TestColdQuickPairedControlRecheckAndAdaptiveFlushBytes(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	stateFile := filepath.Join(dir, "clock_mode.txt")
	flushLog := filepath.Join(dir, "flushes.txt")
	if err := os.WriteFile(stateFile, []byte("slow"), 0o644); err != nil {
		t.Fatal(err)
	}
	bridgePy := writeColdBimodalBridge(t, dir, stateFile, flushLog, 0)

	ctrlPath := filepath.Join(dir, "control.py")
	ctrlSrc := "def kernel():\n    BLOCK = 128\n    return BLOCK\n"
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	l2 := uint64(2 * 1024 * 1024) // 2 MiB L2 -> expect 8 MiB (8388608) adaptive flush
	cfg := OptimizeConfig{
		ControlPath:   ctrlPath,
		OutputDir:     filepath.Join(dir, "out"),
		Cases:         []int{1},
		DeviceIndices: []int{1000 + int(lifecycleDevice.Add(1))},
		TimingMode:    "cold",
		SkipT0:        true,
		Monitor:       "noop",
		ArchSpec:      &verify.ArchSpec{Name: "maca-c600", L2CacheBytes: &l2},
		Adapter: &adapter.Runner{
			BridgeCmd:         []string{"python3", bridgePy},
			SupportsMultiCase: true,
		},
	}
	r, err := newRunState(context.Background(), cfg)
	if err != nil {
		t.Fatalf("newRunState: %v", err)
	}
	if r.cfg.FlushBytes != 8*1024*1024 {
		t.Fatalf("expected 8 MiB adaptive FlushBytes for 2 MiB L2, got %d", r.cfg.FlushBytes)
	}

	// Step 1: First quick eval runs while GPU is in "slow" clock state (200 us), caching 200 us root baseline.
	noopDraft1 := "def kernel():\n    # draft 1\n    BLOCK = 128\n    return BLOCK\n"
	raw1, err := r.toolQuickEval(context.Background(), noopDraft1, nil)
	if err != nil {
		t.Fatalf("toolQuickEval 1: %v", err)
	}
	rep1 := raw1.(map[string]any)
	if rep1["verdict"] != "PASS_SLOWER" {
		t.Fatalf("expected PASS_SLOWER in steady slow mode, got %+v", rep1)
	}

	// Step 2: GPU drifts to "fast" state (100 us). Without paired control recheck, a no-op draft (100 us)
	// compared against cached slow baseline (200 us) would falsely claim 2.0x PASS_FASTER!
	if err := os.WriteFile(stateFile, []byte("fast"), 0o644); err != nil {
		t.Fatal(err)
	}
	noopDraft2 := "def kernel():\n    # draft 2 same speed as control\n    BLOCK = 128\n    return BLOCK\n"
	raw2, err := r.toolQuickEval(context.Background(), noopDraft2, nil)
	if err != nil {
		t.Fatalf("toolQuickEval 2: %v", err)
	}
	rep2 := raw2.(map[string]any)
	if rep2["paired_control_rechecked"] != true {
		t.Fatalf("expected paired_control_rechecked=true on cold cached baseline hit, got %+v", rep2)
	}
	if rep2["verdict"] != "PASS_SLOWER" {
		t.Fatalf("expected false PASS_FASTER to be eliminated after paired control recheck, got %+v", rep2)
	}
	if sp, _ := rep2["geomean_speedup"].(float64); sp > 1.01 {
		t.Fatalf("expected ~1.0x geomean_speedup after paired control recheck, got %.3f", sp)
	}

	flushesRaw, err := os.ReadFile(flushLog)
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(strings.TrimSpace(string(flushesRaw)), "\n") {
		if strings.TrimSpace(line) != "8388608" {
			t.Fatalf("expected adapter --flush-bytes=8388608, got %q", line)
		}
	}
}

func TestCampaignSweepRespectsWaitSecondsAndReturnsPartialWinner(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// Each cold adapter call sleeps 220 ms; with wait_seconds=1, Sweep evaluates seed + ~1-2 knob trials
	// and must stop early with TimedOutPartial=true instead of running all 8 trials (~2.5s+).
	bridgePy := writeColdBimodalBridge(t, dir, "", "", 260)
	specPath := filepath.Join(dir, "adapter_spec.json")
	specBody := map[string]any{
		"case_info_cmd": []string{bridgePy, "case-info", "--cases", "{cases}"},
		"bench_cmd":     []string{bridgePy, "measure", "--source", "{source}", "--case", "{case}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}"},
		"check_cmd":     []string{bridgePy, "measure", "--source", "{source}", "--case", "{case}", "--samples", "2"},
		"reference_cmd": []string{bridgePy, "measure", "--source", "{source}", "--case", "{case}", "--samples", "2"},
	}
	sb, _ := json.Marshal(specBody)
	if err := os.WriteFile(specPath, sb, 0o644); err != nil {
		t.Fatal(err)
	}

	ctrlPath := filepath.Join(dir, "control.py")
	ctrlSrc := `import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 128

@triton.jit
def _k(x_ptr, out_ptr, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs))

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _k[(1,)](x, out, BLOCK_N=BLOCK)
        return out
`
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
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
					DeviceIndices: []int{1000 + int(lifecycleDevice.Add(1))},
					TimingMode:    "cold",
					Monitor:       "noop",
					ArchSpec:      &verify.ArchSpec{Name: "maca-c600"},
				},
			}, []string{bridgePy}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Verifier = vc
			cfg.Adapter = &adapter.Runner{
				BridgeCmd:         []string{"python3", bridgePy},
				SupportsMultiCase: true,
			}
			return cfg, func() {}, nil
		},
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "camp-sweep-budget"}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	waitSec := 2
	maxTrials := 8
	t0 := time.Now()
	raw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:    "camp-sweep-budget",
		Mode:        "knobs",
		WaitSeconds: &waitSec,
		MaxTrials:   &maxTrials,
		Params: map[string][]string{
			"BLOCK": {"256", "512", "64", "32", "1024", "2048", "4096"},
		},
	})
	elapsed := time.Since(t0)
	if err != nil {
		t.Fatalf("Sweep: %v", err)
	}
	rep := raw.(CampaignSweepReply)
	if !rep.TimedOutPartial {
		t.Fatalf("expected TimedOutPartial=true when wait_seconds=1 expired, got %+v", rep)
	}
	if rep.TrialsEvaluated >= 7 {
		t.Fatalf("expected Sweep to stop early before evaluating all knob trials, evaluated=%d", rep.TrialsEvaluated)
	}
	if rep.BestID == "" || rep.GeomeanSpeedup < 1.4 {
		t.Fatalf("expected verified partial winner (BLOCK=256 or 512) to be returned, got BestID=%q speedup=%.3f", rep.BestID, rep.GeomeanSpeedup)
	}
	if !strings.Contains(rep.NextStep, "wait_seconds budget") {
		t.Fatalf("expected NextStep to mention wait_seconds budget partial return, got %q", rep.NextStep)
	}
	if elapsed > 6*time.Second {
		t.Fatalf("expected Sweep to return promptly near 2s budget, took %s", elapsed)
	}

	// Also verify Finish respects explicit WaitSeconds when a queued submission is still pending.
	candPath := filepath.Join(dir, "pending_cand.py")
	if err := os.WriteFile(candPath, []byte(strings.Replace(ctrlSrc, "BLOCK = 128", "BLOCK = 256", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	svc.WorkerCmd = []string{"/bin/sh", "-c", "sleep 5"}
	zeroWait := 0
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "camp-sweep-budget",
		Path:        candPath,
		Parent:      "root",
		Purpose:     "score",
		WaitSeconds: &zeroWait,
	}); err != nil {
		t.Fatalf("Submit pending: %v", err)
	}
	finStart := time.Now()
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{
		Campaign:    "camp-sweep-budget",
		WaitSeconds: &waitSec,
	})
	finElapsed := time.Since(finStart)
	if err != nil {
		t.Fatalf("Finish with WaitSeconds: %v", err)
	}
	finRep := finRaw.(CampaignReport)
	if len(finRep.Pending) == 0 || finElapsed > 3*time.Second {
		t.Fatalf("expected Finish(wait_seconds=1) to return pending within ~1s, got pending=%v elapsed=%s", finRep.Pending, finElapsed)
	}
}
