package funnel

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

var (
	cliBinOnce sync.Once
	cliBinPath string
	cliBinErr  string
)

func buildCLIBin(t *testing.T, root string) string {
	t.Helper()
	cliBinOnce.Do(func() {
		if envBin := os.Getenv("KARSI_TEST_CLI_BIN"); envBin != "" {
			if info, err := os.Stat(envBin); err == nil && !info.IsDir() {
				cliBinPath = envBin
				return
			}
		}
		dir := funnelTestDir
		if dir == "" {
			dir = t.TempDir()
		}
		bin := filepath.Join(dir, "kernel-agent-rsi")
		cmd := exec.Command("go", "build", "-o", bin, "./cmd/kernel-agent-rsi")
		cmd.Dir = root
		cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
		if out, err := cmd.CombinedOutput(); err != nil {
			cliBinErr = err.Error() + "\n" + string(out)
			return
		}
		cliBinPath = bin
	})
	if cliBinErr != "" {
		t.Fatalf("build CLI failed: %s", cliBinErr)
	}
	return cliBinPath
}

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("could not find repo root")
		}
		dir = parent
	}
}

func TestTieredFunnelT0T1CacheEarlyStopAndT2(t *testing.T) {
	t.Parallel()
	dev := nextFunnelDevice()
	root := repoRoot(t)
	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	cliBin := buildCLIBin(t, root)
	ar := &adapter.Runner{
		BridgeCmd: []string{cliBin, "adapter-synthetic"},
	}

	tmp := t.TempDir()
	cacheFile := filepath.Join(tmp, "baseline_cache.json")
	ctrl := filepath.Join(tmp, "control.json")
	fast := filepath.Join(tmp, "fast.json")
	slow := filepath.Join(tmp, "slow.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 50.0, "jitter_pct": 0.3, "correct": true}`), 0o644)
	_ = os.WriteFile(fast, []byte(`{"latency_us": 45.0, "jitter_pct": 0.3, "correct": true}`), 0o644)
	_ = os.WriteFile(slow, []byte(`{"latency_us": 80.0, "jitter_pct": 0.3, "correct": true}`), 0o644)

	// 1. T0 preflight rejection (0 adapter calls).
	badSrc := filepath.Join(tmp, "bad.py")
	_ = os.WriteFile(badSrc, []byte("import subprocess\n"), 0o644)
	r0, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: badSrc,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		DeviceIndex:   dev,
		OutputDir:     filepath.Join(tmp, "out0"),
	})
	if err != nil || r0.StageReached != "T0" || r0.AdapterCalls != 0 || r0.PromotionStats.T0Rejected != 1 {
		t.Fatalf("expected T0 reject with 0 adapter calls, got %+v err=%v", r0, err)
	}

	// 2. First screen with fast candidate: T1 cache miss -> T2 fresh isolated ABBA/BAAB GAIN.
	lam := 0.5
	r1, err := RunScreen(ScreenConfig{
		ControlPath:     ctrl,
		CandidatePath:   fast,
		Cases:           []int{1, 2, 3},
		Adapter:         ar,
		Verifier:        client,
		DeviceIndex:     dev,
		CacheFile:       cacheFile,
		OutputDir:       filepath.Join(tmp, "out1"),
		ScreenSamples:   4,
		PairedProcs:     4,
		PairedSamples:   6,
		EarlyStopLambda: &lam,
		EarlyStopKMin:   3,
		FlushBytes:      1024 * 1024,
		SkipT0:          true,
	})
	if err != nil || r1.StageReached != "T2" || !r1.Passed {
		t.Fatalf("expected T2 GAIN, got %+v err=%v", r1, err)
	}
	if r1.PromotionStats.CacheMisses != 3 || r1.PromotionStats.CacheHits != 0 || r1.PromotionStats.T2Promoted != 1 {
		t.Fatalf("unexpected promotion stats on run 1: %+v", r1.PromotionStats)
	}

	// 3. Second screen with slow candidate: T1 MUST hit cached baseline (0 misses) and early-stop before T2.
	r2, err := RunScreen(ScreenConfig{
		ControlPath:     ctrl,
		CandidatePath:   slow,
		Cases:           []int{1, 2, 3, 4},
		Adapter:         ar,
		Verifier:        client,
		DeviceIndex:     dev,
		CacheFile:       cacheFile,
		OutputDir:       filepath.Join(tmp, "out2"),
		ScreenSamples:   4,
		PairedProcs:     4,
		PairedSamples:   6,
		EarlyStopLambda: &lam,
		EarlyStopKMin:   3,
		FlushBytes:      1024 * 1024,
		SkipT0:          true,
	})
	if err != nil || r2.StageReached != "T1" || r2.PromotionStats.T1EarlyStopped != 1 {
		t.Fatalf("expected T1 early stop, got %+v err=%v", r2, err)
	}
	if r2.PromotionStats.CacheHits != 3 || r2.PromotionStats.CacheMisses != 0 {
		t.Fatalf("expected 3 baseline cache hits and 0 misses, got %+v", r2.PromotionStats)
	}

	verdictMD := filepath.Join(tmp, "out1", "VERDICT.md")
	if b, err := os.ReadFile(verdictMD); err != nil || len(b) == 0 {
		t.Fatalf("expected non-empty VERDICT.md at %s, err=%v", verdictMD, err)
	}

	// 4. Cheap compile-only impact-radius screen (zero timing calls).
	co, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: fast,
		Cases:         []int{1, 2},
		Adapter:       ar,
		Verifier:      client,
		OutputDir:     filepath.Join(tmp, "out_compile"),
		DeviceIndex:   dev,
		SkipT0:        true,
		CompileOnly:   true,
	})
	if err != nil || co.StageReached != "COMPILE_ONLY" || !co.Passed || len(co.CompileImpact) != 2 {
		t.Fatalf("unexpected compile-only report: %+v err=%v", co, err)
	}
	if co.AdapterCalls != 4 {
		t.Fatalf("expected exactly 4 preflight calls (2 cases * 2 sides), got %d", co.AdapterCalls)
	}
	if co.CompileImpact[0].Status != "CHANGED" {
		t.Fatalf("expected CHANGED status, got %+v", co.CompileImpact[0])
	}

	// 5. Same-source allow-identical-cases passthrough produces CONTROL_ONLY (not CHECK_MEASUREMENT).
	ai, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: fast,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		OutputDir:     filepath.Join(tmp, "out_allow_ident"),
		DeviceIndex:   dev,
		SkipT0:        true,
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024 * 1024,
		VerdictOpts:   verify.VerdictOptions{AllowIdenticalCases: []any{1}},
	})
	if err != nil || ai.StageReached != "T2" || len(ai.Verdicts) != 1 || ai.Verdicts[0].Verdict != "CONTROL_ONLY" {
		t.Fatalf("expected CONTROL_ONLY with AllowIdenticalCases=[1], got %+v err=%v", ai, err)
	}

	// 6. CaseSpecs Roofline + ByteFloor automatic cross-check flags impossibly fast runs.
	tiny := filepath.Join(tmp, "tiny.json")
	_ = os.WriteFile(tiny, []byte(`{"latency_us": 0.5, "jitter_pct": 0.1, "correct": true}`), 0o644)
	bf, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: tiny,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		OutputDir:     filepath.Join(tmp, "out_bf"),
		DeviceIndex:   dev,
		SkipT0:        true,
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024 * 1024,
		CaseSpecs: map[int]CasePhysicsSpec{
			1: {Flops: 1e9, Bytes: 4e6, PeakGflops: 1000, BandwidthGbps: 1000, LaunchUs: 2.0},
		},
	})
	if err != nil || bf.Passed || len(bf.ByteFloorReports) != 1 || !bf.ByteFloorReports[1].Suspicious || len(bf.RooflineReports) != 1 {
		t.Fatalf("expected byte_floor SUSPICIOUS_TOO_FAST to fail pass gate, got %+v err=%v", bf, err)
	}

	// 6b. Compute-bound Roofline check flags impossibly fast runs even when byte_floor passes.
	rf, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: tiny,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		OutputDir:     filepath.Join(tmp, "out_rf"),
		DeviceIndex:   dev,
		SkipT0:        true,
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024 * 1024,
		CaseSpecs: map[int]CasePhysicsSpec{
			1: {Flops: 1e9, Bytes: 1e2, PeakGflops: 1000, BandwidthGbps: 1000, LaunchUs: 0.1},
		},
	})
	if err != nil || rf.Passed || rf.ByteFloorReports[1].Suspicious || !rf.RooflineReports[1].Suspicious || !strings.Contains(rf.Reason, "roofline") {
		t.Fatalf("expected roofline SUSPICIOUS_TOO_FAST to fail pass gate, got %+v err=%v", rf, err)
	}

	// 7. UQStateFile persists audit losses and triggers drift reset.
	uqFile := filepath.Join(tmp, "uq_state.json")
	dr, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: fast,
		Cases:         []int{1},
		Adapter:       ar,
		Verifier:      client,
		OutputDir:     filepath.Join(tmp, "out_uq"),
		DeviceIndex:   dev,
		UQStateFile:   uqFile,
		AuditLosses:   []float64{0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9},
		SkipT0:        true,
		PairedProcs:   4,
		PairedSamples: 4,
		FlushBytes:    1024 * 1024,
	})
	if err != nil || !dr.DriftAlarmed || !dr.UQResetTriggered {
		t.Fatalf("expected drift alarm and UQ reset, got %+v err=%v", dr, err)
	}
}

func TestT1PreservesGraphCaptureErrorStage(t *testing.T) {
	t.Parallel()
	client := newVerifier(t)
	defer client.Close()
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.py")
	cand := filepath.Join(tmp, "cand.py")
	if err := os.WriteFile(ctrl, []byte("def run(x): return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cand, []byte("def run(x): return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	fakeBridge := filepath.Join(tmp, "fake_gc_bridge.sh")
	script := `#!/bin/sh
src=""
for a in "$@"; do
  if [ "$prev" = "--source" ]; then src="$a"; fi
  prev="$a"
done
if [ "$src" = "` + cand + `" ]; then
  echo '{"source_sha256":"cand","correct":false,"compile_ok":true,"error_stage":"graph_capture","check_stderr":"graph_capture: capture failed (.item() sync)","cold_protocol":{"schema":"kernel-agent-rsi-cold/v1"},"environment_protocol":{"schema":"kernel-agent-rsi-env/v1"}}'
else
  echo '{"source_sha256":"ctrl","correct":true,"compile_ok":true,"samples_us":[10.0,10.0],"median_us":10.0,"cold_protocol":{"schema":"kernel-agent-rsi-cold/v1"},"environment_protocol":{"schema":"kernel-agent-rsi-env/v1"}}'
fi
`
	if err := os.WriteFile(fakeBridge, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	rep, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand,
		Cases:         []int{1},
		Adapter:       &adapter.Runner{BridgeCmd: []string{fakeBridge}},
		Verifier:      client,
		DeviceIndex:   nextFunnelDevice(),
		OutputDir:     filepath.Join(tmp, "out_gc"),
		SkipT0:        true,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if rep.Passed || rep.StageReached != "T1" || rep.ErrorStage != "graph_capture" {
		t.Fatalf("expected T1 rejection preserving error_stage=graph_capture, got passed=%v stage=%q err_stage=%q reason=%q",
			rep.Passed, rep.StageReached, rep.ErrorStage, rep.Reason)
	}
	if !strings.Contains(rep.DiagnosticTrace, "graph_capture:") {
		t.Fatalf("expected graph_capture diagnostic trace, got %q", rep.DiagnosticTrace)
	}
}
