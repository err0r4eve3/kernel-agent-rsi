package funnel

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func buildCLIBin(t *testing.T, root string) string {
	t.Helper()
	bin := filepath.Join(t.TempDir(), "kernel-agent-rsi")
	cmd := exec.Command("go", "build", "-o", bin, "./cmd/kernel-agent-rsi")
	cmd.Dir = root
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("build CLI failed: %v\n%s", err, string(out))
	}
	return bin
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
}
