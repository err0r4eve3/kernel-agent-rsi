package funnel

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestSharedCacheReusesControlAcrossScreens(t *testing.T) {
	t.Parallel()
	dev := nextFunnelDevice()
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIBin(t, repoRoot(t))
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.c")
	cand1 := filepath.Join(tmp, "cand1.c")
	cand2 := filepath.Join(tmp, "cand2.c")
	_ = os.WriteFile(ctrl, []byte("int k(){return 1;}\n"), 0o644)
	_ = os.WriteFile(cand1, []byte("int k(){return 2;}\n"), 0o644)
	_ = os.WriteFile(cand2, []byte("int k(){return 3;}\n"), 0o644)
	ctrlCompileCnt := filepath.Join(tmp, "ctrl_compile.cnt")
	ctrlCheckCnt := filepath.Join(tmp, "ctrl_check.cnt")

	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "if grep -q 'return 1' \"$1\"; then echo x >> \"$3\"; fi; cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}", ctrlCompileCnt},
		CheckCmd:   []string{"/bin/sh", "-c", "if grep -q 'return 1' \"$1\"; then echo x >> \"$2\"; fi", "sh", "{source}", ctrlCheckCnt},
		BenchCmd:   []string{"/bin/sh", "-c", "printf '{\"samples_us\":[100.0,100.1,100.2,100.0],\"pre_call_flushes\":4}\\n'"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}
	shared := filepath.Join(tmp, "shared-caches")
	cacheFile := filepath.Join(tmp, "t1-cache.json")

	count := func(p string) int {
		b, err := os.ReadFile(p)
		if err != nil {
			return 0
		}
		s := strings.TrimSpace(string(b))
		if s == "" {
			return 0
		}
		return len(strings.Split(s, "\n"))
	}

	// Screen 1 and 2 share seed & SharedCacheRoot: control compile and check must run ONCE.
	for i, cand := range []string{cand1, cand2} {
		if _, err := RunScreen(ScreenConfig{
			ControlPath:     ctrl,
			CandidatePath:   cand,
			Cases:           []int{1},
			Adapter:         ar,
			Verifier:        c,
			DeviceIndex:     dev,
			CacheFile:       cacheFile,
			OutputDir:       filepath.Join(tmp, "s"+string(rune('1'+i))),
			SharedCacheRoot: shared,
			SkipT0:          true,
			TimingMode:      "warm",
			PairedProcs:     2,
			PairedSamples:   4,
			Seed:            20260101,
		}); err != nil {
			t.Fatalf("screen %d: %v", i, err)
		}
	}
	if n := count(ctrlCompileCnt); n != 1 {
		t.Fatalf("control compiled %d times across shared screens, want 1", n)
	}
	if n := count(ctrlCheckCnt); n != 1 {
		t.Fatalf("control checked %d times across shared screens, want 1", n)
	}

	// A fresh seed (confirmation run) reuses control compile but re-runs control check.
	if _, err := RunScreen(ScreenConfig{
		ControlPath:     ctrl,
		CandidatePath:   cand1,
		Cases:           []int{1},
		Adapter:         ar,
		Verifier:        c,
		DeviceIndex:     dev,
		CacheFile:       filepath.Join(tmp, "confirm-t1-cache.json"),
		OutputDir:       filepath.Join(tmp, "confirm"),
		SharedCacheRoot: shared,
		SkipT0:          true,
		TimingMode:      "warm",
		PairedProcs:     2,
		PairedSamples:   4,
		Seed:            20260101 + adapter.ConfirmSeedOffset,
	}); err != nil {
		t.Fatalf("confirm screen: %v", err)
	}
	if n := count(ctrlCompileCnt); n != 1 {
		t.Fatalf("control recompiled on confirm seed: got %d, want 1", n)
	}
	if n := count(ctrlCheckCnt); n != 2 {
		t.Fatalf("confirm seed must re-run control check: got %d, want 2", n)
	}
}

func TestMultiCaseIsolatedT2Parity(t *testing.T) {
	t.Parallel()
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIBin(t, repoRoot(t))
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.c")
	cand := filepath.Join(tmp, "cand.c")
	_ = os.WriteFile(ctrl, []byte("int k(){return 1;}\n"), 0o644)
	_ = os.WriteFile(cand, []byte("int k(){return 2;}\n"), 0o644)
	benchCnt := filepath.Join(tmp, "bench_multi.cnt")

	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", "if grep -q 'return 2' \"$1\"; then v=50; else v=100; fi; printf '{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4}\\n' $v $v $v $v", "sh", "{source}"},
		BenchMultiCmd: []string{
			"/bin/sh", "-c",
			"echo x >> \"$2\"; if grep -q 'return 2' \"$1\"; then v=50; else v=100; fi; printf '{\"cases\":{\"1\":{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4},\"2\":{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4}}}\\n' $v $v $v $v $v $v $v $v",
			"sh", "{source}", benchCnt,
		},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{
		BridgeCmd:         []string{cli, "adapter-cmd", "--spec", specPath},
		SupportsMultiCase: true,
	}

	rep, err := RunScreen(ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand,
		Cases:         []int{1, 2},
		Adapter:       ar,
		Verifier:      c,
		DeviceIndex:   nextFunnelDevice(),
		OutputDir:     filepath.Join(tmp, "out"),
		SkipT0:        true,
		TimingMode:    "warm",
		PairedProcs:   4,
		PairedSamples: 4,
	})
	if err != nil {
		t.Fatalf("RunScreen multi-case failed: %v", err)
	}
	if !rep.Passed || rep.StageReached != "T2" || len(rep.Verdicts) != 2 {
		t.Fatalf("unexpected multi-case screen report: passed=%t stage=%s verdicts=%d reason=%s", rep.Passed, rep.StageReached, len(rep.Verdicts), rep.Reason)
	}
	// T2 must launch exactly 2*PairedProcs = 8 isolated bench-multi calls; v4 also batches T1 (1 ctrl + 1 cand = 2 calls).
	if rep.PromotionStats.T2ProcsExecuted != 8 {
		t.Fatalf("expected T2ProcsExecuted=8, got %+v", rep.PromotionStats)
	}
	b, _ := os.ReadFile(benchCnt)
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 10 {
		t.Fatalf("expected 10 bench-multi calls (2 T1 batched + 8 T2 isolated), got %d", len(lines))
	}
}
