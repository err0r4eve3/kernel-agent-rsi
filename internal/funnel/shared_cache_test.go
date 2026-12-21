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
		CacheFile:       filepath.Join(tmp, "confirm-t1-cache.json"),
		OutputDir:       filepath.Join(tmp, "confirm"),
		SharedCacheRoot: shared,
		SkipT0:          true,
		TimingMode:      "warm",
		PairedProcs:     2,
		PairedSamples:   4,
		Seed:            20260101 + 7919,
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
