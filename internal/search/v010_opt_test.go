package search

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestAutotuneForwardsLintPolicyAndSharedCache(t *testing.T) {
	t.Parallel()
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()

	// Python Triton-like kernel passes only when language=python policy is forwarded.
	ctrl := filepath.Join(tmp, "ctrl.py")
	_ = os.WriteFile(ctrl, []byte("import torch\ndef run():\n    BLOCK_TOK = 32\n    return BLOCK_TOK\n"), 0o644)
	sharedCache := filepath.Join(tmp, "shared")
	cacheLog := filepath.Join(tmp, "cache_dirs.log")
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "echo \"$3\" >> \"$4\"; cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}", "{cache_dir}", cacheLog},
		BenchCmd:   []string{"/bin/sh", "-c", "if grep -q 'BLOCK_TOK = 16' \"$1\"; then v=50; else v=100; fi; printf '{\"samples_us\":[%s.0,%s.1,%s.2,%s.0],\"pre_call_flushes\":4}\\n' $v $v $v $v", "sh", "{source}"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}

	tr, err := RunAutotune(TuneConfig{
		TemplatePath:    ctrl,
		ControlPath:     ctrl,
		Cases:           []int{1},
		Space:           TuneSpace{Params: map[string][]string{"BLOCK_TOK": {"16", "32"}}, Strategy: "grid", MaxTrials: 2},
		Adapter:         ar,
		Verifier:        c,
		Policy:          &verify.PreflightPolicy{Language: "python"},
		SharedCacheRoot: sharedCache,
		OutputDir:       filepath.Join(tmp, "tune"),
		MultiFidelity:   true,
		PromoteTopK:     1,
		TimingMode:      "warm",
		PairedProcs:     4,
		PairedSample:    4,
	})
	if err != nil {
		t.Fatalf("RunAutotune: %v", err)
	}
	if tr.T1Screened < 1 || tr.BestGain < 40 {
		t.Fatalf("expected Python autotune trial to pass T0 and gain ~50%%, got %+v", tr)
	}
	for _, trial := range tr.Trials {
		if strings.Contains(trial.Verdict, "REJECTED_T0") {
			t.Fatalf("trial unexpectedly rejected at T0: %+v", trial)
		}
	}
	// Verify SharedCacheRoot was actually forwarded to compile invocations and populated on disk.
	logBytes, lerr := os.ReadFile(cacheLog)
	if lerr != nil || strings.TrimSpace(string(logBytes)) == "" {
		t.Fatalf("expected compile invocations logged to %s, err=%v", cacheLog, lerr)
	}
	loggedDirs := strings.Split(strings.TrimSpace(string(logBytes)), "\n")
	for _, cd := range loggedDirs {
		if !strings.HasPrefix(cd, sharedCache) {
			t.Fatalf("expected compile cache_dir %q to be rooted under SharedCacheRoot %q", cd, sharedCache)
		}
	}
	if ents, serr := os.ReadDir(sharedCache); serr != nil || len(ents) == 0 {
		t.Fatalf("expected SharedCacheRoot %q to be created and non-empty, ents=%v err=%v", sharedCache, ents, serr)
	}
}
