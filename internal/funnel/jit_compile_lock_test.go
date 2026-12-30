package funnel

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

func TestJITCompileDoesNotRunWhileGPULockIsHeld(t *testing.T) {
	dir := t.TempDir()
	bin := buildCLIBin(t, repoRoot(t))
	jitLog := filepath.Join(dir, "jit_compile.log")
	jitScript := filepath.Join(dir, "jit_harness.sh")
	body := "#!/usr/bin/env bash\nset -euo pipefail\nif [ \"$1\" = \"compile\" ]; then\n  echo compiled >> \"" + jitLog + "\"\n  echo '{}' > \"$3\"\n  exit 0\nfi\nexit 0\n"
	if err := os.WriteFile(jitScript, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "jit-spec.json")
	spec := map[string]any{
		"compile_cmd":       []string{jitScript, "compile", "{source}", "{artifact}"},
		"check_cmd":         []string{jitScript, "check", "{source}", "{case}"},
		"bench_cmd":         []string{jitScript, "bench", "{source}", "{case}"},
		"structured_errors": true,
		"timeout_sec":       10,
	}
	raw, _ := json.Marshal(spec)
	if err := os.WriteFile(specPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	ctrl := filepath.Join(dir, "ctrl.py")
	cand := filepath.Join(dir, "cand.py")
	_ = os.WriteFile(ctrl, []byte("def k():\n    return 1\n"), 0o644)
	_ = os.WriteFile(cand, []byte("def k():\n    return 2\n"), 0o644)
	runner := &adapter.Runner{BridgeCmd: []string{bin, "adapter-cmd", "--spec", specPath}}

	const heldDevice = 82
	_, unlockGPU, err := adapter.LockDevice(context.Background(), heldDevice)
	if err != nil {
		t.Fatal(err)
	}
	defer unlockGPU()

	ctx, cancel := context.WithTimeout(context.Background(), 1500*time.Millisecond)
	defer cancel()
	cfg := NewScreenConfig(ctx, ctrl, cand, []int{1})
	cfg.Adapter = runner
	cfg.DeviceIndex = heldDevice
	cfg.T1Only = true
	cfg.SkipT0 = true
	cfg.OutputDir = filepath.Join(dir, "out")
	cfg.SharedCacheRoot = filepath.Join(dir, "shared")
	cfg.CacheFile = filepath.Join(dir, "baseline-cache.json")

	_, _ = RunScreen(cfg)
	if b, rerr := os.ReadFile(jitLog); rerr == nil && len(b) > 0 {
		t.Fatalf("GPU-executing JIT compile_cmd ran outside the held GPU lock: %s", string(b))
	}
}
