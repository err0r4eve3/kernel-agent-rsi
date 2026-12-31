package profiler

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// rocprofv3 always writes agent_info.csv and writes kernel_stats.csv only after a dispatch.
func TestRocprofWithoutDispatchReportsNoKernels(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "fake-rocprof")
	script := `#!/bin/sh
while [ $# -gt 0 ]; do [ "$1" = "-d" ] && out=$2; shift; done
printf '"Node_Id","Agent_Type","Name"\n0,"CPU","AMD Ryzen 9"\n1,"GPU","gfx1100"\n' > "$out/karsi_agent_info.csv"
`
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	prof, err := captureLive(RunConfig{Backend: BackendRocprofV3, ProfilerBin: bin, Command: []string{"true"}, TimeoutSec: 30})
	if err == nil {
		t.Fatalf("host agents were reported as kernels: %+v", prof.Kernels)
	}
	if !strings.Contains(err.Error(), "no kernel dispatch") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestProfileArchiveFailureIsReported(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	st, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	cfg := RunConfig{
		Backend:     BackendNCU,
		ParseFile:   filepath.Join("..", "..", "testdata", "profilers", "ncu_raw.csv"),
		MemoryStore: st,
		EpisodeID:   "same-id",
		Verifier:    vc,
	}
	first, err := Run(cfg)
	if err != nil || first.EpisodeID != "same-id" {
		t.Fatalf("first run: episode=%q err=%v", first.EpisodeID, err)
	}
	second, err := Run(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if second.EpisodeID != "" || !strings.Contains(strings.Join(second.Warnings, "\n"), "was not archived") {
		t.Fatalf("lost archive is silent: episode=%q warnings=%q", second.EpisodeID, second.Warnings)
	}
}
