package search

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRunStateAutoMergesHardwareProfile(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(filepath.Join(t.TempDir(), "memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()

	ctrl := filepath.Join(t.TempDir(), "k.cu")
	if err := os.WriteFile(ctrl, []byte("__global__ void k(float* x) { x[0] = 1.0f; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	r, err := newRunState(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1},
		MemoryStore:       mem,
		Verifier:          vc,
		HardwareProfileID: "rx7900xtx-gfx1100",
		HardwareDir:       filepath.Join("..", "..", "hardware", "profiles"),
		OutputDir:         t.TempDir(),
	})
	if err != nil {
		t.Fatal(err)
	}
	r.resolveHardwareProfile(context.Background())
	if r.cfg.ArchSpec == nil || r.cfg.ArchSpec.NumCUs == nil || *r.cfg.ArchSpec.NumCUs != 96 {
		t.Fatalf("expected hardware profile NumCUs=96 merged into ArchSpec, got %+v", r.cfg.ArchSpec)
	}
	if !strings.Contains(r.hardwareSummary, "960 GB/s") {
		t.Fatalf("expected verified hardware facts in hardwareSummary:\n%s", r.hardwareSummary)
	}
}
