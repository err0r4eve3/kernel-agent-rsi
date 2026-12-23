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

func TestOptimizeRunAutoMergesHardwareProfileAndInjectsPrefix(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(filepath.Join(t.TempDir(), ".karsi-memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()

	ctrl := filepath.Join(t.TempDir(), "k.cu")
	if err := os.WriteFile(ctrl, []byte("__global__ void k(float* x) { x[0] = 1.0f; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	r, err := newOptimizeRun(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1},
		MemoryStore:       mem,
		Verifier:          vc,
		Proposer:          &failingProposer{},
		HardwareProfileID: "rx7900xtx-gfx1100",
		HardwareDir:       filepath.Join("..", "..", "hardware", "profiles"),
		OutputDir:         t.TempDir(),
	})
	if err != nil {
		t.Fatal(err)
	}
	if r.cfg.ArchSpec == nil || r.cfg.ArchSpec.NumCUs == nil || *r.cfg.ArchSpec.NumCUs != 96 {
		t.Fatalf("expected hardware profile NumCUs=96 merged into ArchSpec, got %+v", r.cfg.ArchSpec)
	}
	if !strings.Contains(r.staticPrefix, "## Hardware Knowledge Base (Verified)") || !strings.Contains(r.staticPrefix, "960 GB/s") {
		t.Fatalf("expected verified hardware facts in staticPrefix:\n%s", r.staticPrefix)
	}
}
