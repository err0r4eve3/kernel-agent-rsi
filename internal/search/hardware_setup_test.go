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
	if err := r.resolveHardwareProfile(context.Background()); err != nil {
		t.Fatal(err)
	}
	if r.cfg.ArchSpec == nil || r.cfg.ArchSpec.NumCUs == nil || *r.cfg.ArchSpec.NumCUs != 96 {
		t.Fatalf("expected hardware profile NumCUs=96 merged into ArchSpec, got %+v", r.cfg.ArchSpec)
	}
	if !strings.Contains(r.hardwareSummary, "960 GB/s") {
		t.Fatalf("expected verified hardware facts in hardwareSummary:\n%s", r.hardwareSummary)
	}
}

func TestDamagedHardwareProfileStopsTheRun(t *testing.T) {
	t.Parallel()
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
	saved, err := mem.SaveHardwareProfile(memory.HardwareProfile{ID: "local-gpu"})
	if err != nil {
		t.Fatal(err)
	}
	found := 0
	if err := filepath.WalkDir(filepath.Dir(mem.Root), func(p string, d os.DirEntry, err error) error {
		if err == nil && d.Name() == saved.ID+".json" {
			found++
			return os.WriteFile(p, []byte("{"), 0o644)
		}
		return err
	}); err != nil || found != 1 {
		t.Fatalf("damage the profile: %d files, %v", found, err)
	}
	connected := OptimizeConfig{MemoryStore: mem}
	opt := OptimizeConfig{HardwareProfileID: saved.ID, Monitor: "noop"}
	if err := resolveCampaignArch(context.Background(), &opt, connected); err == nil || !strings.Contains(err.Error(), "parse hardware profile") {
		t.Errorf("resolveCampaignArch() = %v, want the damaged profile", err)
	}
	r := &optimizeRun{cfg: OptimizeConfig{MemoryStore: mem, HardwareProfileID: saved.ID}}
	if err := r.resolveHardwareProfile(context.Background()); err == nil {
		t.Error("resolveHardwareProfile() passed with a damaged profile")
	}
}
