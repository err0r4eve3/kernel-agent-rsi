package search

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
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

// Damaged verifier rules read as no rules, so the campaign judged its candidates without them.
func TestStartFailsOnDamagedVerifierRules(t *testing.T) {
	t.Parallel()
	svc, base := newLongEffTestService(t, t.TempDir(), `
def eval_latency_for_case(src, c):
    return 100.0
`)
	path := store.VerifierRulesPathInDir(store.RSIDir(svc.Root))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`[{"id":`), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Start(t.Context(), tools.CampaignStartArgs{Campaign: "camp", Baseline: base}); err == nil || !strings.Contains(err.Error(), store.VerifierRulesFile) {
		t.Fatalf("Start() = %v, want the damaged rules file", err)
	}
}

// A damaged contract read as a missing one, and the next step could write a new contract over it.
func TestDamagedOperatorContractIsKeptAndReported(t *testing.T) {
	t.Parallel()
	svc, base := newLongEffTestService(t, t.TempDir(), `
def eval_latency_for_case(src, c):
    return 100.0
`)
	if _, err := svc.Start(t.Context(), tools.CampaignStartArgs{Campaign: "camp", Baseline: base}); err != nil {
		t.Fatal(err)
	}
	path := store.ContractPath(svc.Root, memory.CanonicalTaskName(base))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := svc.EnsureCampaignContract(t.Context(), "camp", "", ""); err == nil {
		t.Error("the damaged contract reads as a missing one")
	}
	if b, err := os.ReadFile(path); err != nil || string(b) != "{" {
		t.Errorf("the damaged contract is gone: %q %v", b, err)
	}
}
