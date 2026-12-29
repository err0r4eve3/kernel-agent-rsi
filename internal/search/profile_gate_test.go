package search

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestGateAutoProfilerBackend(t *testing.T) {
	// Explicit non-auto override passes through untouched.
	eff, note := gateAutoProfilerBackend("ncu", "sm_89", store.Submission{ResultJSON: `{"weighted_sol_pct":96.0}`}, 5, false)
	if eff != "ncu" || note != "" {
		t.Fatalf("expected explicit ncu passthrough, got %q %q", eff, note)
	}

	// High SOL (>=85%) downgrades auto -> resident.
	eff, note = gateAutoProfilerBackend("auto", "sm_89", store.Submission{ResultJSON: `{"verdict":"GAIN","weighted_sol_pct":95.5}`}, 0, false)
	if eff != "resident" || !strings.Contains(note, "85%") {
		t.Fatalf("expected high SOL gate, got %q %q", eff, note)
	}

	// Static spill already diagnosed downgrades auto -> resident.
	eff, note = gateAutoProfilerBackend("auto", "sm_89", store.Submission{ResultJSON: `{"verdict":"GAIN","n_spills":36}`}, 0, false)
	if eff != "resident" || !strings.Contains(note, "n_spills=36") {
		t.Fatalf("expected spill gate, got %q %q", eff, note)
	}

	// C600 skips external mcProfiler on non-gain non-pivot turns.
	eff, note = gateAutoProfilerBackend("auto", "xcore1500 mx-smi", store.Submission{ResultJSON: `{"verdict":"REGRESSION_VS_PARENT","weighted_sol_pct":50.0}`}, 0, false)
	if eff != "resident" || !strings.Contains(note, "C600") {
		t.Fatalf("expected C600 non-gain guard, got %q %q", eff, note)
	}

	// C600 allows 1 external vendor profile on GAIN, blocks 2nd when not stagnation pivot.
	eff, _ = gateAutoProfilerBackend("auto", "xcore1500 mx-smi", store.Submission{ResultJSON: `{"verdict":"GAIN","weighted_sol_pct":50.0}`}, 0, false)
	if eff != "auto" {
		t.Fatalf("expected first C600 GAIN profile allowed, got %q", eff)
	}
	eff, note = gateAutoProfilerBackend("auto", "xcore1500 mx-smi", store.Submission{ResultJSON: `{"verdict":"GAIN","weighted_sol_pct":50.0}`}, 1, false)
	if eff != "resident" || !strings.Contains(note, "1/1") {
		t.Fatalf("expected C600 1/1 budget gate, got %q %q", eff, note)
	}

	// CUDA allows 2 external vendor profiles before gating on non-pivot turns.
	eff, _ = gateAutoProfilerBackend("auto", "sm_89 nvidia-smi", store.Submission{ResultJSON: `{"verdict":"GAIN","weighted_sol_pct":60.0}`}, 1, false)
	if eff != "auto" {
		t.Fatalf("expected second CUDA profile allowed, got %q", eff)
	}
	eff, note = gateAutoProfilerBackend("auto", "sm_89 nvidia-smi", store.Submission{ResultJSON: `{"verdict":"GAIN","weighted_sol_pct":60.0}`}, 2, false)
	if eff != "resident" || !strings.Contains(note, "2/2") {
		t.Fatalf("expected CUDA 2/2 budget gate, got %q %q", eff, note)
	}

	// Stagnation pivot overrides budget cap.
	eff, _ = gateAutoProfilerBackend("auto", "xcore1500 mx-smi", store.Submission{ResultJSON: `{"verdict":"NO_GAIN","weighted_sol_pct":50.0}`}, 1, true)
	if eff != "auto" {
		t.Fatalf("expected stagnation pivot to allow auto, got %q", eff)
	}
}

func TestCountPriorVendorProfiles(t *testing.T) {
	dir := t.TempDir()
	pdir := filepath.Join(dir, "profiles")
	if err := os.MkdirAll(pdir, 0o755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(filepath.Join(pdir, "a.txt"), []byte("[ncu+nsys+ir] summary"), 0o644)
	_ = os.WriteFile(filepath.Join(pdir, "b.txt"), []byte("[mcprofiler] summary"), 0o644)
	_ = os.WriteFile(filepath.Join(pdir, "c.txt"), []byte("[resident+ir] summary"), 0o644)
	_ = os.WriteFile(filepath.Join(pdir, "pending-s0001.txt"), []byte("[ncu] pending"), 0o644)
	if got := countPriorVendorProfiles(dir); got != 2 {
		t.Fatalf("expected 2 prior vendor profiles, got %d", got)
	}
}

func TestProfileGateUsesPhysicalRooflineOverRelativeWeightedSOL(t *testing.T) {
	// Relative weighted_sol_pct is high because the baseline is slow, but physical roofline is low:
	// external vendor profiling MUST remain enabled.
	eff, note := gateAutoProfilerBackend("auto", "sm_89 nvidia-smi", store.Submission{
		ResultJSON: `{"verdict":"GAIN","weighted_sol_pct":94.2,"physical_roofline_pct":18.5}`,
	}, 0, false)
	if eff != "auto" || note != "" {
		t.Fatalf("expected auto passthrough for low physical roofline, got %q %q", eff, note)
	}

	// True physical saturation (>=85%) downgrades auto -> resident and cites physical_roofline.
	eff, note = gateAutoProfilerBackend("auto", "sm_89 nvidia-smi", store.Submission{
		ResultJSON: `{"verdict":"GAIN","weighted_sol_pct":96.0,"physical_roofline_pct":88.4}`,
	}, 0, false)
	if eff != "resident" || !strings.Contains(note, "physical_roofline=88.4%") {
		t.Fatalf("expected physical_roofline=88.4%% gate, got %q %q", eff, note)
	}

	// Bucket-only physical roofline fallback also overrides relative weighted_sol_pct.
	eff, note = gateAutoProfilerBackend("auto", "sm_89 nvidia-smi", store.Submission{
		ResultJSON: `{"verdict":"GAIN","weighted_sol_pct":92.0,"buckets":[{"physical_roofline_pct":22.0,"cases":[1,2]}]}`,
	}, 0, false)
	if eff != "auto" || note != "" {
		t.Fatalf("expected auto passthrough from bucket physical roofline fallback, got %q %q", eff, note)
	}
}

func TestResidentWorkerPGIDWiredIntoGPUProbe(t *testing.T) {
	rw := &adapter.ResidentWorker{Cmd: []string{"/bin/sh", "-c", "sleep 20"}}
	defer rw.Close()
	if got := rw.PGID(); got != 0 {
		t.Fatalf("expected idle ResidentWorker.PGID()=0, got %d", got)
	}
	// Verify real optimizeRun.initProbes() wires T1Resident.PGID into the registered GPUProbe.
	r := &optimizeRun{
		cfg: OptimizeConfig{
			Monitor:    "nvidia-smi",
			T1Resident: rw,
		},
		defaultDev: 0,
	}
	r.initProbes()
	p, ok := r.probeReg.Get("gpu-0")
	if !ok {
		t.Fatalf("expected initProbes() to register gpu-0 probe, got %v", r.probeReg.List())
	}
	gp, ok := p.(*probe.GPUProbe)
	if !ok {
		t.Fatalf("expected *probe.GPUProbe, got %T", p)
	}
	if gp.Config.ExcludePGIDFn == nil {
		t.Fatal("expected initProbes() to wire ExcludePGIDFn from T1Resident.PGID, got nil")
	}
	if got := gp.Config.ExcludePGIDFn(); got != 0 {
		t.Fatalf("expected wired ExcludePGIDFn()=0 before worker start, got %d", got)
	}
}
