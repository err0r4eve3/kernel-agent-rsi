package search

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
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

func TestCompiledAdapterWithoutProfileCmdRunsVendorProfilerAfterPrecompile(t *testing.T) {
	tmp := t.TempDir()
	srcPath := filepath.Join(tmp, "baseline.cu")
	if err := os.WriteFile(srcPath, []byte("int main() { return 0; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	compileScript := filepath.Join(tmp, "compile.sh")
	compileBody := "#!/bin/sh\nset -e\nout=\"$2\"\ncat > \"$out\" <<'EOF'\n#!/bin/sh\nprintf '{\"samples_us\":[10.0,10.2]}\\n'\nEOF\nchmod +x \"$out\"\n"
	if err := os.WriteFile(compileScript, []byte(compileBody), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(tmp, "adapter-spec.json")
	specJSON := `{
  "compile_cmd": ["` + compileScript + `", "{source}", "{artifact}"],
  "bench_cmd": ["{artifact}", "--mode", "bench", "--case", "{case}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}", "--timing-mode", "{timing_mode}"],
  "isolate_env": ["KARSI_CUSTOM_ISO_ENV=active_123"]
}`
	if err := os.WriteFile(specPath, []byte(specJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	kitDir := filepath.Join(tmp, "perf-kit", "mcProfiler-ubuntu18")
	if err := os.MkdirAll(filepath.Join(kitDir, "config"), 0o755); err != nil {
		t.Fatal(err)
	}
	fakeMcProf := filepath.Join(kitDir, "mcProfiler")
	mcBody := `#!/bin/sh
set -e
if [ "$KARSI_CUSTOM_ISO_ENV" != "active_123" ]; then
  echo "missing isolate_env KARSI_CUSTOM_ISO_ENV" >&2
  exit 3
fi
out=""
cmdline=""
casename=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output) out="$2"; shift 2 ;;
    --cmdline) cmdline="$2"; shift 2 ;;
    --casename) casename="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ -z "$casename" ]; then
  echo "ERROR: --casename is empty" >&2
  exit 255
fi
sh -c "$cmdline" >/dev/null
cat > "$out/report_dumped_result.json" <<'EOF'
{
  "Summary": [
    {"name": "Compute Instructions busy Duty", "data": 91.5, "isError": false},
    {"name": "RoofLine", "processed_data": {"all_ops": 1000000000.0, "all_memacs": 4096000.0}, "isError": false}
  ],
  "Memory Statistics": [
    {"name": "L2C Hit Rate", "data": 94.2, "isError": false}
  ],
  "ISU Statistics": [
    {"name": "ISU stall cycles layout", "data": {"vls_wdata_stall": 800.0, "wsm_stall": 200.0}, "isError": false}
  ]
}
EOF
`
	if err := os.WriteFile(fakeMcProf, []byte(mcBody), 0o755); err != nil {
		t.Fatal(err)
	}
	linkDir := filepath.Join(tmp, "linked-bin")
	if err := os.MkdirAll(linkDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(fakeMcProf, filepath.Join(linkDir, "mcProfiler")); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", linkDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer vc.Close()

	cliBin := buildCLIForSearch(t)
	r := &optimizeRun{
		cfg: OptimizeConfig{
			ControlPath: srcPath,
			Cases:       []int{1},
			Monitor:     "noop",
			ArchSpec:    &verify.ArchSpec{Name: "xcore1020"},
			Verifier:    vc,
			Adapter:     &adapter.Runner{BridgeCmd: []string{cliBin, "adapter-cmd", "--spec", specPath}},
		},
		sharedCache: filepath.Join(tmp, "shared-cache"),
		defaultDev:  3901,
	}
	r.initProbes()

	usedBackend, text, reason := r.runProfile(context.Background(), srcPath, []int{1}, "auto")
	if usedBackend != "mcprofiler" || strings.TrimSpace(text) == "" {
		t.Fatalf("expected mcprofiler backend with non-empty summary, got backend=%q reason=%q text=%q", usedBackend, reason, text)
	}
	if !strings.Contains(text, "compute=91.5%") || !strings.Contains(text, "l2_hit=94.2%") || !strings.Contains(text, "vls_wdata") {
		t.Fatalf("expected parsed official report_dumped_result metrics in summary, got: %s", text)
	}
}

func TestProfileSaysWhyTheSchedulerRefusedIt(t *testing.T) {
	t.Parallel()
	const dev = 3977
	_, release, err := proc.LockSlot(context.Background(), fmt.Sprintf("slot-%d", dev))
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	r := &optimizeRun{sched: scheduler.New(nil, nil), ext: ".py", defaultDev: dev}
	backend, text, reason := r.runProfile(ctx, "cand.py", []int{1}, "auto")
	if backend != "none" || text != "" || !strings.Contains(reason, "did not run") {
		t.Fatalf("runProfile() = %q, %q, %q; want the reason of the refusal", backend, text, reason)
	}
}
