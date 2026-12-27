package profiler

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestParseMcTracerJSON_MultiKernelCorrelationGlueAndCommOverlap(t *testing.T) {
	raw := []byte(`{
		"traceEvents": [
			{"name":"aten::contiguous","cat":"cpu_op","ph":"X","pid":1,"tid":1,"ts":10,"dur":20},
			{"name":"cudaMemcpyAsync","cat":"cuda_runtime","ph":"X","pid":1,"tid":1,"ts":12,"dur":4,"args":{"correlation":101}},
			{"name":"cudaLaunchKernel","cat":"cuda_runtime","ph":"X","pid":1,"tid":1,"ts":35,"dur":3,"args":{"correlation":102}},
			{"name":"Memcpy DtoD","cat":"gpu_memcpy","ph":"X","pid":2,"tid":7,"ts":20,"dur":20,"args":{"correlation":101}},
			{"name":"void ns::attn_fwd<16>(float*)","cat":"kernel","ph":"X","pid":2,"tid":7,"ts":46,"dur":80,"args":{"correlation":102}},
			{"name":"ncclAllReduce","cat":"kernel","ph":"X","pid":2,"tid":8,"ts":56,"dur":40,"args":{"correlation":103}}
		]
	}`)
	prof, err := ParseMcTracerJSON(raw)
	if err != nil {
		t.Fatalf("ParseMcTracerJSON: %v", err)
	}
	if len(prof.Kernels) != 3 {
		t.Fatalf("expected 3 aggregated kernels, got %d", len(prof.Kernels))
	}
	top := prof.Kernels[0]
	if !strings.Contains(top.Name, "attn_fwd") {
		t.Fatalf("expected attn_fwd sorted first, got %q", top.Name)
	}
	if top.RawMetrics["host_launch_gap_us"] < 5.9 {
		t.Fatalf("expected correlation launch gap >= 6us (median of 4us and 8us), got %v", top.RawMetrics["host_launch_gap_us"])
	}
	if top.RawMetrics["implicit_glue_pct"] < 10.0 {
		t.Fatalf("expected implicit_glue_pct > 10%%, got %v", top.RawMetrics["implicit_glue_pct"])
	}
	if top.RawMetrics["comm_overlap_ratio"] < 0.35 {
		t.Fatalf("expected comm_overlap_ratio > 0.35, got %v", top.RawMetrics["comm_overlap_ratio"])
	}
	joinedWarn := strings.Join(prof.Warnings, "\n")
	if !strings.Contains(joinedWarn, "implicit_glue_detected") || !strings.Contains(joinedWarn, "comm_stream_overlap") {
		t.Fatalf("expected glue & comm warnings, got:\n%s", joinedWarn)
	}
}

func TestParseMcTracerJSON_CommOverlapUsesIntervalUnion(t *testing.T) {
	// Two concurrent comm streams both overlap [0, 20] inside a 100us compute span.
	// Union coverage is 20% (0.20), not pairwise sum 40% (0.40), so it must not trigger the 25% warning.
	raw := []byte(`{
		"traceEvents": [
			{"name":"compute_k","cat":"kernel","ph":"X","pid":1,"tid":1,"ts":0,"dur":100},
			{"name":"ncclAllReduce_a","cat":"kernel","ph":"X","pid":1,"tid":2,"ts":0,"dur":20},
			{"name":"ncclAllReduce_b","cat":"kernel","ph":"X","pid":1,"tid":3,"ts":0,"dur":20},
			{"name":"ncclAllReduce_nested","cat":"kernel","ph":"X","pid":1,"tid":4,"ts":5,"dur":10}
		]
	}`)
	prof, err := ParseMcTracerJSON(raw)
	if err != nil {
		t.Fatalf("ParseMcTracerJSON: %v", err)
	}
	var got float64
	for _, k := range prof.Kernels {
		if k.Name == "compute_k" {
			got = k.RawMetrics["comm_overlap_ratio"]
		}
	}
	if got < 0.199 || got > 0.201 {
		t.Fatalf("expected union comm_overlap_ratio=0.20, got %.4f", got)
	}
	for _, w := range prof.Warnings {
		if strings.Contains(w, "comm_stream_overlap") {
			t.Fatalf("unexpected comm_stream_overlap warning for 20%% union coverage: %s", w)
		}
	}
}

func TestRunCascadeTopDownZoomInTargetsTopKernelAndReusesScout(t *testing.T) {
	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	cacheDir := filepath.Join(tmp, "cache")
	_ = os.MkdirAll(binDir, 0o755)
	_ = os.MkdirAll(cacheDir, 0o755)

	nsysRunsLog := filepath.Join(tmp, "nsys_runs.log")
	ncuArgsLog := filepath.Join(tmp, "ncu_args.log")

	fx := fixturesDir(t)
	nsysCSV, err := os.ReadFile(filepath.Join(fx, "nsys_kern_sum.csv"))
	if err != nil {
		t.Fatal(err)
	}
	fakeNSys := filepath.Join(binDir, "nsys")
	nsysScript := "#!/bin/sh\nif [ \"$1\" = \"profile\" ]; then\n  echo run >> " + nsysRunsLog + "\n  out=\"\"\n  while [ \"$#\" -gt 0 ]; do\n    if [ \"$1\" = \"-o\" ]; then out=\"$2\"; shift 2; continue; fi\n    shift\n  done\n  touch \"${out}.nsys-rep\"\n  exit 0\nfi\ncat << 'EOF'\n" + string(nsysCSV) + "\nEOF\n"
	if err := os.WriteFile(fakeNSys, []byte(nsysScript), 0o755); err != nil {
		t.Fatal(err)
	}

	fakeNCU := filepath.Join(binDir, "ncu")
	ncuScript := "#!/bin/sh\necho \"$@\" > " + ncuArgsLog + "\ncat << 'EOF'\n\"Kernel Name\",\"gpu__time_duration.sum\",\"launch__registers_per_thread\",\"launch__shared_mem_per_block_static\",\"launch__grid_size\",\"launch__block_size\"\n\"\",\"usecond\",\"register/thread\",\"byte\",\"block\",\"thread\"\n\"attn_fwd_kernel\",\"24.8\",\"64\",\"8192\",\"256\",\"128\"\nEOF\n"
	if err := os.WriteFile(fakeNCU, []byte(ncuScript), 0o755); err != nil {
		t.Fatal(err)
	}

	readiness := probe.DetectProfilerReadiness("", []string{binDir})
	res := RunCascade(CascadeConfig{
		Base: RunConfig{
			Command:  []string{"/bin/true"},
			Verifier: client,
			ArchSpec: &verify.ArchSpec{
				Name:                   "test-sm80",
				NumCUs:                 uintPtr(108),
				WarpSize:               uintPtr(32),
				MaxThreadsPerCU:        uintPtr(2048),
				MaxRegsPerCU:           uintPtr(65536),
				MaxSharedMemPerCUBytes: uintPtr(163840),
				MaxBlocksPerCU:         uintPtr(32),
			},
		},
		PlatformHint: "sm_80",
		CacheDir:     cacheDir,
		Readiness:    &readiness,
	})
	if res.TierUsed != "hardware_pmu" || !strings.Contains(res.BackendUsed, "ncu+nsys") {
		t.Fatalf("expected zoom-in ncu+nsys hardware_pmu, got tier=%q backend=%q sum=%q", res.TierUsed, res.BackendUsed, res.Summary)
	}
	ncuArgs, _ := os.ReadFile(ncuArgsLog)
	if !strings.Contains(string(ncuArgs), "--kernel-name attn_fwd_kernel") {
		t.Fatalf("expected ncu targeted at Top-1 kernel attn_fwd_kernel, got args: %s", ncuArgs)
	}
	runs, _ := os.ReadFile(nsysRunsLog)
	if got := len(strings.Split(strings.TrimSpace(string(runs)), "\n")); got != 1 {
		t.Fatalf("expected exactly 1 nsys scout run, got %d", got)
	}
}

func TestRunCascadeFusesCycleTraceAndPhaseCyclesFromCacheDir(t *testing.T) {
	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	cacheDir := t.TempDir()
	stageJSON := `{
		"origin_globaltimer_ns": 1000000,
		"time_unit": "cycles",
		"software_span_ns": 200000,
		"hw_start_ns": 1000000,
		"hw_end_ns": 1100000,
		"replay_passes": 1,
		"dropped_samples": 0,
		"events": [
			{"task_id": 1, "worker_id": 0, "opcode": 3, "controller_dispatch_ns": 40000, "signal_publish_ns": 120000},
			{"task_id": 2, "worker_id": 1, "opcode": 4, "dep_wait_begin_ns": 50000, "dep_ready_ns": 124000, "controller_dispatch_ns": 48000, "signal_publish_ns": 190000, "parents": [1]}
		]
	}`
	phaseJSON := `{"total_cycles": 10000, "gvm_wait_pct": 48.5, "bsm_wait_pct": 29.0, "compute_issue_pct": 18.0, "epilogue_pct": 4.5}`
	if err := os.WriteFile(filepath.Join(cacheDir, "stage_trace.json"), []byte(stageJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cacheDir, "phase_cycles.json"), []byte(phaseJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	empty := probe.ProfilerReadiness{Tier: "none"}
	res := RunCascade(CascadeConfig{
		Base:      RunConfig{Verifier: client},
		CacheDir:  cacheDir,
		Readiness: &empty,
	})
	if !strings.Contains(res.Summary, "cycle_trace[stage_trace.json]:") || !strings.Contains(res.Summary, "eff_clock=2000.0MHz") {
		t.Fatalf("expected stage_trace cycle rescaling in summary, got:\n%s", res.Summary)
	}
	if !strings.Contains(res.Summary, "cycle_trace[phase_cycles.json]:") || !strings.Contains(res.Summary, "global-memory wait") {
		t.Fatalf("expected phase_cycles levers in summary, got:\n%s", res.Summary)
	}
}

func TestRunCascadeLaunchBoundEarlyExitSkipsPMU(t *testing.T) {
	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	_ = os.MkdirAll(binDir, 0o755)
	pmuMarker := filepath.Join(tmp, "mcprof_ran")

	// mcTracer emits 2 short kernels (4us) with 12us host launch gap -> launch_bound early exit.
	traceJSON := `{"traceEvents":[
		{"name":"tiny_k","cat":"kernel","ph":"X","pid":1,"tid":1,"ts":0,"dur":4},
		{"name":"tiny_k","cat":"kernel","ph":"X","pid":1,"tid":1,"ts":16,"dur":4}
	]}`
	mcTracer := filepath.Join(binDir, "mcTracer")
	tracerScript := "#!/bin/sh\nout=\"\"\nwhile [ \"$#\" -gt 0 ]; do\n  if [ \"$1\" = \"--odname\" ]; then out=\"$2\"; shift 2; continue; fi\n  shift\ndone\nmkdir -p \"$out\"\ncat << 'EOF' > \"$out/trace.json\"\n" + traceJSON + "\nEOF\n"
	if err := os.WriteFile(mcTracer, []byte(tracerScript), 0o755); err != nil {
		t.Fatal(err)
	}

	mcProf := filepath.Join(binDir, "mcProfiler")
	profScript := "#!/bin/sh\ntouch " + pmuMarker + "\nexit 1\n"
	if err := os.WriteFile(mcProf, []byte(profScript), 0o755); err != nil {
		t.Fatal(err)
	}

	readiness := probe.DetectProfilerReadiness("", []string{binDir})
	res := RunCascade(CascadeConfig{
		Base:         RunConfig{Command: []string{"/bin/true"}, Verifier: client},
		PlatformHint: "xcore1500",
		Readiness:    &readiness,
	})
	if res.TierUsed != "timeline_tracer" || !strings.Contains(res.Summary, "launch_bound early exit") {
		t.Fatalf("expected launch_bound early exit, got tier=%q summary=%q", res.TierUsed, res.Summary)
	}
	if _, err := os.Stat(pmuMarker); err == nil {
		t.Fatalf("mcProfiler must not run when mcTracer detects launch_bound early exit")
	}
}
