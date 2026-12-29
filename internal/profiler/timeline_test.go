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

	readiness := probe.ProfilerReadiness{
		Tier:            "hardware_pmu",
		HardwarePMU:     []string{fakeNCU},
		TimelineTracers: []string{fakeNSys},
	}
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
	runs, err := os.ReadFile(nsysRunsLog)
	if err != nil {
		t.Fatalf("read nsys_runs.log: %v", err)
	}
	if got := len(strings.Fields(string(runs))); got != 1 {
		t.Fatalf("expected exactly 1 nsys scout run, got %d (raw=%q)", got, string(runs))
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

	readiness := probe.ProfilerReadiness{
		Tier:            "hardware_pmu",
		HardwarePMU:     []string{mcProf},
		TimelineTracers: []string{mcTracer},
	}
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

func TestProfileRunEnrichesOpNameAndSourceLocation(t *testing.T) {
	dir := t.TempDir()
	hipPath := filepath.Join(dir, "fused_rmsnorm.cu")
	if err := os.WriteFile(hipPath, []byte("namespace maca_flash {\n__global__ void fused_rmsnorm(float* x) {}\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	trace := `{
  "traceEvents": [
    {"name": "aten::miopen_convolution", "cat": "cpu_op", "ph": "X", "ts": 0, "dur": 50, "pid": 1, "tid": 1},
    {"name": "hipLaunchKernel", "cat": "cuda_runtime", "ph": "X", "ts": 10, "dur": 10, "pid": 1, "tid": 1, "args": {"correlation": 101}},
    {"name": "opaque_conv_v3", "cat": "kernel", "ph": "X", "ts": 25, "dur": 200, "pid": 0, "tid": 7, "args": {"correlation": 101}},
    {"name": "_ZN10maca_flash13fused_rmsnormEPf.kd", "cat": "kernel", "ph": "X", "ts": 230, "dur": 80, "pid": 0, "tid": 7}
  ]
}`
	tracePath := filepath.Join(dir, "trace.json")
	if err := os.WriteFile(tracePath, []byte(trace), 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	rep, err := Run(RunConfig{
		Backend:   BackendMcTracer,
		ParseFile: tracePath,
		WorkDir:   dir,
		Verifier:  c,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Kernels) != 2 {
		t.Fatalf("expected 2 kernels, got %+v", rep.Kernels)
	}
	var convDiag, normDiag *verify.KernelDiagnosis
	for i := range rep.Kernels {
		switch rep.Kernels[i].Name {
		case "opaque_conv_v3":
			convDiag = &rep.Kernels[i]
		case "_ZN10maca_flash13fused_rmsnormEPf.kd":
			normDiag = &rep.Kernels[i]
		}
	}
	if convDiag == nil || convDiag.Patchable == nil || *convDiag.Patchable || convDiag.NonPatchableKind != "miopen_precompiled" {
		t.Fatalf("expected opaque_conv_v3 flagged miopen_precompiled via enclosing cpu_op, got %+v", convDiag)
	}
	if normDiag == nil || normDiag.Patchable == nil || !*normDiag.Patchable || normDiag.SourceFile != hipPath || normDiag.SourceLine == nil || *normDiag.SourceLine != 2 {
		t.Fatalf("expected fused_rmsnorm mapped to %s:2, got %+v", hipPath, normDiag)
	}
	sum := summarizeReportWithRaw(rep, nil)
	if !strings.Contains(sum, "[non_patchable=miopen_precompiled]") || !strings.Contains(sum, "[src="+hipPath+":2]") {
		t.Fatalf("expected summary annotations, got:\n%s", sum)
	}
}

func TestParseMcTracerJSON_RealMACA310NanoSchemaAndOccupancy(t *testing.T) {
	raw := []byte(`{
		"traceEvents": [
			{"cat": "__metadata", "name": "process_name", "ph": "M", "pid": 2, "args": {"name": "C500", "version": "0.0.1"}},
			{"cat": "__metadata", "name": "process_name", "ph": "M", "pid": 50, "args": {"name": "Stream View"}},
			{"cat": "__metadata", "name": "process_name", "ph": "M", "pid": 51, "args": {"name": "Queue View"}},
			{"cat": "1", "dur": 457864965, "name": "[stream: 1]", "ph": "X", "pid": 51, "tid": 52, "ts": 1798519493529567482},
			{"cat": "1", "dur": 160882492, "name": "[queue: 5]", "ph": "X", "pid": 50, "tid": 50, "ts": 1798519493950583563},
			{"name": "mcMalloc", "ph": "X", "pid": 1, "tid": 658685, "ts": 1798519493531103377, "dur": 63156, "args": {"co_id": 2, "process_id": 658685}},
			{"name": "mcLaunchKernel", "ph": "X", "pid": 1, "tid": 658685, "ts": 1798519493978300000, "dur": 20000, "args": {"co_id": 28, "process_id": 658685}},
			{"cat": "1", "name": "mcblas__Mck_sgemm_nn_64x32x64_1m1n4k_256t_fp32_fp32_fp32_sb_0_0", "ph": "X", "pid": 2, "tid": 1024, "ts": 1798519493978352640, "dur": 231680, "args": {"co_id": 28, "complete_ts": 1798519493981419661, "device_id": 0, "stream_id": 1, "grid": {"x": 32, "y": 16, "z": 1}, "block": {"x": 256, "y": 1, "z": 1}, "mem": {"registers_per_thread": 102, "static_shared": 32768, "dynamic_shared": 0}}},
			{"cat": "1", "name": "memcpy HTOA(device,device)", "ph": "X", "pid": 2, "tid": 1024, "ts": 1798519493978590000, "dur": 100000, "args": {"co_id": 29, "device_id": 0, "stream_id": 1}}
		]
	}`)
	prof, err := ParseMcTracerJSON(raw)
	if err != nil {
		t.Fatalf("ParseMcTracerJSON failed: %v", err)
	}
	if len(prof.Kernels) != 2 {
		t.Fatalf("expected exactly 2 device kernels (no view bars/mcMalloc), got %d: %+v", len(prof.Kernels), prof.Kernels)
	}
	top := prof.Kernels[0]
	if top.Name != "mcblas__Mck_sgemm_nn_64x32x64_1m1n4k_256t_fp32_fp32_fp32_sb_0_0" {
		t.Fatalf("unexpected top kernel: %q", top.Name)
	}
	if top.DeviceTimeUs == nil || *top.DeviceTimeUs < 231.6 || *top.DeviceTimeUs > 231.7 {
		t.Fatalf("expected ns->us conversion 231.68us, got %v", top.DeviceTimeUs)
	}
	if top.GridCTAs == nil || *top.GridCTAs != 512 {
		t.Fatalf("expected GridCTAs=512, got %v", top.GridCTAs)
	}
	if top.ThreadsPerBlock == nil || *top.ThreadsPerBlock != 256 {
		t.Fatalf("expected ThreadsPerBlock=256, got %v", top.ThreadsPerBlock)
	}
	if top.RegistersPerThread == nil || *top.RegistersPerThread != 102 {
		t.Fatalf("expected RegistersPerThread=102, got %v", top.RegistersPerThread)
	}
	if top.SharedMemBytes == nil || *top.SharedMemBytes != 32768 {
		t.Fatalf("expected SharedMemBytes=32768, got %v", top.SharedMemBytes)
	}
	if gap := top.RawMetrics["host_launch_gap_us"]; gap < 32.0 || gap > 33.0 {
		t.Fatalf("expected co_id launch gap ~32.64us, got %.3f", gap)
	}
}

func TestParseMcTracerJSON_EpochMicrosNotMisclassifiedAsNanos(t *testing.T) {
	// 2026 Unix epoch in microseconds (~1.798e15) must remain in microseconds (scale=1.0), not scale=0.001.
	raw := []byte(`{
		"traceEvents": [
			{"cat": "kernel", "name": "k_epoch_us", "ph": "X", "pid": 0, "tid": 7, "ts": 1798519493527920, "dur": 450}
		]
	}`)
	prof, err := ParseMcTracerJSON(raw)
	if err != nil {
		t.Fatalf("ParseMcTracerJSON failed: %v", err)
	}
	if prof.Kernels[0].DeviceTimeUs == nil || *prof.Kernels[0].DeviceTimeUs != 450.0 {
		t.Fatalf("expected epoch microsecond duration preserved at 450.0us, got %v", prof.Kernels[0].DeviceTimeUs)
	}
}
