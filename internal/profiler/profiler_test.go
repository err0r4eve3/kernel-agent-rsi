package profiler

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func fixturesDir(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		cand := filepath.Join(dir, "testdata", "profilers")
		if info, err := os.Stat(cand); err == nil && info.IsDir() {
			return cand
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("testdata/profilers not found")
		}
		dir = parent
	}
}

func TestOfflineProfilersAndL2Archive(t *testing.T) {
	fx := fixturesDir(t)
	archPath := filepath.Join(fx, "arch_public_example.json")

	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	store, err := memory.Open(filepath.Join(t.TempDir(), "mem"), client)
	if err != nil {
		t.Fatalf("memory.Open: %v", err)
	}
	defer store.Close()

	// 1. NCU raw CSV -> complete 3-limit occupancy (shared_mem binds -> single_wave_chain_bound).
	ncuRaw, err := Run(RunConfig{
		Backend:      BackendNCU,
		ParseFile:    filepath.Join(fx, "ncu_raw.csv"),
		ArchSpecPath: archPath,
		MemoryStore:  store,
		EpisodeID:    "ep-prof-ncu",
		Family:       "occupancy",
		Cases:        []string{"6"},
		Verifier:     client,
	})
	if err != nil {
		t.Fatalf("ncu raw Run failed: %v", err)
	}
	if ncuRaw.Schema != "karsi-profile/v1" || ncuRaw.Coverage.Overall != "complete" {
		t.Fatalf("unexpected ncu raw report: %+v", ncuRaw)
	}
	k0 := ncuRaw.Kernels[0]
	if k0.Occupancy.LimitingFactor != "shared_mem" || *k0.Occupancy.ResidentThreadsPerCU != 256 || *k0.Occupancy.SingleWave != true {
		t.Fatalf("unexpected ncu occupancy: %+v", k0.Occupancy)
	}
	if ncuRaw.EpisodeID != "ep-prof-ncu" {
		t.Fatalf("expected archived episode ep-prof-ncu, got %q", ncuRaw.EpisodeID)
	}
	vrep, err := store.VerifyEpisodes()
	if err != nil || !vrep.Passed || vrep.Total != 1 {
		t.Fatalf("L2 verify failed after profile archive (want Passed=true, Total=1): %+v err=%v", vrep, err)
	}
	ep, ok, err := store.GetEpisode("ep-prof-ncu")
	if err != nil || !ok || ep.ID != "ep-prof-ncu" || ep.Family != "occupancy" {
		t.Fatalf("archived episode ep-prof-ncu missing or mismatched: ok=%v ep=%+v err=%v", ok, ep, err)
	}

	// 2. NCU details CSV -> static+dynamic shared mem summed (8192 bytes) and compute_mte_bound.
	ncuDet, err := Run(RunConfig{
		Backend:      BackendNCU,
		ParseFile:    filepath.Join(fx, "ncu_details.csv"),
		ArchSpecPath: archPath,
		Verifier:     client,
	})
	if err != nil {
		t.Fatalf("ncu details Run failed: %v", err)
	}
	if ncuDet.Kernels[0].Bottleneck != "compute_mte_bound" {
		t.Fatalf("expected compute_mte_bound, got %s", ncuDet.Kernels[0].Bottleneck)
	}
	if ncuDet.Kernels[0].Occupancy.SharedMemLimitCTAs == nil || *ncuDet.Kernels[0].Occupancy.SharedMemLimitCTAs != 8 {
		t.Fatalf("expected shared_mem_limit_ctas=8 (65536/(4096+4096)), got %+v", ncuDet.Kernels[0].Occupancy)
	}

	// 3. NSys CSV -> missing hardware counters explicitly flagged as insufficient/partial.
	nsysRep, err := Run(RunConfig{
		Backend:      BackendNSys,
		ParseFile:    filepath.Join(fx, "nsys_kern_sum.csv"),
		ArchSpecPath: archPath,
		Verifier:     client,
	})
	if err != nil {
		t.Fatalf("nsys Run failed: %v", err)
	}
	if len(nsysRep.Kernels) != 2 || nsysRep.Coverage.Overall == "complete" {
		t.Fatalf("unexpected nsys report: %+v", nsysRep)
	}
	if nsysRep.Kernels[0].DeviceTimeUs == nil || *nsysRep.Kernels[0].DeviceTimeUs < 24.0 || *nsysRep.Kernels[0].DeviceTimeUs > 25.0 {
		t.Fatalf("expected median time ~24.8us, got %v", nsysRep.Kernels[0].DeviceTimeUs)
	}

	// 4. mcProfiler JSON -> emits fixed sampling window warning, uses device_time_us (6.4us).
	mcRep, err := Run(RunConfig{
		Backend:      BackendMcProfiler,
		ParseFile:    filepath.Join(fx, "mcprofiler_report.json"),
		ArchSpecPath: archPath,
		Verifier:     client,
	})
	if err != nil {
		t.Fatalf("mcprofiler Run failed: %v", err)
	}
	warned := false
	for _, w := range mcRep.Warnings {
		if strings.Contains(w, "mcprofiler_fixed_window_total_cycles") {
			warned = true
		}
	}
	if !warned {
		t.Fatalf("expected mcprofiler fixed-window warning, got %v", mcRep.Warnings)
	}
	if mcRep.Kernels[0].DeviceTimeUs == nil || *mcRep.Kernels[0].DeviceTimeUs != 6.4 {
		t.Fatalf("expected device_time_us=6.4, got %v", mcRep.Kernels[0].DeviceTimeUs)
	}
	if mcRep.Kernels[0].Bottleneck != "single_wave_chain_bound" {
		t.Fatalf("expected single_wave_chain_bound (256 CTAs <= 4*100), got %s", mcRep.Kernels[0].Bottleneck)
	}

	// 5. rocprofv3 kernel stats CSV -> timing parsed and missing counters explicitly flagged.
	rocRep, err := Run(RunConfig{
		Backend:      BackendRocprofV3,
		ParseFile:    filepath.Join(fx, "rocprofv3_kernel_stats.csv"),
		ArchSpecPath: archPath,
		Verifier:     client,
	})
	if err != nil {
		t.Fatalf("rocprofv3 Run failed: %v", err)
	}
	if len(rocRep.Kernels) != 2 || rocRep.Coverage.Overall == "complete" {
		t.Fatalf("unexpected rocprofv3 report: %+v", rocRep)
	}
	if rocRep.Kernels[0].DeviceTimeUs == nil || *rocRep.Kernels[0].DeviceTimeUs != 51.2 {
		t.Fatalf("expected 51.2us, got %v", rocRep.Kernels[0].DeviceTimeUs)
	}
}

func TestMcProfilerDirectoryAndCustomTemplate(t *testing.T) {
	fx := fixturesDir(t)
	tmp := t.TempDir()
	b, _ := os.ReadFile(filepath.Join(fx, "mcprofiler_report.json"))
	_ = os.WriteFile(filepath.Join(tmp, "event_batch_0.json"), b, 0o644)

	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	dirRep, err := Run(RunConfig{
		Backend:   BackendMcProfiler,
		ParseFile: tmp,
		Verifier:  client,
	})
	if err != nil || len(dirRep.Kernels) != 1 {
		t.Fatalf("mcprofiler dir parse failed: %+v err=%v", dirRep, err)
	}
	if dirRep.Coverage.Overall == "complete" {
		t.Fatalf("without arch_spec coverage must not be complete: %+v", dirRep.Coverage)
	}

	// Custom template writing JSON to {out_file}.
	customRep, err := Run(RunConfig{
		Backend:   BackendCustom,
		CustomCmd: []string{"/bin/sh", "-c", `printf '{"backend":"custom","kernels":[{"name":"ck","device_time_us":15.0,"compute_pct":70.0,"memory_pct":20.0}]}\n' > "$1"`, "sh", "{out_file}"},
		Verifier:  client,
	})
	if err != nil || len(customRep.Kernels) != 1 || customRep.Kernels[0].Bottleneck != "compute_mte_bound" {
		t.Fatalf("custom profiler Run failed: %+v err=%v", customRep, err)
	}

	// Regression: ncu details CSV without Metric Unit column must not misread column 0.
	noUnitCSV := []byte("ID,Kernel Name,Metric Name,Metric Value\n0,k_nounit,Duration,12.5\n0,k_nounit,Compute (SM) Throughput,70.0\n")
	nuProf, err := ParseNCUCSV(noUnitCSV)
	if err != nil || len(nuProf.Kernels) != 1 || nuProf.Kernels[0].DeviceTimeUs == nil || *nuProf.Kernels[0].DeviceTimeUs != 12.5 {
		t.Fatalf("expected ncu details without Metric Unit to preserve value=12.5, got %+v err=%v", nuProf, err)
	}

	// Regression: mcProfiler nested metrics must preserve flops for roofline.
	nestedJSON := []byte(`{"name":"k_nested","metrics":{"device_time_us":10.0,"dram_bytes":4000000,"flops":1000000000}}`)
	npProf, err := ParseMcProfilerJSON(nestedJSON)
	if err != nil || len(npProf.Kernels) != 1 || npProf.Kernels[0].FLOPs == nil || *npProf.Kernels[0].FLOPs != 1e9 {
		t.Fatalf("expected nested mcprofiler metrics to preserve flops=1e9, got %+v err=%v", npProf, err)
	}

	// Stall-reason parsing on NCU details CSV and mcProfiler JSON.
	stallCSV := []byte("ID,Kernel Name,Metric Name,Metric Unit,Metric Value\n0,mla_k,smsp__warp_issue_stalled_long_scoreboard_per_issue_active.ratio,%,36.5\n0,mla_k,smsp__warp_issue_stalled_barrier_per_issue_active.ratio,%,18.0\n0,mla_k,Duration,usecond,20.0\n")
	stProf, err := ParseNCUCSV(stallCSV)
	if err != nil || len(stProf.Kernels) != 1 || len(stProf.Kernels[0].StallTop) != 2 {
		t.Fatalf("expected 2 parsed NCU stalls, got %+v err=%v", stProf, err)
	}
	if stProf.Kernels[0].StallTop[0].Reason != "long_scoreboard" || stProf.Kernels[0].StallTop[0].Pct != 36.5 {
		t.Fatalf("unexpected top NCU stall: %+v", stProf.Kernels[0].StallTop)
	}

	mcStallJSON := []byte(`{"name":"mla_mc","device_time_us":12.0,"stall_top":[{"reason":"bank_conflict","pct":28.0}],"Stall long_scoreboard":19.5}`)
	mcsProf, err := ParseMcProfilerJSON(mcStallJSON)
	if err != nil || len(mcsProf.Kernels) != 1 || len(mcsProf.Kernels[0].StallTop) != 2 {
		t.Fatalf("expected 2 parsed mcProfiler stalls, got %+v err=%v", mcsProf, err)
	}
	if mcsProf.Kernels[0].StallTop[0].Reason != "bank_conflict" {
		t.Fatalf("expected bank_conflict as top stall, got %+v", mcsProf.Kernels[0].StallTop)
	}

	// Real mcProfiler PMU v2 keys -> STALL_002 / STALL_005 via Rust analyzer.
	pmuRep, err := Run(RunConfig{
		Backend:   BackendMcProfiler,
		ParseFile: filepath.Join(fx, "mcprofiler_pmu_v2.json"),
		Verifier:  client,
	})
	if err != nil || len(pmuRep.Kernels) != 1 {
		t.Fatalf("mcprofiler PMU v2 Run failed: %+v err=%v", pmuRep, err)
	}
	pmuLevers := strings.Join(pmuRep.Kernels[0].RecommendedLevers, "\n")
	if !strings.Contains(pmuLevers, "STALL_002") || !strings.Contains(pmuLevers, "STALL_005") {
		t.Fatalf("expected STALL_002 and STALL_005 levers, got: %s", pmuLevers)
	}

	// mcTracer Chrome Trace JSON -> STALL_001 via Rust analyzer.
	traceRep, err := Run(RunConfig{
		Backend:   BackendMcProfiler,
		ParseFile: filepath.Join(fx, "mctracer_timeline.json"),
		Verifier:  client,
	})
	if err != nil || len(traceRep.Kernels) != 1 {
		t.Fatalf("mctracer Run failed: %+v err=%v", traceRep, err)
	}
	traceLevers := strings.Join(traceRep.Kernels[0].RecommendedLevers, "\n")
	if !strings.Contains(traceLevers, "STALL_001") {
		t.Fatalf("expected STALL_001 lever from mctracer timeline, got: %s", traceLevers)
	}
}

func TestMcProfilerAndMcTracerCLIAndDutyGuard(t *testing.T) {
	argv := BuildMcProfilerCommand(RunConfig{
		ProfilerBin: "/opt/linux-perf-kit/mcProfiler",
		EpisodeID:   "ep-mla-decode",
		KernelName:  "flash_mla_decode",
		Command:     []string{"./bench", "--arg", "hello world"},
	}, "/tmp/out")
	joined := strings.Join(argv, " ")
	if len(argv) < 2 || argv[1] != "perf_exec" {
		t.Fatalf("expected perf_exec subcommand, got %v", argv)
	}
	if strings.Contains(joined, "--single-pass") {
		t.Fatalf("must not emit --single-pass by default: %v", argv)
	}
	for _, want := range []string{"--casename", "ep-mla-decode", "--kernelnames", "flash_mla_decode", "--counts", "4", "--output", "/tmp/out", "--cmdline", "./bench --arg 'hello world'"} {
		if !slices.Contains(argv, want) {
			t.Fatalf("missing %q in mcProfiler argv: %v", want, argv)
		}
	}

	// Official linux-perf-kit `report_dumped_result.json` + `report.txt.csv` parsing.
	officialDumped := []byte(`{
  "Summary": [
    {"name": "Total Instructions", "data": 14107170468, "isError": false},
    {"name": "Total Cycles", "data": 1772257.623, "isError": false},
    {"name": "Compute Instructions busy Duty", "data": 96.17, "isError": false},
    {"name": "RoofLine", "processed_data": {"all_ops": 1196827512704.0, "all_memacs": 3132960672.0}, "isError": false}
  ],
  "CE Statistics": [
    {"name": "WORKGROUPS", "data": 4622130.0, "isError": false},
    {"name": "Average Wave life cycles", "data": 4094.03, "isError": false}
  ],
  "ISU Statistics": [
    {"name": "DPC Computing cycles comparison", "data": {"0": 6500000.0, "1": 4000000.0, "2": 4000000.0, "3": 4000000.0}, "isError": false},
    {"name": "ISU stall cycles layout", "data": {"wsm_stall": 100000.0, "vls_wdata_stall": 900000.0}, "isError": false}
  ],
  "Memory Statistics": [
    {"name": "L2C Hit Rate", "data": 95.31, "isError": false},
    {"name": "Global Memory Read bytes", "data": 596322656.0, "isError": false},
    {"name": "Global Memory Write bytes", "data": 2536638016.0, "isError": false}
  ],
  "Workgroup Memory": [
    {"name": "total instructions", "data": 82944.0, "isError": false}
  ],
  "GPU Throughput Statistics": [
    {"name": "L2C Duty ratio", "data": 0.15, "isError": false}
  ]
}`)
	offProf, err := ParseMcProfilerJSON(officialDumped)
	if err != nil || len(offProf.Kernels) != 1 {
		t.Fatalf("ParseMcProfilerJSON official dumped report failed: %+v err=%v", offProf, err)
	}
	ok0 := offProf.Kernels[0]
	if ok0.ComputePct == nil || *ok0.ComputePct < 96.0 || ok0.L2HitPct == nil || *ok0.L2HitPct < 95.0 {
		t.Fatalf("expected ComputePct~96.17 and L2HitPct~95.31, got compute=%v l2=%v", ok0.ComputePct, ok0.L2HitPct)
	}
	if ok0.FLOPs == nil || *ok0.FLOPs != 1196827512704.0 || ok0.DRAMBytes == nil || *ok0.DRAMBytes != 3132960672.0 {
		t.Fatalf("expected FLOPs and DRAMBytes from official report, got flops=%v dram=%v", ok0.FLOPs, ok0.DRAMBytes)
	}
	if len(ok0.StallTop) == 0 || ok0.StallTop[0].Reason != "vls_wdata" {
		t.Fatalf("expected top stall vls_wdata, got %+v", ok0.StallTop)
	}
	if ok0.RawMetrics["dpc_computing_cycles_imbalance"] <= 1.35 || ok0.RawMetrics["bsm_workgroup_memory_instructions"] != 82944.0 {
		t.Fatalf("expected DPC imbalance and WSM instructions in RawMetrics, got %+v", ok0.RawMetrics)
	}

	officialCSV := []byte("Name,Description,Value\nCompute Instructions busy Duty,duty,88.5%\nL2C Hit Rate,hit,91.2%\nTotal Cycles,cycles,\"1,772,257.62(Kcycles)\"\n")
	csvProf, err := ParseMcProfilerCSV(officialCSV)
	if err != nil || len(csvProf.Kernels) != 1 || csvProf.Kernels[0].ComputePct == nil || *csvProf.Kernels[0].ComputePct != 88.5 {
		t.Fatalf("ParseMcProfilerCSV vertical report.txt.csv failed: %+v err=%v", csvProf, err)
	}

	targv := BuildMcTracerCommand(RunConfig{Command: []string{"./prog"}}, "/tmp/trace")
	tjoined := strings.Join(targv, " ")
	if !strings.Contains(tjoined, "-t api,stream") || !strings.Contains(tjoined, "--odname /tmp/trace") {
		t.Fatalf("expected -t api,stream and --odname in mcTracer argv: %v", targv)
	}

	// Fake mcProfiler verifies automatic CWD resolution into its install dir for relative config/.
	kitDir := filepath.Join(t.TempDir(), "linux-perf-kit")
	if err := os.MkdirAll(filepath.Join(kitDir, "config"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(kitDir, "config", "batches.json"), []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	fakeBin := filepath.Join(kitDir, "mcProfiler")
	script := `#!/bin/sh
if [ ! -f config/batches.json ]; then
  echo "missing relative config/batches.json in cwd=$(pwd)" >&2
  exit 2
fi
out=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--output" ]; then
    out="$2"
    shift 2
    continue
  fi
  shift
done
printf '{"name":"k_ok","device_time_us":12.0}\n' > "$out/report.json"
`
	if err := os.WriteFile(fakeBin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	liveRep, err := Run(RunConfig{
		Backend:     BackendMcProfiler,
		ProfilerBin: fakeBin,
		Command:     []string{"./prog"},
		Verifier:    client,
	})
	if err != nil || len(liveRep.Kernels) != 1 || liveRep.Kernels[0].Name != "k_ok" {
		t.Fatalf("expected fake mcProfiler live run to resolve relative config/, got %+v err=%v", liveRep, err)
	}

	// Overflow duty guard (>100%) must strip invalid ComputePct and warn.
	overflowJSON := []byte(`{"name":"gemm_bad","device_time_us":20.0,"ap_mma_duty":1527.43,"ap_mte_duty":373.27}`)
	ovProf, err := ParseMcProfilerJSON(overflowJSON)
	if err != nil {
		t.Fatalf("ParseMcProfilerJSON overflow failed: %v", err)
	}
	if ovProf.Kernels[0].ComputePct != nil {
		t.Fatalf("expected invalid ComputePct stripped to nil, got %v", *ovProf.Kernels[0].ComputePct)
	}
	if _, exists := ovProf.Kernels[0].RawMetrics["ap_mte_duty"]; exists {
		t.Fatalf("expected invalid ap_mte_duty removed from RawMetrics")
	}
	if !strings.Contains(strings.Join(ovProf.Warnings, "\n"), "mcprofiler_invalid_duty_overflow") {
		t.Fatalf("expected mcprofiler_invalid_duty_overflow warning, got %v", ovProf.Warnings)
	}
}

func TestLoadArchSpecUnwrapsHardwareProfileV1(t *testing.T) {
	spec, err := LoadArchSpec(filepath.Join("..", "..", "hardware", "profiles", "nvidia-a100-sm80.json"))
	if err != nil {
		t.Fatalf("LoadArchSpec hardware profile wrapper failed: %v", err)
	}
	if spec == nil || spec.Name != "sm_80" || spec.NumCUs == nil || *spec.NumCUs != 108 {
		t.Fatalf("expected unwrapped sm_80 (108 SMs), got %+v", spec)
	}
}

// The source of a kernel comes from the trace hint at its position, so a report without hints must not shift them.
func TestADirectoryOfReportsKeepsTheHintsInPlace(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	for name, text := range map[string]string{
		"a_counters.json": `{"name":"plain","metrics":{"device_time_us":10.0}}`,
		"b_trace.json":    `{"traceEvents":[{"name":"traced","cat":"kernel","ph":"X","pid":1,"tid":1,"ts":0,"dur":4,"args":{"kernel_file":"traced.py"}}]}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	prof, err := ParseMcProfilerPath(dir)
	if err != nil || len(prof.Kernels) != 2 || len(prof.traceHints) != 2 {
		t.Fatalf("kernels=%d hints=%d err=%v", len(prof.Kernels), len(prof.traceHints), err)
	}
	if prof.Kernels[1].Name != "traced" || prof.traceHints[0].kernelFile != "" || prof.traceHints[1].kernelFile == "" {
		t.Errorf("hints are not next to their kernels: %+v", prof.traceHints)
	}
}
