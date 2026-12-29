package profiler

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestBuildNCUAndNSysAndMcProfilerCommands(t *testing.T) {
	ncuArgs := BuildNCUCommand(RunConfig{
		Command:      []string{"python3", "karsi_official_adapter.py", "profile"},
		CaptureRange: true,
	})
	if slices.Contains(ncuArgs, "--units") {
		t.Fatalf("BuildNCUCommand must not emit deprecated --units flag: %v", ncuArgs)
	}
	for _, want := range []string{"--target-processes", "all", "--profile-from-start", "off", "--launch-count", "8", "--metrics"} {
		if !slices.Contains(ncuArgs, want) {
			t.Fatalf("BuildNCUCommand missing %q: %v", want, ncuArgs)
		}
	}

	repArgs := BuildNCUCommand(RunConfig{Command: []string{"cap.ncu-rep"}})
	if !slices.Contains(repArgs, "-i") || slices.Contains(repArgs, "--target-processes") {
		t.Fatalf("unexpected .ncu-rep args: %v", repArgs)
	}

	nsysArgs := BuildNSysProfileCommand(RunConfig{
		Command:      []string{"python3", "app.py"},
		CaptureRange: true,
	}, "/tmp/out")
	if !slices.Contains(nsysArgs, "--capture-range=cudaProfilerApi") || !slices.Contains(nsysArgs, "--capture-range-end=stop") {
		t.Fatalf("BuildNSysProfileCommand missing capture-range args: %v", nsysArgs)
	}

	mcArgs := BuildMcProfilerCommand(RunConfig{
		Command: []string{"python3", "app.py"},
	}, "/tmp/mc_out")
	idx := slices.Index(mcArgs, "--counts")
	if idx < 0 || idx+1 >= len(mcArgs) || mcArgs[idx+1] != "4" {
		t.Fatalf("BuildMcProfilerCommand must default --counts 4, got: %v", mcArgs)
	}
}

func TestParseNCU2025RealL4RawCSV(t *testing.T) {
	rawCSV := `==PROF== Connected to process 55574 (/usr/bin/python3.13)
case 1 (sid=0) {'num_heads': 16, 'head_dim': 72, 'seq_lens': [720]}: vendor_capture=single_clean_call; compile_meta: n_regs=242 n_spills=0 shared_bytes=14336
==PROF== Disconnected from process 55574
"Kernel Name","Block Size","Grid Size","device__attribute_max_registers_per_thread","launch__grid_size","launch__block_size","launch__registers_per_thread","launch__registers_per_thread_allocated","launch__shared_mem_per_block","launch__shared_mem_per_block_allocated","launch__shared_mem_per_block_driver","launch__shared_mem_config_size","gpu__time_duration.avg","gpu__time_duration.min","gpu__time_duration.max","gpu__time_duration.sum","dram__bytes.sum","dram__bytes.avg","dram__bytes.min","dram__bytes.max","sm__throughput.avg.pct_of_peak_sustained_elapsed","sm__throughput.max.pct_of_peak_sustained_elapsed","dram__throughput.avg.pct_of_peak_sustained_elapsed","dram__throughput.min.pct_of_peak_sustained_elapsed","lts__t_sector_hit_rate.pct","smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
"","","","","","","register/thread","register/thread","byte/block","byte/block","byte/block","byte","ns","ns","ns","ns","byte","byte","byte","byte","%","%","%","%","%","%","%"
"ampere_bf16_s1688gemm_bf16_128x128_ldg8_f2f_stages_32x1_nn","(128, 1, 1)","(32, 32, 1)","255","1,024","128","234","240","33,792","33,792","1,024","102,400","3,124,000","3,100,000","3,200,000","3,124,000","164,355,968","27,392,661.33","27,326,080","27,462,528","93.18","95.00","17.55","17.51","95.69","35.32","1.59"
`
	raw, err := ParseNCUCSV([]byte(rawCSV))
	if err != nil {
		t.Fatalf("ParseNCUCSV: %v", err)
	}
	if len(raw.Kernels) != 1 {
		t.Fatalf("expected 1 kernel, got %d", len(raw.Kernels))
	}
	k := raw.Kernels[0]
	if k.GridCTAs == nil || *k.GridCTAs != 1024 {
		t.Fatalf("expected GridCTAs=1024 (thousands comma parsed as scalar), got %v", k.GridCTAs)
	}
	if k.ThreadsPerBlock == nil || *k.ThreadsPerBlock != 128 {
		t.Fatalf("expected ThreadsPerBlock=128, got %v", k.ThreadsPerBlock)
	}
	if k.RegistersPerThread == nil || *k.RegistersPerThread != 234 {
		t.Fatalf("expected RegistersPerThread=234 (not device max 255 or allocated 240), got %v", k.RegistersPerThread)
	}
	if k.SharedMemBytes == nil || *k.SharedMemBytes != 33792 {
		t.Fatalf("expected SharedMemBytes=33792, got %v", k.SharedMemBytes)
	}
	if k.DeviceTimeUs == nil || *k.DeviceTimeUs != 3124.0 {
		t.Fatalf("expected DeviceTimeUs=3124.0, got %v", k.DeviceTimeUs)
	}
	if k.DRAMBytes == nil || *k.DRAMBytes != 164355968 {
		t.Fatalf("expected DRAMBytes=164355968 (.sum not overwritten by .avg/.min/.max), got %v", k.DRAMBytes)
	}
	if k.ComputePct == nil || *k.ComputePct != 93.18 {
		t.Fatalf("expected ComputePct=93.18 (.avg not overwritten by .max), got %v", k.ComputePct)
	}
	if k.MemoryPct == nil || *k.MemoryPct != 17.55 {
		t.Fatalf("expected MemoryPct=17.55 (.avg not overwritten by .min), got %v", k.MemoryPct)
	}
	if len(k.StallTop) == 0 || k.StallTop[0].Reason != "math_pipe_throttle" {
		t.Fatalf("expected top stall math_pipe_throttle, got %+v", k.StallTop)
	}

	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	fxPath := filepath.Join(t.TempDir(), "ncu_l4.csv")
	if err := os.WriteFile(fxPath, []byte(rawCSV), 0o644); err != nil {
		t.Fatal(err)
	}
	rep, err := Run(RunConfig{
		Backend:   BackendNCU,
		ParseFile: fxPath,
		ArchSpec: &verify.ArchSpec{
			Name:                   "sm_89",
			NumCUs:                 uintPtr(58),
			WarpSize:               uintPtr(32),
			MaxThreadsPerCU:        uintPtr(1536),
			MaxRegsPerCU:           uintPtr(65536),
			MaxSharedMemPerCUBytes: uintPtr(102400),
			MaxBlocksPerCU:         uintPtr(24),
		},
		Verifier: client,
	})
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if rep.Coverage.Overall != "complete" {
		t.Fatalf("expected complete coverage on L4 raw CSV, got %+v", rep.Coverage)
	}
}

func TestSanitizeMcProfC600OnChipBoundWarning(t *testing.T) {
	memPct := 2.8
	k := verify.ProfileKernelInput{
		Name:      "softfp8_gemm",
		MemoryPct: &memPct,
		RawMetrics: map[string]float64{
			"inst_executed":                       1e8,
			"l2_subp0_total_write_sector_queries": 6e8,
			"l2_subp1_total_write_sector_queries": 6e8,
			"shared_ld_transactions":              2.2e7,
			"shared_st_transactions":              2.6e7,
		},
	}
	warns := sanitizeMcProfCounters(&k)
	if !strings.Contains(strings.Join(warns, "\n"), "c600_onchip_l2_wsm_bound") {
		t.Fatalf("expected c600_onchip_l2_wsm_bound warning, got %v", warns)
	}
}

func resetProfilerCircuitBreaker() {
	brokenVendorBackends.Range(func(k, _ any) bool {
		brokenVendorBackends.Delete(k)
		return true
	})
}

func TestRunCascadeCircuitBreakerAndResidentCycleTraceFusion(t *testing.T) {
	resetProfilerCircuitBreaker()
	defer resetProfilerCircuitBreaker()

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

	countFile := filepath.Join(tmp, "calls.log")
	fakeNCU := filepath.Join(binDir, "ncu")
	script := "#!/bin/sh\necho x >> " + countFile + "\necho \"==ERROR== unrecognised option '--units'.\"\nexit 1\n"
	if err := os.WriteFile(fakeNCU, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cacheDir, "phase_cycles.json"), []byte(`{"total_cycles":2000,"gvm_wait_pct":45.0,"bsm_wait_pct":10.0,"compute_issue_pct":15.0,"epilogue_pct":10.0}`), 0o644); err != nil {
		t.Fatal(err)
	}

	readiness := probe.ProfilerReadiness{
		Tier:        "hardware_pmu",
		HardwarePMU: []string{fakeNCU},
	}
	cfg := CascadeConfig{
		Base:         RunConfig{Command: []string{"/bin/true"}, Verifier: client},
		PlatformHint: "sm_89",
		CacheDir:     cacheDir,
		Readiness:    &readiness,
		AdapterProfileFn: func() (string, string, string) {
			return "resident", "case 1: gpu_event_us=12.0us", ""
		},
	}
	r1 := RunCascade(cfg)
	r2 := RunCascade(cfg)
	rawLog, err := os.ReadFile(countFile)
	if err != nil {
		t.Fatalf("read ncu calls.log: %v", err)
	}
	if calls := len(strings.Fields(string(rawLog))); calls != 1 {
		t.Fatalf("expected circuit breaker to cap hard-failing ncu at 1 call, got %d (raw=%q)", calls, string(rawLog))
	}
	if !strings.Contains(strings.Join(r1.Fallbacks, "\n"), "unrecognised option") {
		t.Fatalf("expected stdout error captured in fallback, got %v", r1.Fallbacks)
	}
	if !strings.Contains(strings.Join(r2.Fallbacks, "\n"), "circuit_open") {
		t.Fatalf("expected circuit_open on second run, got %v", r2.Fallbacks)
	}

	cfg.ExplicitBackend = "resident"
	res := RunCascade(cfg)
	if !strings.Contains(res.Summary, "phase_cycles.json") || !strings.Contains(res.BackendUsed, "resident") {
		t.Fatalf("expected resident fast path to fuse cycle trace, got backend=%q summary=%s", res.BackendUsed, res.Summary)
	}
}
