package profiler

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRunCascadeDegradesPMUToTracerAndLoweredIR(t *testing.T) {
	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "vendor-bin")
	cacheDir := filepath.Join(tmp, "cache")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Fake ncu simulates container ERR_NVGPUCTRPERM permission denial.
	fakeNCU := filepath.Join(binDir, "ncu")
	ncuScript := `#!/bin/sh
echo "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters" >&2
exit 1
`
	if err := os.WriteFile(fakeNCU, []byte(ncuScript), 0o755); err != nil {
		t.Fatal(err)
	}

	// Fake nsys succeeds with two sub-kernels so hotspot % shares are computed.
	fx := fixturesDir(t)
	nsysCSV, err := os.ReadFile(filepath.Join(fx, "nsys_kern_sum.csv"))
	if err != nil {
		t.Fatal(err)
	}
	fakeNSys := filepath.Join(binDir, "nsys")
	nsysScript := "#!/bin/sh\nif [ \"$1\" = \"profile\" ]; then\n  out=\"\"\n  while [ \"$#\" -gt 0 ]; do\n    if [ \"$1\" = \"-o\" ]; then out=\"$2\"; shift 2; continue; fi\n    shift\n  done\n  touch \"${out}.nsys-rep\"\n  exit 0\nfi\ncat << 'EOF'\n" + string(nsysCSV) + "\nEOF\n"
	if err := os.WriteFile(fakeNSys, []byte(nsysScript), 0o755); err != nil {
		t.Fatal(err)
	}

	// Write a lowered PTX artifact into cacheDir so Tier-3 static IR diagnosis fuses into the cascade.
	ptxSample := `.version 8.0
.target sm_80
.visible .entry fused_decode_stage1() {
	.reg .f32 %f<64>;
	.shared .align 16 .b8 smem[8192];
	ld.global.nc.v4.u32 {%r1,%r2,%r3,%r4}, [%rd1];
	mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1,%f2,%f3,%f4}, {%r1,%r2}, {%r3}, {%f1,%f2,%f3,%f4};
	bar.sync 0;
	st.global.v2.u32 [%rd2], {%r5,%r6};
	ret;
}
`
	if err := os.WriteFile(filepath.Join(cacheDir, "fused_decode_stage1.ptx"), []byte(ptxSample), 0o644); err != nil {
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
		},
		PlatformHint: "sm_80",
		CacheDir:     cacheDir,
		Readiness:    &readiness,
		AdapterProfileFn: func() (string, string, string) {
			return "profile_cmd", "case 0: median 24.8us warm, 710 GB/s (46% of 1555 GB/s peak)", ""
		},
	})

	if !strings.Contains(res.TierUsed, "timeline_tracer") || !strings.Contains(res.TierUsed, "compiler_static") {
		t.Fatalf("expected fused timeline_tracer+compiler_static tier, got tier=%q backend=%q summary=\n%s", res.TierUsed, res.BackendUsed, res.Summary)
	}
	if !strings.Contains(res.Summary, "hotspot=") {
		t.Fatalf("expected multi-kernel hotspot %% share in summary, got:\n%s", res.Summary)
	}
	if !strings.Contains(res.Summary, "710 GB/s") {
		t.Fatalf("expected adapter bandwidth line fused into incomplete timeline report, got:\n%s", res.Summary)
	}
	if !strings.Contains(res.Summary, "static_ir[fused_decode_stage1.ptx]:") {
		t.Fatalf("expected Tier-3 static_ir diagnosis in summary, got:\n%s", res.Summary)
	}
	if !strings.Contains(res.Summary, "degraded_from: ncu(hardware_pmu):") {
		t.Fatalf("expected explicit PMU fallback provenance in summary, got:\n%s", res.Summary)
	}
}

func TestDiagnoseLoweredIRPrioritizesSpillingSubkernelOverLargerSpecializations(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Skipf("verifier unavailable: %v", err)
	}
	defer vc.Close()

	cacheDir := t.TempDir()
	for idx, extra := range []string{"v_add_f32 v0, v1, v2", "v_add_f32 v0, v1, v2\n\tv_mul_f32 v3, v0, v1"} {
		subDir := filepath.Join(cacheDir, fmt.Sprintf("spec_%d", idx))
		if err := os.MkdirAll(subDir, 0o755); err != nil {
			t.Fatal(err)
		}
		largeClean := ".text\n" + strings.Repeat("\tv_fma_f32 v0, v1, v2, v3\n\tds_read_b128 v[4:7], v8\n", 40) + "\t" + extra + "\n\ts_endpgm\n"
		if err := os.WriteFile(filepath.Join(subDir, "_chunk_delta_out_kernel.amdgcn"), []byte(largeClean), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	spillDir := filepath.Join(cacheDir, "spec_spill")
	if err := os.MkdirAll(spillDir, 0o755); err != nil {
		t.Fatal(err)
	}
	smallSpill := ".text\n\tbuffer_store_dword v10, off, s[0:3], s32 offset:16 ; 4-byte Folded Spill\n\tbuffer_load_dword v10, off, s[0:3], s32 offset:16 ; 4-byte Folded Reload\n\tv_fma_f32 v0, v1, v2, v3\n\ts_endpgm\n"
	if err := os.WriteFile(filepath.Join(spillDir, "_chunk_delta_attn_kernel.amdgcn"), []byte(smallSpill), 0o644); err != nil {
		t.Fatal(err)
	}

	got := diagnoseLoweredIRDir(vc, cacheDir)
	if !strings.Contains(got, "static_ir[_chunk_delta_attn_kernel.amdgcn]:") {
		t.Fatalf("expected spilling sub-kernel surfaced in static_ir summary, got:\n%s", got)
	}
	if strings.Index(got, "_chunk_delta_attn_kernel.amdgcn") > strings.Index(got, "_chunk_delta_out_kernel.amdgcn") {
		t.Fatalf("expected spilling sub-kernel ranked first ahead of larger clean kernel, got:\n%s", got)
	}
	if strings.Count(got, "static_ir[_chunk_delta_out_kernel.amdgcn]:") != 1 {
		t.Fatalf("expected duplicate shape specializations of _chunk_delta_out_kernel deduplicated to 1 line, got:\n%s", got)
	}
}

func TestClassifyIRPathRecognizesMacaAsm(t *testing.T) {
	hint, prio, ok := classifyIRPath("/tmp/cache/baseline_bin.maca_asm")
	if !ok || hint != "maca_asm" || prio != 1 {
		t.Fatalf("classifyIRPath(.maca_asm) = (%q, %d, %v), want (maca_asm, 1, true)", hint, prio, ok)
	}
	if stem := irKernelStem("baseline_bin.maca_asm"); stem != "baseline_bin" {
		t.Fatalf("irKernelStem(.maca_asm) = %q, want baseline_bin", stem)
	}
}
