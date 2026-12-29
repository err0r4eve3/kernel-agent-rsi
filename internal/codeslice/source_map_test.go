package codeslice

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCanonicalKernelSymbol(t *testing.T) {
	cases := []struct {
		raw       string
		wantBase  string
		wantCanon string
	}{
		{
			raw:       "_ZN5flash18mla_paged_decode_kILi128ELb1EEEvPK6__halfPf.kd",
			wantBase:  "mla_paged_decode_k",
			wantCanon: "flash::mla_paged_decode_k",
		},
		{
			raw:       "_ZN5flash4TileILi2EE6kernelEv",
			wantBase:  "kernel",
			wantCanon: "flash::Tile::kernel",
		},
		{
			raw:       "_Z15my_fused_kernelDF16bPf [clone .kd]",
			wantBase:  "my_fused_kernel",
			wantCanon: "my_fused_kernel",
		},
		{
			raw:       "void maca_flash::fused_rmsnorm_kernel<float>(float const*, int) const",
			wantBase:  "fused_rmsnorm_kernel",
			wantCanon: "maca_flash::fused_rmsnorm_kernel",
		},
		{
			raw:       "_ZN12_GLOBAL__N_111helper_kernEv",
			wantBase:  "helper_kern",
			wantCanon: "(anonymous)::helper_kern",
		},
		{
			raw:       "_ZN2ns6WidgetC1Ev",
			wantBase:  "Widget",
			wantCanon: "ns::Widget",
		},
		{
			raw:       "plain_triton_kernel_0d1d2",
			wantBase:  "plain_triton_kernel_0d1d2",
			wantCanon: "plain_triton_kernel_0d1d2",
		},
	}
	for _, tc := range cases {
		base, _, canon := CanonicalKernelSymbol(tc.raw)
		if base != tc.wantBase || canon != tc.wantCanon {
			t.Fatalf("CanonicalKernelSymbol(%q) = (base=%q, canon=%q), want (%q, %q)", tc.raw, base, canon, tc.wantBase, tc.wantCanon)
		}
	}
}

func TestClassifyPatchabilityAndNoFalsePositives(t *testing.T) {
	nonPatch := []struct {
		kernel string
		op     string
		file   string
		stack  []string
		kind   string
	}{
		{"Cijk_Alik_Bljk_BBS_BH_MT128x128x64_SE", "", "", nil, "tensile_precompiled"},
		{"some_conv_kernel", "aten::miopen_convolution", "", nil, "miopen_precompiled"},
		{"triton_red_fused__to_copy_sum_12", "", "", nil, "triton_inductor_generated"},
		{"custom_name", "", "/tmp/torchinductor_root/ab/cdef.py", nil, "triton_inductor_generated"},
		{"_ZN2ck15tensor_operation12grid_gemm_kILi64EEEvPf", "", "", nil, "rocm_ck_template"},
		{"_ZN7ck_tile10gemm_kernEv", "", "", nil, "rocm_ck_template"},
		{"nvjet_hss_128x128_64x4_1x1_v_bz_TNT", "", "", nil, "cuda_vendor_precompiled"},
		{"mcblas_sgemm_tn", "", "", nil, "maca_vendor_precompiled"},
		{"ncclDevKernel_AllReduce_Sum_f16", "", "", nil, "runtime_or_comm_primitive"},
		{"Memcpy DtoD (Device -> Device)", "", "", nil, "runtime_or_comm_primitive"},
	}
	for _, tc := range nonPatch {
		v := ClassifyPatchability(tc.kernel, tc.op, tc.file, tc.stack)
		if v.Patchable || v.Kind != tc.kind {
			t.Fatalf("ClassifyPatchability(%q, op=%q) = %+v, want patchable=false kind=%q", tc.kernel, tc.op, v, tc.kind)
		}
	}

	// False positive guards: flashck::, block::reduce, legitimate custom Triton.
	for _, k := range []string{
		"_ZN7flashck6kernelEv",
		"void block::reduce<float>(float*)",
		"_ZN5flash10dsa_kernelEPf.kd",
		"mla_paged_decode_kernel",
	} {
		v := ClassifyPatchability(k, "aten::custom", "", nil)
		if !v.Patchable {
			t.Fatalf("unexpected non-patchable verdict for %q: %+v", k, v)
		}
	}

	// Legitimate Python files under temp dirs must stay editable.
	tmpPy := filepath.Join(t.TempDir(), "mla_triton.py")
	if !isEditableSourcePath(tmpPy) {
		t.Fatalf("expected temp workspace Python file %q to be editable", tmpPy)
	}
	if isEditableSourcePath("/tmp/torchinductor_root/ab/cdef.py") {
		t.Fatal("expected inductor cache Python file to be non-editable")
	}
}

func TestResolveSourcesTritonGluonEmbeddedAndTensile(t *testing.T) {
	dir := t.TempDir()

	// 1. Triton + Gluon launchers inside legitimate temp dir.
	pyPath := filepath.Join(dir, "mla_triton.py")
	pySrc := strings.Join([]string{
		"import triton",
		"import triton.language as tl",
		"",
		"@triton.autotune(configs=[], key=['N'])",
		"@triton.jit",
		"def fwd_mla_kernel(X):",
		"    pass",
		"",
		"@gluon.jit",
		"def gluon_norm_kernel(X):",
		"    pass",
		"",
	}, "\n")
	if err := os.WriteFile(pyPath, []byte(pySrc), 0o644); err != nil {
		t.Fatal(err)
	}
	resTriton := ResolveKernelSource(ResolveRequest{
		KernelName:  "fwd_mla_kernel_0d1d2",
		KernelFile:  pyPath + "(6): fwd_mla_kernel",
		SearchRoots: []string{dir},
	}, nil)
	if !resTriton.Patchable || resTriton.Method != "triton_launcher" || resTriton.SourceFile != pyPath || resTriton.SourceLine != 4 {
		t.Fatalf("unexpected triton launcher resolution: %+v", resTriton)
	}
	resGluon := ResolveKernelSource(ResolveRequest{
		KernelName:  "gluon_norm_kernel_0d1d2",
		SearchRoots: []string{dir},
	}, nil)
	if !resGluon.Patchable || resGluon.Method != "triton_symbol_index" || resGluon.SourceFile != pyPath || resGluon.SourceLine != 9 {
		t.Fatalf("unexpected gluon fallback resolution: %+v", resGluon)
	}

	// 2. Python load_inline embedded C++ kernel line calculation.
	embPath := filepath.Join(dir, "inline_ext.py")
	embSrc := strings.Join([]string{
		"from torch.utils.cpp_extension import load_inline",
		"cuda_src = \"\"\"",
		"#include <cuda_runtime.h>",
		"__global__ void helper_zero(float* x) { x[0] = 0; }",
		"__global__ void dsa_indexer_k(float* x) {",
		"    int i = blockIdx.x;",
		"    x[i] = 1.0f;",
		"}",
		"__global__ void pad0(float* x) {}",
		"__global__ void pad1(float* x) {}",
		"__global__ void pad2(float* x) {}",
		"__global__ void pad3(float* x) {}",
		"__global__ void pad4(float* x) {}",
		"__global__ void pad5(float* x) {}",
		"__global__ void pad6(float* x) {}",
		"__global__ void pad7(float* x) {}",
		"__global__ void pad8(float* x) {}",
		"\"\"\"",
		"",
	}, "\n")
	if err := os.WriteFile(embPath, []byte(embSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	g := BuildSearchGraph([]string{dir})
	resEmb := ResolveKernelSource(ResolveRequest{
		KernelName: "_ZN5flash13dsa_indexer_kEPf.kd",
	}, g)
	if !resEmb.Patchable || resEmb.Method != "embedded_symbol_index" || resEmb.SourceFile != embPath || resEmb.SourceLine != 5 {
		t.Fatalf("unexpected embedded_src resolution: %+v", resEmb)
	}

	// 3. Tensile .dat artifact lookup (non-patchable breadcrumb).
	libDir := filepath.Join(dir, "lib", "hipblaslt", "library")
	if err := os.MkdirAll(libDir, 0o755); err != nil {
		t.Fatal(err)
	}
	datPath := filepath.Join(libDir, "TensileLibrary_BB_Alik_Bljk_Type_BB_gfx1100.dat")
	if err := os.WriteFile(datPath, []byte("header MT128x128x64 footer"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("TRACELENS_ROCM_LIBRARY_DIRS", libDir)
	resTensile := ResolveKernelSource(ResolveRequest{
		KernelName: "Cijk_Alik_Bljk_BBS_BH_MT128x128x64_SE",
		TargetArch: "gfx1100",
	}, nil)
	if resTensile.Patchable || resTensile.NonPatchableKind != "tensile_precompiled" || resTensile.Method != "library_artifact" || !strings.HasSuffix(resTensile.SourceFile, "gfx1100.dat") {
		t.Fatalf("unexpected tensile artifact resolution: %+v", resTensile)
	}

	// 4. Local workspace CK override when source actually exists in the repo.
	ckPath := filepath.Join(dir, "ck_override.hip")
	if err := os.WriteFile(ckPath, []byte("namespace ck {\n__global__ void custom_ck_k(float* x) {}\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gCK := BuildSearchGraph([]string{dir})
	resCK := ResolveKernelSource(ResolveRequest{
		KernelName: "_ZN2ck11custom_ck_kEPf.kd",
	}, gCK)
	if !resCK.Patchable || resCK.Method != "symbol_index" || resCK.SourceFile != ckPath || resCK.SourceLine != 2 {
		t.Fatalf("expected editable workspace CK override, got %+v", resCK)
	}
}

func TestGroundHotspotsResolvesMangledSecondKernel(t *testing.T) {
	dir := t.TempDir()
	hipPath := filepath.Join(dir, "multi_kernels.hip")
	hipSrc := strings.Join([]string{
		"namespace flash {",
		"__global__ void cold_kernel(float* x) {",
		"    int i = blockIdx.x;",
		"    x[i] = 0.0f;",
		"}",
		"__global__ void hot_kernel(float* x) {",
		"    int i = blockIdx.x;",
		"    x[i] = x[i] + 1.0f;",
		"}",
		"}",
		"",
	}, "\n")
	if err := os.WriteFile(hipPath, []byte(hipSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	profileText := "_ZN5flash10hot_kernelEPf.kd: bottleneck=memory_bandwidth_bound, 42.1us"
	spans, err := GroundHotspots(hipPath, "memory", profileText, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) == 0 {
		t.Fatal("expected at least one grounded span")
	}
	if spans[0].Symbol != "hot_kernel" || spans[0].StartLine < 6 || spans[0].StartLine > 9 {
		t.Fatalf("expected span anchored on hot_kernel (lines 6..9), got %+v", spans[0])
	}

	// Demangled C++ signature with "::" namespaces and multi-line [src=...] tag pointing to second file.
	cppProfile := "other.hip: bottleneck=compute [src=other.hip:1]\nvoid flash::hot_kernel<128>(float*): bottleneck=memory_bandwidth_bound, 18.0us"
	spans2, err := GroundHotspots(hipPath, "memory", cppProfile, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(spans2) == 0 || spans2[0].Symbol != "hot_kernel" {
		t.Fatalf("expected demangled C++ signature anchored on hot_kernel, got %+v", spans2)
	}
}

func TestResolveTensileInfersISAAndSkipsTritonCacheFrame(t *testing.T) {
	dir := t.TempDir()
	libDir := filepath.Join(dir, "lib", "rocblas", "library")
	if err := os.MkdirAll(libDir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, fn := range []string{
		"TensileLibrary_Type_HH_Ailk_Bljk_gfx908.dat",
		"TensileLibrary_Type_HH_Ailk_Bljk_gfx1100.dat",
	} {
		if err := os.WriteFile(filepath.Join(libDir, fn), []byte("MT128x128x16"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("TRACELENS_ROCM_LIBRARY_DIRS", libDir)
	res := ResolveKernelSource(ResolveRequest{
		KernelName: "Cijk_Ailk_Bljk_HHS_BH_MT128x128x16_ISA1100_SE",
	}, nil)
	if res.Patchable || !strings.Contains(res.SourceFile, "gfx1100.dat") {
		t.Fatalf("expected _ISA1100_ to select gfx1100.dat, got %+v", res)
	}

	userPy := filepath.Join(dir, "user_kern.py")
	if err := os.WriteFile(userPy, []byte("@triton.jit\ndef my_kern(X):\n    pass\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	resFrame := ResolveKernelSource(ResolveRequest{
		KernelName:  "my_kern_0d1d2",
		CallStack:   []string{"/root/.triton/cache/abc/wrapper.py(12): launch", userPy + "(2): my_kern"},
		SearchRoots: []string{dir},
	}, nil)
	if !resFrame.Patchable || resFrame.SourceFile != userPy || resFrame.Method != "triton_launcher" {
		t.Fatalf("expected .triton/cache frame skipped to user_kern.py, got %+v", resFrame)
	}
}
