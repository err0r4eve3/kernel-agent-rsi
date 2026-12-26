package verify

import "testing"

func TestDiffLoweredIRAndFalseDepIPC(t *testing.T) {
	c, err := NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	grouped := `
v_add_f32 v0, v1, v2
v_add_f32 v3, v4, v5
v_xor_b32 v6, v7, v8
v_xor_b32 v9, v10, v11
`
	noopRep, err := c.DiffLoweredIR(grouped, grouped, "amdgcn", "interleave")
	if err != nil {
		t.Fatalf("DiffLoweredIR noop: %v", err)
	}
	if !noopRep.IRNoOp || noopRep.TransformationRealized {
		t.Fatalf("expected ir_noop=true and realized=false, got %+v", noopRep)
	}

	rvvWar := `
vmin.vv vns0, v1, v2
vxor.vv vns1, vns0, v3
vmin.vv vns0, v4, v5
vxor.vv vns2, vns0, v6
`
	rvvClean := `
vmin.vv vns0, v1, v2
vxor.vv vns1, vns0, v3
vmin.vv vns9, v4, v5
vxor.vv vns2, vns9, v6
`
	recolorRep, err := c.DiffLoweredIR(rvvWar, rvvClean, "riscv-v", "recolor")
	if err != nil {
		t.Fatalf("DiffLoweredIR recolor: %v", err)
	}
	if recolorRep.IRNoOp || !recolorRep.TransformationRealized || recolorRep.DeltaFalseWAR >= 0 {
		t.Fatalf("expected realized recolor with delta_false_war < 0, got %+v", recolorRep)
	}

	amdChain := `
v_xor_b32 v20, v21, v22
v_add_f32 v1, v2, v3
v_add_f32 v4, v1, v5
v_add_f32 v6, v4, v7
v_add_f32 v8, v6, v9
s_barrier
`
	diagRep, err := c.DiagnoseIR(amdChain, "auto")
	if err != nil {
		t.Fatalf("DiagnoseIR amdgcn auto: %v", err)
	}
	if diagRep.Format != "amdgcn" || diagRep.SyncBarrierCount != 1 {
		t.Fatalf("expected amdgcn with 1 barrier, got %+v", diagRep)
	}
	hasF1, hasF3 := false, false
	for _, opp := range diagRep.ProbeOpportunities {
		if opp == "F1_DEPENDENCE_DEPTH_REDUCTION" {
			hasF1 = true
		}
		if opp == "F3_CRITICAL_CHAIN_FIRST" {
			hasF3 = true
		}
	}
	if !hasF1 || !hasF3 {
		t.Fatalf("expected F1 and F3 opportunities, got %+v", diagRep.ProbeOpportunities)
	}

	ctrlMaca := `
// xcore1500 dlink-asm
maca info : Used 224 MTregisters, 40 STregisters, 64 KiB WSM, 32 bytes spill stores, 32 bytes spill loads
.text
  __builtin_mxc_load_global_async128(dst0, src0)
  __builtin_mxc_arrive_gvmcnt(0)
  __builtin_mxc_mma_16x16x16bf16(mt[0:3], mt[4:7], mt[8:11])
`
	candMaca := `
// xcore1500 dlink-asm
maca info : Used 128 MTregisters, 36 STregisters, 32 KiB WSM, 0 bytes spill stores, 0 bytes spill loads
.text
  __builtin_mxc_load_global_async128(dst0, src0)
  __builtin_mxc_byte_perm(mt12, mt13, st0)
  __builtin_mxc_mma_16x16x16bf16(mt[0:3], mt[4:7], mt[8:11])
  __builtin_mxc_mma_16x16x16bf16(mt[16:19], mt[20:23], mt[24:27])
  __builtin_mxc_arrive_gvmcnt(0)
`
	macaDiff, err := c.DiffLoweredIR(ctrlMaca, candMaca, "maca_asm", "pipeline")
	if err != nil {
		t.Fatalf("DiffLoweredIR maca_asm: %v", err)
	}
	if macaDiff.Format != "maca_asm" || macaDiff.IRNoOp || !macaDiff.TransformationRealized {
		t.Fatalf("unexpected maca_asm diff: %+v", macaDiff)
	}
	if macaDiff.DeltaMTRegs == nil || *macaDiff.DeltaMTRegs != -96 {
		t.Fatalf("expected delta_mtregs=-96, got %+v", macaDiff.DeltaMTRegs)
	}
	if macaDiff.DeltaMMACount == nil || *macaDiff.DeltaMMACount != 1 {
		t.Fatalf("expected delta_mma_count=1, got %+v", macaDiff.DeltaMMACount)
	}
	if macaDiff.DeltaSpillBytes == nil || *macaDiff.DeltaSpillBytes != -64 {
		t.Fatalf("expected delta_spill_bytes=-64, got %+v", macaDiff.DeltaSpillBytes)
	}
	if macaDiff.Control.MinGvmcntWaitDistance == nil || *macaDiff.Control.MinGvmcntWaitDistance != 1 {
		t.Fatalf("expected control min wait distance 1, got %+v", macaDiff.Control.MinGvmcntWaitDistance)
	}

	optInPol := &PreflightPolicy{
		Language:                "python",
		TargetBackend:           "maca",
		AllowNativeCPPExtension: true,
		BannedDottedAttrs:       []string{"torch.utils.cpp_extension.load_inline"},
	}
	inlineSrc := `
from torch.utils.cpp_extension import load_inline
cuda_src = """
__global__ void k(float* out, const float* in) { out[threadIdx.x] = in[threadIdx.x]; }
"""
mod = load_inline(name="k_ext", cpp_sources="", cuda_sources=cuda_src, extra_cuda_cflags=["-O3", "-Rpass-analysis=kernel-resource-usage"])
`
	if rep, err := c.LintKernel(inlineSrc, optInPol); err != nil || !rep.Passed {
		t.Fatalf("expected opted-in inline C++ kernel to pass, err=%v rep=%+v", err, rep)
	}
}
