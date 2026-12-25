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
}
