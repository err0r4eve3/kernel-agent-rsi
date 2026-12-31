package verify

import (
	"fmt"
	"math/rand/v2"
	"reflect"
	"testing"
)

func TestGuardGoRustIPCParityAndPropertyInvariants(t *testing.T) {
	t.Parallel()
	c, err := NewClient("")
	if err != nil {
		t.Fatalf("karsi-verify binary not available: %v", err)
	}
	defer c.Close()

	rng := rand.New(rand.NewPCG(20261231, 42))
	arches := []string{"gfx1100", "sm_80", "sm_89", "xcore1020", "xcore1500"}
	opClasses := []string{"attention", "gemm_moe", "norm_elem", "conv_stencil", "scan_recurrence", "quant", "routing_topk"}
	backends := []string{"cuda", "rocm", "maca"}
	constKeys := []string{"const.block_k", "const.num_stages", "const.delta"}

	genAtom := func() string {
		switch rng.IntN(11) {
		case 0:
			return fmt.Sprintf("arch == '%s'", arches[rng.IntN(len(arches))])
		case 1:
			a1 := opClasses[rng.IntN(len(opClasses))]
			a2 := opClasses[rng.IntN(len(opClasses))]
			return fmt.Sprintf("op_class in ['%s', '%s']", a1, a2)
		case 2:
			return fmt.Sprintf("n_spills >= %d", rng.IntN(6)*128)
		case 3:
			return fmt.Sprintf("lds_bytes <= %d", (1+rng.IntN(4))*16384)
		case 4:
			return fmt.Sprintf("backend == '%s'", backends[rng.IntN(len(backends))])
		case 5:
			return fmt.Sprintf("wave_width != %d", []int{32, 64}[rng.IntN(2)])
		case 6:
			return fmt.Sprintf("n_spills > %d", rng.IntN(5)*128)
		case 7:
			return fmt.Sprintf("lds_bytes < %d", (1+rng.IntN(4))*16384)
		case 8:
			a1 := opClasses[rng.IntN(len(opClasses))]
			a2 := opClasses[rng.IntN(len(opClasses))]
			return fmt.Sprintf("op_class not in ['%s', '%s']", a1, a2)
		case 9:
			ck := constKeys[rng.IntN(len(constKeys))]
			if rng.IntN(2) == 0 {
				return fmt.Sprintf("%s not in [-16, 32, 64]", ck)
			}
			return fmt.Sprintf("%s in [16, 32, 64, 128]", ck)
		default:
			ck := constKeys[rng.IntN(len(constKeys))]
			v := int64(rng.IntN(5)*32 - 32)
			op := []string{"==", "!=", ">", ">=", "<", "<="}[rng.IntN(6)]
			return fmt.Sprintf("%s %s %d", ck, op, v)
		}
	}

	genFormula := func() string {
		switch rng.IntN(5) {
		case 0:
			return ""
		case 1:
			return genAtom()
		case 2:
			return fmt.Sprintf("(%s) && (%s)", genAtom(), genAtom())
		case 3:
			return fmt.Sprintf("(%s) || !(%s)", genAtom(), genAtom())
		default:
			return fmt.Sprintf("(%s || %s) && %s", genAtom(), genAtom(), genAtom())
		}
	}

	for trial := range 160 {
		wg := genFormula()
		bg := ""
		if rng.IntN(2) == 0 {
			bg = genAtom()
		}
		st := GuardState{
			Ints: map[string]int64{},
			Strs: map[string]string{},
		}
		if rng.IntN(3) > 0 {
			st.Strs["arch"] = arches[rng.IntN(len(arches))]
		}
		if rng.IntN(3) > 0 {
			st.Strs["op_class"] = opClasses[rng.IntN(len(opClasses))]
		}
		if rng.IntN(3) > 0 {
			st.Strs["backend"] = backends[rng.IntN(len(backends))]
		}
		if rng.IntN(3) > 0 {
			st.Ints["n_spills"] = int64(rng.IntN(8) * 128)
		}
		if rng.IntN(3) > 0 {
			st.Ints["lds_bytes"] = int64(rng.IntN(5) * 16384)
		}
		if rng.IntN(3) > 0 {
			st.Ints[constKeys[rng.IntN(len(constKeys))]] = int64(rng.IntN(5)*32 - 32)
		}
		if len(st.Ints) == 0 {
			st.Ints = nil
		}
		if len(st.Strs) == 0 {
			st.Strs = nil
		}

		req := GuardEvalRequest{WhenGuard: wg, BoundaryGuard: bg, State: st}
		gotGo, errGo := EvalGuardLocal(req)
		gotRS, errRS := c.EvalGuard(req)
		if (errGo != nil) != (errRS != nil) {
			t.Fatalf("trial %d error mismatch for %+v: go=%v rust=%v", trial, req, errGo, errRS)
		}
		if errGo == nil && !reflect.DeepEqual(gotGo, gotRS) {
			t.Fatalf("trial %d EvalGuard mismatch for %+v:\ngo  =%+v\nrust=%+v", trial, req, gotGo, gotRS)
		}
	}

	// Conflict and vacuity parity check.
	items := []GuardedActionItem{
		{
			ID:            "spill-dynamic",
			WhenGuard:     "backend == 'rocm' && n_spills >= 256",
			BoundaryGuard: "op_class == 'norm_elem'",
			ActionKey:     "ktile_loop",
			Polarity:      "positive",
		},
		{
			ID:        "spill-static-conflict",
			WhenGuard: "arch == 'gfx1100' && backend == 'rocm' && n_spills >= 512 && op_class == 'attention'",
			ActionKey: "ktile_loop",
			Polarity:  "negative",
		},
		{
			ID:            "vacuous-item",
			WhenGuard:     "n_spills >= 512",
			BoundaryGuard: "n_spills >= 256",
			ActionKey:     "lds_pad",
			Polarity:      "positive",
		},
	}
	repGo, err := CheckGuardConflictsLocal(items)
	if err != nil {
		t.Fatalf("CheckGuardConflictsLocal: %v", err)
	}
	repRS, err := c.CheckGuardConflicts(items)
	if err != nil {
		t.Fatalf("Client.CheckGuardConflicts: %v", err)
	}
	if !reflect.DeepEqual(repGo, repRS) {
		t.Fatalf("CheckGuardConflicts parity mismatch:\ngo  =%+v\nrust=%+v", repGo, repRS)
	}
	if repGo.Passed || len(repGo.VacuousIDs) != 1 || repGo.VacuousIDs[0] != "vacuous-item" || len(repGo.Conflicts) != 1 {
		t.Fatalf("unexpected conflict report: %+v", repGo)
	}

	// Explicit Go<->Rust limit parity checks: max expression bytes (2048), AST depth (24), and DNF cubes (256).
	var overBytes string
	for len(overBytes) <= guardMaxExprBytes {
		if overBytes != "" {
			overBytes += " && "
		}
		overBytes += "const.block_k >= 16"
	}
	deepExpr := "n_spills > 0"
	for range guardMaxASTDepth + 2 {
		deepExpr = "(" + deepExpr + ")"
	}
	dnfClauses := make([]string, 0, 9)
	for i := range 9 {
		dnfClauses = append(dnfClauses, fmt.Sprintf("(const.k%d == 1 || const.k%d == 2)", i, i))
	}
	cubeOverflowExpr := ""
	for i, cl := range dnfClauses {
		if i > 0 {
			cubeOverflowExpr += " && "
		}
		cubeOverflowExpr += cl
	}
	for name, expr := range map[string]string{
		"max_expr_bytes": overBytes,
		"max_ast_depth":  deepExpr,
		"max_dnf_cubes":  cubeOverflowExpr,
	} {
		req := GuardEvalRequest{WhenGuard: expr}
		_, errGo := EvalGuardLocal(req)
		_, errRS := c.EvalGuard(req)
		if errGo == nil || errRS == nil {
			t.Fatalf("%s must fail closed in both Go and Rust, got go=%v rust=%v", name, errGo, errRS)
		}
	}
}

func TestProjectGuardStateSeparatesAttentionFromElementwise(t *testing.T) {
	t.Parallel()
	spills := int64(2500)
	attn := ProjectGuardState(GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "mla_paged_decode",
		Source:     "def run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale): pass",
		NSpills:    &spills,
		Constants:  map[string]string{"BLOCK_K": "64"},
	})
	if attn.Strs["op_class"] != "attention" || attn.Strs["backend"] != "rocm" || attn.Ints["wave_width"] != 32 || attn.Ints["const.block_k"] != 64 {
		t.Fatalf("unexpected attention projection: %+v", attn)
	}
	rope := ProjectGuardState(GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "fused_qkv_rope",
		Source:     "def run(qkv, cos, sin): pass",
	})
	if rope.Strs["op_class"] != "norm_elem" {
		t.Fatalf("expected fused_qkv_rope -> norm_elem, got %+v", rope)
	}

	reqAttn := GuardEvalRequest{
		WhenGuard:     "backend == 'rocm' && op_class in ['attention', 'gemm_moe'] && n_spills >= 256",
		BoundaryGuard: "op_class == 'norm_elem'",
		State:         attn,
	}
	resAttn, err := EvalGuardLocal(reqAttn)
	if err != nil || resAttn.Disposition != GuardEntailed {
		t.Fatalf("expected entailed on high-spill attention, got %+v err=%v", resAttn, err)
	}
	resRope, err := EvalGuardLocal(GuardEvalRequest{
		WhenGuard:     reqAttn.WhenGuard,
		BoundaryGuard: reqAttn.BoundaryGuard,
		State:         rope,
	})
	if err != nil || resRope.Disposition != GuardRefuted {
		t.Fatalf("expected refuted on fused_qkv_rope (prevent negative transfer), got %+v err=%v", resRope, err)
	}
}

// Only a name that states the operator sets its class. A guard hides cards on the class, so a word in the source or a
// name that says nothing leaves it unknown.
func TestOperatorNameDecidesItsClass(t *testing.T) {
	t.Parallel()
	for _, c := range []struct{ task, source, want string }{
		{"bf16_gemm.py", "# tile layout taken from the attention kernel", "gemm_moe"},
		{"softfp8_gemm_moe.cu", "topk = router(quant)", "gemm_moe"},
		{"deltanet_bwd_maca.py", "def linear_attention_step(): pass", "scan_recurrence"},
		{"/data/mla_paged_decode/control.py", "tl.dot(a, b)", "attention"},
		{"b1-new.py", "def run(q_nope, ckv_cache): pass", ""},
		{"/data/attention-host/run1/control.py", "", ""},
		{"", "tl.dot(a, b)", ""},
	} {
		st := ProjectGuardState(GuardProjectionInput{TaskOrPath: c.task, Source: c.source})
		if got := st.Strs["op_class"]; got != c.want {
			t.Errorf("op_class of %q with source %q = %q, want %q", c.task, c.source, got, c.want)
		}
		res, err := EvalGuardLocal(GuardEvalRequest{WhenGuard: "op_class == 'attention'", State: st})
		if hidden := res.Disposition == GuardRefuted; err != nil || hidden != (c.want != "" && c.want != "attention") {
			t.Errorf("attention card for %q: %+v err=%v", c.task, res, err)
		}
	}
}
