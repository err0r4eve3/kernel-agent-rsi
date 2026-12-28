package kb

import (
	"slices"
	"testing"
)

// Every common operator on the shared RDNA3 experiment cards must independently trigger holdout isolation.
func TestRDNA3CommonOpsCardIsolation(t *testing.T) {
	store, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	for card, tasks := range map[string][]string{
		"rdna3-streaming-quant-experiments":     {"rms_norm", "silu_and_mul", "per_token_group_quant_fp8", "reshape_and_cache"},
		"rdna3-conv-rope-routing-experiments":   {"causal_conv1d", "fused_qkv_rope", "moe_topk_gating_softmax", "topk_filter"},
		"rdna3-deltanet-paged-attn-experiments": {"gated_delta_rule_update", "paged_attention_decode", "unified_attention"},
		"rdna3-gemm-moe-occupancy-experiments":  {"block_scaled_mm", "fused_moe"},
	} {
		for _, task := range tasks {
			t.Run(task, func(t *testing.T) {
				if !slices.Contains(store.SameTaskCards(task), card) {
					t.Fatalf("%s is missing from the same-task index", card)
				}
				for _, tc := range []struct {
					arch, holdout string
					want          bool
				}{
					{"gfx1100", "", true},
					{"gfx1100", task, false},
					{"sm_90", "", false},
				} {
					hits := store.SearchWithOptions(task, SearchOptions{
						RequireArch: tc.arch, HoldoutTask: tc.holdout, Limit: len(store.Cards),
					})
					found := slices.ContainsFunc(hits, func(hit SearchHit) bool { return hit.ID == card })
					if found != tc.want {
						t.Errorf("%s arch=%s holdout=%q found=%v, want %v", card, tc.arch, tc.holdout, found, tc.want)
					}
				}
			})
		}
	}
}
