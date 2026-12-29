package kb

import "testing"

// Every common operator on the shared RDNA3 experiment cards must independently trigger holdout isolation.
func TestRDNA3CommonOpsCardIsolation(t *testing.T) {
	assertRDNA3CardIsolation(t, map[string][]string{
		"rdna3-streaming-quant-experiments":     {"rms_norm", "silu_and_mul", "per_token_group_quant_fp8", "reshape_and_cache"},
		"rdna3-conv-rope-routing-experiments":   {"causal_conv1d", "fused_qkv_rope", "moe_topk_gating_softmax", "topk_filter"},
		"rdna3-deltanet-paged-attn-experiments": {"gated_delta_rule_update", "paged_attention_decode", "unified_attention"},
		"rdna3-gemm-moe-occupancy-experiments":  {"block_scaled_mm", "fused_moe"},
	})
}
