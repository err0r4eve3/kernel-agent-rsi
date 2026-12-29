package kb

import (
	"slices"
	"testing"
)

func assertRDNA3CardIsolation(t *testing.T, cardTasks map[string][]string) {
	t.Helper()
	store, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	for card, tasks := range cardTasks {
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

// Every operator on a shared experiment card must independently trigger holdout.
func TestRDNA3ExperimentCardIsolation(t *testing.T) {
	assertRDNA3CardIsolation(t, map[string][]string{
		"rdna3-attention-experiments": {"dsa_sparse_attention", "mla_paged_decode", "mla_decode_attention", "muse_swa_qknorm_gated_decode"},
		"rdna3-rows-experiments":      {"ds_fused_add_rmsnorm_h7168", "dit_adaln_softcap_gate_residual", "moe_align_block_size"},
		"rdna3-fp8-experiments":       {"glm53_prefill_dense"},
	})
}

func TestRDNA3CuratedDistilledCardsIsolation(t *testing.T) {
	store, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		id         string
		sourceTask string
		crossTask  string
		query      string
	}{
		{
			id:         "karsi::amd.gfx1100.triton.dynamic-ktile-vs-static-range-spill",
			sourceTask: "chunk_delta_rule_output",
			crossTask:  "dsa_sparse_attention",
			query:      "triton static_range K-tiling VGPR spill",
		},
		{
			id:         "karsi::amd.gfx1100.triton.splitk-over-splitd-shared-kv",
			sourceTask: "dsa_sparse_attention",
			crossTask:  "chunk_delta_rule_output",
			query:      "Split-K Split-D shared KV attention",
		},
		{
			id:         "karsi::amd.gfx1100.triton.split-seq-online-softmax-merge",
			sourceTask: "muse_swa_qknorm_gated_decode",
			crossTask:  "mla_paged_decode",
			query:      "split decode online softmax combine gating",
		},
	}
	for _, tc := range cases {
		t.Run(tc.sourceTask, func(t *testing.T) {
			if !slices.Contains(store.SameTaskCards(tc.sourceTask), tc.id) {
				t.Fatalf("%s missing from SameTaskCards(%q)", tc.id, tc.sourceTask)
			}
			for _, check := range []struct {
				arch, holdout string
				want          bool
			}{
				{"gfx1100", tc.crossTask, true},
				{"gfx1100", tc.sourceTask, false},
				{"sm_90", tc.crossTask, false},
			} {
				hits := store.SearchWithOptions(tc.query, SearchOptions{
					RequireArch: check.arch, HoldoutTask: check.holdout, Limit: len(store.Cards),
				})
				found := slices.ContainsFunc(hits, func(h SearchHit) bool { return h.ID == tc.id })
				if found != check.want {
					t.Errorf("%s arch=%s holdout=%q found=%v, want %v", tc.id, check.arch, check.holdout, found, check.want)
				}
			}
		})
	}
	for _, id := range []string{"zoo-flash-mla-decode-prefill", "flash-mla-split-kv-lse"} {
		if !slices.Contains(store.SameTaskCards("mla_paged_decode"), id) {
			t.Fatalf("%s missing from SameTaskCards(mla_paged_decode)", id)
		}
		hits := store.SearchWithOptions("mla split kv decode", SearchOptions{
			RequireArch: "gfx1100", HoldoutTask: "mla_paged_decode", Limit: len(store.Cards),
		})
		if slices.ContainsFunc(hits, func(h SearchHit) bool { return h.ID == id }) {
			t.Errorf("%s leaked under HoldoutTask=mla_paged_decode", id)
		}
	}
}
