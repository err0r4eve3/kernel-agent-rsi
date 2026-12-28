package kb

import (
	"slices"
	"testing"
)

// Every operator derived_from on the Jiebang-migrated RDNA3 fine-grained cards must recall on gfx1100,
// stay hidden on foreign architectures (sm_90), and hide under same-task holdout.
func TestJiebangVerifiedRDNA3CardsIsolation(t *testing.T) {
	store, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	cards := map[string]struct {
		tasks []string
		query string
	}{
		"rdna3-nsa-sparse-attention-techniques": {
			tasks: []string{"native_sparse_attention", "nsa_selection_attention"},
			query: "NSA block sparse attention branchless clamp REDMAX pair coalescing",
		},
		"rdna3-algebraic-ce-and-topp-sampling": {
			tasks: []string{"label_smoothing_cross_entropy", "topp_renorm_probs"},
			query: "label smoothing cross entropy algebraic logsumexp Top-P bitwise threshold",
		},
		"rdna3-prefix-scan-and-stream-compaction": {
			tasks: []string{"rowwise_cumsum", "unpad_sequence"},
			query: "row-wise cumsum prefix scan deterministic unpad stream compaction",
		},
		"rdna3-indexed-copy-and-symmetric-gemm": {
			tasks: []string{"index_first_axis", "index_put_first_axis", "syrk_gemm"},
			query: "first axis gather SGPR odd stride alignment packed triangular SYRK mirror",
		},
	}

	for cardID, spec := range cards {
		for _, task := range spec.tasks {
			t.Run(cardID+"/"+task, func(t *testing.T) {
				if !slices.Contains(store.SameTaskCards(task), cardID) {
					t.Fatalf("%s missing from SameTaskCards(%q)", cardID, task)
				}
				for _, tc := range []struct {
					arch, holdout string
					want          bool
				}{
					{"gfx1100", "", true},
					{"gfx1100", "unrelated_operator", true},
					{"gfx1100", task, false},
					{"sm_90", "", false},
				} {
					hits := store.SearchWithOptions(spec.query, SearchOptions{
						RequireArch: tc.arch,
						HoldoutTask: tc.holdout,
						Limit:       len(store.Cards),
					})
					found := slices.ContainsFunc(hits, func(h SearchHit) bool { return h.ID == cardID })
					if found != tc.want {
						t.Errorf("%s arch=%s holdout=%q found=%v, want %v", cardID, tc.arch, tc.holdout, found, tc.want)
					}
				}
			})
		}
	}
}
