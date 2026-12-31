package kb

import (
	"slices"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestSameTaskCardsAreFoundAndHeldOut(t *testing.T) {
	t.Parallel()
	st := loadSharedRepoKB(t)
	for control, want := range map[string]string{
		"/problems/dsa_sparse_attention/baseline.py": "zoo-sparse-attention-dsa",
		"/data/chunk_delta_rule_output/reference.py": "karsi::generic.triton.deltanet-chunked-vsliced-recurrence",
		"/kernels/dsa_sparse_attention.py":           "karsi::maca.c600.dsa.64lane-sparse-attention",
	} {
		task := verify.CanonicalTaskName(control)
		ids := st.SameTaskCards(task)
		if !slices.Contains(ids, want) {
			t.Fatalf("task %q: cards %v lack %s", task, ids, want)
		}
		for _, h := range st.SelectLayeredEcosystemCards("gfx1100", control, "sparse_indices g_diff", SearchOptions{HoldoutTask: task}) {
			if slices.Contains(ids, h.ID) {
				t.Errorf("task %q: recommended the held-out card %s", task, h.ID)
			}
		}
		for _, h := range st.SearchWithOptions(task+" dsa deltanet sparse attention", SearchOptions{Limit: 50, HoldoutTask: task}) {
			if slices.Contains(ids, h.ID) {
				t.Errorf("task %q: search returned the held-out card %s", task, h.ID)
			}
		}
	}
	for _, task := range []string{"dsa", "dsa-sparse-attention", "DSA Sparse_Attention"} {
		if ids := st.SameTaskCards(task); !slices.Contains(ids, "zoo-sparse-attention-dsa") {
			t.Errorf("task %q: cards %v lack the DSA card", task, ids)
		}
	}
	for _, task := range []string{"", "k1", "_-_", "baseline", "reference"} {
		if ids := st.SameTaskCards(task); UsableTaskName(task) || len(ids) != 0 {
			t.Errorf("task %q names no operator, but got %v", task, ids)
		}
	}
	if AboutTask("dsa")(Card{Title: "dsab", Tags: []string{"x_dsa"}}) {
		t.Error("a part of a word is not the operator")
	}
}
