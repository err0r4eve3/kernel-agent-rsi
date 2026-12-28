package kb

import (
	"slices"
	"testing"
)

func TestSameTaskCardsAreFoundAndHeldOut(t *testing.T) {
	st, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	for control, want := range map[string]string{
		"/problems/dsa_sparse_attention/baseline.py": "zoo-sparse-attention-dsa",
		"/data/chunk_delta_rule_output/reference.py": "karsi::generic.triton.deltanet-chunked-vsliced-recurrence",
		"/kernels/dsa_sparse_attention.py":           "karsi::maca.c600.dsa.64lane-sparse-attention",
	} {
		task := TaskName(control)
		ids := st.SameTaskCards(task)
		if !slices.Contains(ids, want) {
			t.Fatalf("task %q: cards %v lack %s", task, ids, want)
		}
		hold := map[string]bool{}
		for _, id := range ids {
			hold[id] = true
		}
		for _, h := range st.SelectLayeredEcosystemCards("gfx1100", control, "sparse_indices g_diff", SearchOptions{HoldoutCardIDs: hold}) {
			if hold[h.ID] {
				t.Errorf("task %q: recommended the held-out card %s", task, h.ID)
			}
		}
		for _, h := range st.SearchWithOptions(task+" dsa deltanet sparse attention", SearchOptions{Limit: 50, HoldoutCardIDs: hold}) {
			if hold[h.ID] {
				t.Errorf("task %q: search returned the held-out card %s", task, h.ID)
			}
		}
	}
	if ids := st.SameTaskCards("sparse"); slices.Contains(ids, "no-such-card") || len(st.SameTaskCards("")) != 0 {
		t.Fatalf("unexpected cards %v", ids)
	}
}
