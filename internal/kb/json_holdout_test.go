package kb

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestJSONCardDerivedFromHoldout(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	cardJSON := `{
  "store": "gpu_wiki",
  "wiki_id": "karsi::test.gfx1100.split-k-vs-split-d",
  "source": "kernel_wiki",
  "schema_version": "karsi-kb-card/v1",
  "type": "technique-card",
  "status": "validated",
  "derived_from": ["dsa_sparse_attention"],
  "applies_to": {
    "vendor": "amd",
    "arch": ["gfx1100"],
    "wave_mode": "wave32",
    "dsl": ["triton"],
    "operators": ["attention", "sparse_attention"]
  },
  "index_summary": "Prefer Split-K over Split-D on gfx1100 sparse attention to avoid redundant KV gathers.",
  "payload": {
    "mechanism": "Splitting output D across CTAs duplicates KV loads.",
    "procedure_or_alternative": "Split K into 4-8 slices with a small merge kernel."
  }
}`
	if err := os.WriteFile(filepath.Join(dir, "test-card.json"), []byte(cardJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	st, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(st.SameTaskCards("dsa_sparse_attention"), "karsi::test.gfx1100.split-k-vs-split-d") {
		t.Fatalf("expected JSON card derived_from dsa_sparse_attention in SameTaskCards")
	}
	// Hidden when HoldoutTask matches derived_from
	held := st.SearchWithOptions("Split-K attention", SearchOptions{
		RequireArch: "gfx1100",
		HoldoutTask: "dsa_sparse_attention",
		Limit:       10,
	})
	if len(held) != 0 {
		t.Fatalf("expected JSON card hidden on same-task holdout, got %+v", held)
	}
	// Visible for a different operator (cross-operator transfer)
	cross := st.SearchWithOptions("Split-K attention", SearchOptions{
		RequireArch: "gfx1100",
		HoldoutTask: "chunk_delta_rule_output",
		Limit:       10,
	})
	if len(cross) != 1 || cross[0].ID != "karsi::test.gfx1100.split-k-vs-split-d" {
		t.Fatalf("expected JSON card visible for cross-operator query, got %+v", cross)
	}
}
