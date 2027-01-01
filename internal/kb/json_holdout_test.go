package kb

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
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

// A flat card can carry a structured part. Without its scope it would reach every chip.
func TestAFlatCardWithAStructuredPartKeepsItsScope(t *testing.T) {
	t.Parallel()
	const scope = `"content":"Body text.","arch":["gfx1100"],"when_narrow":"one wave","wave_mode":"wave32","failure_category":"spill","toolchain":"rocm-6"`
	for name, part := range map[string]string{
		"object": `"provenance":{"source_ref":"docs/x.md","derived_from":["mla"]}`, "text": `"provenance":"docs/x.md"`, "payload text": `"payload":"note"`,
	} {
		c, ok := parseJSONCard("card.json", []byte(`{`+scope+`,`+part+`}`))
		if !ok || c.ID != "card" || !slices.Equal(c.Arch, []string{"gfx1100"}) || c.WhenNarrow != "one wave" || c.WaveMode != "wave32" ||
			c.FailureCategory != "spill" || c.Toolchain != "rocm-6" || !strings.Contains(c.Content, "Body text.") {
			t.Errorf("%s: loaded=%v, card = %+v", name, ok, c)
		}
		if name == "object" && !slices.Equal(c.DerivedFrom, []string{"mla"}) {
			t.Errorf("derived from = %v", c.DerivedFrom)
		}
	}
	if c, ok := parseJSONCard("card.json", []byte(`{"content":"Body text.","applies_to":{"arch":"gfx1100"}}`)); ok {
		t.Errorf("a card whose scope cannot be read was loaded for every chip: %+v", c)
	}
}

// A structured card can also carry a content text. Its scope must still reach the search.
func TestAStructuredCardWithContentKeepsItsScope(t *testing.T) {
	t.Parallel()
	c, ok := parseJSONCard("card.json", []byte(`{"wiki_id":"w1","index_summary":"Use one wave.",
		"applies_to":{"arch":["gfx1100"],"wave_mode":"wave32"},"content":"Body text.","payload":{"failure_category":"spill"}}`))
	if !ok || c.ID != "w1" || len(c.Arch) != 1 || c.Arch[0] != "gfx1100" || c.WaveMode != "wave32" || c.FailureCategory != "spill" {
		t.Errorf("structured card lost its scope: %+v", c)
	}
	if !strings.Contains(c.Content, "Body text.") {
		t.Errorf("content = %q", c.Content)
	}
	if flat, ok := parseJSONCard("flat.json", []byte(`{"id":"f1","content":"Body text."}`)); !ok || flat.ID != "f1" || flat.Content != "Body text." {
		t.Errorf("flat card = %+v", flat)
	}
}
