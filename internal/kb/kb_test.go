package kb

import (
	"os"
	"path/filepath"
	"testing"
)

func TestKBLoadSearchAndList(t *testing.T) {
	dir := t.TempDir()
	_ = os.WriteFile(filepath.Join(dir, "vec4.md"), []byte("---\nid: vec4\ntitle: Vectorized Load\nbackend: cuda\ntags: [memory, coalescing, vec4]\n---\nUse 128-bit float4 coalesced loads to saturate HBM bandwidth.\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "swizzle.json"), []byte(`{"id":"swizzle","title":"Shared Memory Swizzle","tags":["smem","bank-conflict"],"backend":"generic","content":"XOR swizzle shared memory indices to eliminate 32-way bank conflicts."}`), 0o644)

	st, err := Load(dir)
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	if len(st.List()) != 2 {
		t.Fatalf("expected 2 cards, got %d", len(st.List()))
	}
	hits := st.Search("float4 coalesced bandwidth", 3)
	if len(hits) == 0 || hits[0].ID != "vec4" {
		t.Fatalf("expected vec4 first hit, got %+v", hits)
	}
	hits2 := st.Search("bank conflicts swizzle", 3)
	if len(hits2) == 0 || hits2[0].ID != "swizzle" {
		t.Fatalf("expected swizzle first hit, got %+v", hits2)
	}
}

func TestRepoKBCardsLoadAndSearch(t *testing.T) {
	kbDir := filepath.Join("..", "..", "kb")
	st, err := Load(kbDir)
	if err != nil {
		t.Fatalf("Load(%s) failed: %v", kbDir, err)
	}
	cases := []struct {
		query  string
		wantID string
	}{
		{"xcore1500 bsmcnt MACA_SMALL_PAGESIZE_ENABLE", "maca-toolchain-and-arch-tuning"},
		{"csa hca ragged metadata graph capture", "zoo-compressed-sparse-attention-v4"},
		{"fnuz exponent bias dp-attention", "flash-mla-split-kv-lse"},
	}
	for _, tc := range cases {
		hits := st.Search(tc.query, 3)
		if len(hits) == 0 {
			t.Fatalf("query %q returned no hits", tc.query)
		}
		found := false
		for _, h := range hits {
			if h.ID == tc.wantID {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("query %q expected %q in top 3 hits, got %+v", tc.query, tc.wantID, hits)
		}
	}
}
