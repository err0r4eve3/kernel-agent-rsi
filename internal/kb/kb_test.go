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
		{"mtreg streg shared_memeory_occupancy STALL_001", "maca-xcore-occupancy-and-stalls"},
		{"TRAP_06 mcMalloc interleave4 block_m=8", "maca-porting-traps-and-dsl"},
		{"half128_skip k_scale butterfly-shuffle H_idx", "zoo-sparse-attention-dsa"},
		{"656B empty-split lse=-inf swizzle", "flash-mla-split-kv-lse"},
		{"ETAP symmetric 16x16 MACA disable", "flash-mla-etap-and-anti-cheat"},
		{"TRAP_09 swizzle_bytes KP26 FlagTree", "maca-porting-traps-and-dsl"},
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

func TestDiscoverDir(t *testing.T) {
	tmp := t.TempDir()
	if r, err := filepath.EvalSymlinks(tmp); err == nil {
		tmp = r
	}
	mkdir := func(rel string) string {
		p := filepath.Join(tmp, rel)
		if err := os.MkdirAll(p, 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}
	mkfile := func(rel string) string {
		p := filepath.Join(tmp, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("bin"), 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}

	emptyCwd := mkdir("empty")
	cwdWithKB := mkdir("repo")
	cwdKB := mkdir("repo/kb")
	envKB := mkdir("env-kb")
	customExplicit := filepath.Join(tmp, "does-not-exist-custom")

	// 1. Explicit non-"kb" path is returned verbatim even if missing.
	if got := discoverDirFrom(customExplicit, envKB, cwdWithKB, ""); got != customExplicit {
		t.Fatalf("explicit custom: got %q, want %q", got, customExplicit)
	}
	// 2. Explicit "kb" prefers existing ./kb in cwd.
	if got := discoverDirFrom("kb", envKB, cwdWithKB, ""); got != "kb" {
		t.Fatalf("explicit kb with cwd/kb: got %q, want %q", got, "kb")
	}
	// 3. KARSI_KB_DIR beats cwd/kb when explicit is empty.
	if got := discoverDirFrom("", envKB, cwdWithKB, ""); got != envKB {
		t.Fatalf("env dir: got %q, want %q", got, envKB)
	}
	// 4. cwd/kb is used when explicit and env are empty.
	if got := discoverDirFrom("", "", cwdWithKB, ""); got != cwdKB {
		t.Fatalf("cwd/kb: got %q, want %q", got, cwdKB)
	}
	// 5. <exeDir>/kb.
	exeSame := mkfile("same/kernel-agent-rsi")
	sameKB := mkdir("same/kb")
	if got := discoverDirFrom("", "", emptyCwd, exeSame); got != sameKB {
		t.Fatalf("exeDir/kb: got %q, want %q", got, sameKB)
	}
	// 6. <exeDir>/../kb including invocation via symlink.
	exeParent := mkfile("bundle/bin/kernel-agent-rsi")
	parentKB := mkdir("bundle/kb")
	symDir := mkdir("localbin")
	symPath := filepath.Join(symDir, "kernel-agent-rsi")
	if err := os.Symlink(exeParent, symPath); err != nil {
		t.Fatal(err)
	}
	if got := discoverDirFrom("", "", emptyCwd, symPath); got != parentKB {
		t.Fatalf("symlink exeDir/../kb: got %q, want %q", got, parentKB)
	}
	// 7. <exeDir>/../share/kernel-agent-rsi/kb.
	exeShare := mkfile("prefix/bin/kernel-agent-rsi")
	shareKB := mkdir("prefix/share/kernel-agent-rsi/kb")
	if got := discoverDirFrom("", "", emptyCwd, exeShare); got != shareKB {
		t.Fatalf("exeDir/../share/kernel-agent-rsi/kb: got %q, want %q", got, shareKB)
	}
	// 8. Fallback to "kb" when nothing exists.
	exeAlone := mkfile("alone/kernel-agent-rsi")
	if got := discoverDirFrom("", "", emptyCwd, exeAlone); got != "kb" {
		t.Fatalf("fallback: got %q, want %q", got, "kb")
	}
}

func TestLoadSkipsSymlinks(t *testing.T) {
	dir := t.TempDir()
	outside := t.TempDir()
	ext := filepath.Join(outside, "ext.md")
	if err := os.WriteFile(ext, []byte("---\nid: ext\ntitle: External\n---\nExternal card.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "local.md"), []byte("---\nid: local\ntitle: Local\n---\nLocal card.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(ext, filepath.Join(dir, "link.md")); err != nil {
		t.Fatal(err)
	}
	st, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	for _, c := range st.List() {
		if c.ID == "ext" {
			t.Fatalf("expected symlink card to be skipped, found %+v", c)
		}
	}
}

func TestSearchWithOptionsFiltersExcludedBackendAndExtractsRelevantLines(t *testing.T) {
	kbDir := filepath.Join("..", "..", "kb")
	st, err := Load(kbDir)
	if err != nil {
		t.Fatalf("Load(%s) failed: %v", kbDir, err)
	}
	checks := []struct {
		query string
		want  string
	}{
		{"causal_conv1d initial_state depthwise triton", "initial_state"},
		{"moe_topk_gating_softmax expert_groups topk triton", "expert_groups"},
		{"mla_decode_attention kv_lora_rank split-kv triton", "BLOCK_H=16"},
	}
	for _, tc := range checks {
		hits := st.SearchWithOptions(tc.query, SearchOptions{
			Limit:           4,
			MaxSnippetRunes: 1600,
			ExcludeBackends: []string{"maca"},
			PreferBackends:  []string{"triton", "rocm", "generic"},
		})
		if len(hits) == 0 {
			t.Fatalf("query %q returned no hits", tc.query)
		}
		foundWant := false
		for _, h := range hits {
			if h.Backend == "maca" {
				t.Fatalf("query %q returned excluded maca card %q", tc.query, h.ID)
			}
			if len(h.Snippet) > 0 && containsFold(h.Snippet, tc.want) {
				foundWant = true
			}
		}
		if !foundWant {
			t.Fatalf("query %q expected %q in returned snippets, got %+v", tc.query, tc.want, hits)
		}
	}
}

func containsFold(s, sub string) bool {
	return len(sub) == 0 || len(s) >= len(sub) && func() bool {
		for i := 0; i+len(sub) <= len(s); i++ {
			match := true
			for j := 0; j < len(sub); j++ {
				a, b := s[i+j], sub[j]
				if a >= 'A' && a <= 'Z' {
					a += 'a' - 'A'
				}
				if b >= 'A' && b <= 'Z' {
					b += 'a' - 'A'
				}
				if a != b {
					match = false
					break
				}
			}
			if match {
				return true
			}
		}
		return false
	}()
}
