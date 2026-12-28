package kb

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The 2026-12-28 audit found kb/curated/NOTICE.md loaded as an arch-less card that ranked #2 for
// unrelated gfx1100 and sm_89 queries, while `lint kb` skipped it.
func TestNoticeIsNotACard(t *testing.T) {
	st, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range st.Cards {
		if strings.EqualFold(filepath.Base(c.Path), "NOTICE.md") {
			t.Fatalf("NOTICE.md loaded as card %q", c.ID)
		}
	}
	for _, q := range []string{"triton rocm gfx1100 config knobs", "gfx1100 wave32 cdna mfma swizzle", "wave64 mask ptx maca softfp8 xcore"} {
		for _, h := range st.SearchWithOptions(q, SearchOptions{Limit: 10}) {
			if strings.EqualFold(h.ID, "NOTICE") {
				t.Errorf("query %q returned NOTICE", q)
			}
		}
	}
}

// Every file the loader reads is a file `lint kb` checks, and the other way round.
func TestLoaderAndLintSeeSameFiles(t *testing.T) {
	var linted int
	if err := filepath.WalkDir("../../kb", func(p string, d fs.DirEntry, err error) error {
		if err == nil && IsCardFile(d) {
			linted++
		}
		return err
	}); err != nil {
		t.Fatal(err)
	}
	st, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	if len(st.Cards) != linted {
		t.Fatalf("loader has %d cards, lint walks %d card files", len(st.Cards), linted)
	}
}

// generic-triton-splitkv-empty-split-lse-mask was written from kb/flash-mla-split-kv-lse.md, which names
// mla_paged_decode. Holding out the source card while serving its rewrite leaked the same answer.
func TestHoldoutFollowsSourceRefs(t *testing.T) {
	st, err := Load("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	const task, src, derived = "mla_paged_decode", "flash-mla-split-kv-lse", "karsi::generic.triton.splitkv-empty-split-lse-mask"
	ids := st.SameTaskCards(task)
	if !slices.Contains(ids, src) || !slices.Contains(ids, derived) {
		t.Fatalf("SameTaskCards(%q) = %v; want both %s and %s", task, ids, src, derived)
	}
	for _, h := range st.SearchWithOptions("split kv lse empty split mask nan", SearchOptions{Limit: 50, HoldoutTask: task}) {
		if h.ID == derived {
			t.Fatalf("derived card %s served under HoldoutTask=%s", derived, task)
		}
	}
	// Another operator still gets the card.
	if !slices.ContainsFunc(st.SearchWithOptions("split kv lse empty split mask nan", SearchOptions{Limit: 50, HoldoutTask: "rms_norm"}), func(h SearchHit) bool { return h.ID == derived }) {
		t.Fatalf("derived card hidden for an unrelated operator")
	}
}

func TestHoldoutLineageIsTransitive(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("root.md", "---\nid: root\n---\n# Root\nLessons from foo_bar_decode campaigns.\n")
	write("mid.md", "---\nid: mid\nsources: [kb/root.md]\n---\n# Mid\nRewritten.\n")
	write("leaf.json", `{"wiki_id":"leaf","index_summary":"leaf","payload":{"mechanism":"x"},"provenance":{"source_ref":"kb/mid.md"}}`)
	write("doc.json", `{"wiki_id":"doc","index_summary":"doc","payload":{"mechanism":"x"},"provenance":{"source_ref":"docs/root.md"}}`)
	write("README.md", "# about this kb, foo_bar_decode\n")
	st, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	got := st.SameTaskCards("foo_bar_decode")
	slices.Sort(got)
	if want := []string{"leaf", "mid", "root"}; !slices.Equal(got, want) {
		t.Fatalf("SameTaskCards = %v, want %v (docs/ refs and README are not cards)", got, want)
	}
}
