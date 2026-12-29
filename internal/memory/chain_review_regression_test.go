package memory

import (
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRecallSourceExcerptsFilterEvictedAndHoldoutSources(t *testing.T) {
	st := openTestMemoryStore(t)
	if _, err := st.AppendEpisode(EpisodeInput{
		ID:       "ep-ok",
		Family:   "tiling",
		Verdict:  "GAIN",
		Summary:  "safe gfx1100 lesson",
		Metadata: map[string]string{MetaArch: "gfx1100", MetaTask: "other_op"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := st.AppendEpisode(EpisodeInput{
		ID:       "ep-evict",
		Family:   "tiling",
		Verdict:  "FAIL",
		Summary:  "evicted secret lesson",
		Metadata: map[string]string{MetaArch: "gfx1100", MetaTask: "other_op"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := st.AppendEpisode(EpisodeInput{
		ID:       "ep-parent-holdout",
		Family:   "tiling",
		Verdict:  "FAIL",
		Summary:  "holdout parent lesson",
		Parent:   "/tmp/foo.py",
		Metadata: map[string]string{MetaArch: "gfx1100"},
	}); err != nil {
		t.Fatal(err)
	}
	// 1. A retained note referencing an evicted episode MUST filter that episode out of SourceExcerpts.
	note := "---\nverified: 2026-12-29\narch: gfx1100\nsources:\n  - ep-ok\n  - ep-evict\n---\n\n# Shared Tiling Note\ntiling shared lesson body\n"
	if _, err := st.WriteNote("shared-tiling", note, verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	hits, err := st.RecallWithOptions("tiling shared lesson", RecallOptions{
		Arch:        "gfx1100",
		HoldoutTask: "foo",
		ExcludedIDs: map[string]bool{"ep:ep-evict": true},
		Limit:       5,
	})
	if err != nil {
		t.Fatal(err)
	}
	var noteHit *RecallHit
	for i := range hits {
		if hits[i].Layer == "note" && hits[i].ID == "shared-tiling.md" {
			noteHit = &hits[i]
			break
		}
	}
	if noteHit == nil {
		t.Fatalf("expected shared-tiling note hit, got %+v", hits)
	}
	var seen []string
	for _, ex := range noteHit.SourceExcerpts {
		seen = append(seen, ex.EpisodeID)
	}
	if len(seen) != 1 || seen[0] != "ep-ok" {
		t.Fatalf("expected only ep-ok excerpt after filtering evicted source, got %v", seen)
	}
	// 2. An episode with missing MetaTask but Parent="/tmp/foo.py" MUST be blocked by HoldoutTask="foo"
	//    both directly via IsEpisodeAllowed and when referenced by a note.
	holdNote := "---\nverified: 2026-12-29\narch: gfx1100\nsources:\n  - ep-ok\n  - ep-parent-holdout\n---\n\n# Holdout Note\nholdout secret tiling body\n"
	if _, err := st.WriteNote("holdout-note", holdNote, verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	holdHits, err := st.RecallWithOptions("holdout secret tiling", RecallOptions{
		Arch:        "gfx1100",
		HoldoutTask: "foo",
		Limit:       5,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range holdHits {
		if h.ID == "ep-parent-holdout" || h.ID == "holdout-note" {
			t.Fatalf("expected parent-holdout episode and citing note withheld, got %+v", holdHits)
		}
	}
}
