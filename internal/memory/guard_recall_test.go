package memory

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestMemoryNoteFormalGuardWriteReadClosureAndRouting(t *testing.T) {
	t.Parallel()
	root := filepath.Join(t.TempDir(), "memory")
	vc, err := verify.NewClient("")
	if err != nil {
		t.Skipf("karsi-verify unavailable: %v", err)
	}
	defer vc.Close()

	st, err := Open(root, vc)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	if _, err := st.AppendEpisode(EpisodeInput{
		ID:       "ep-attn-1",
		Kind:     "experiment",
		Family:   "split_kv",
		Verdict:  "GAIN",
		Summary:  "Split-KV dynamic loop eliminated spills",
		Metadata: map[string]string{MetaArch: "gfx1100", MetaTask: "other_mla_attn", MetaConfirmed: "true"},
	}); err != nil {
		t.Fatal(err)
	}

	attnNote := `---
verified: 2026-12-31
arch: gfx1100
when_guard: "arch == 'gfx1100' && op_class == 'attention' && n_spills >= 256"
boundary_guard: "op_class == 'norm_elem'"
action_key: dynamic_k_loop
sources:
  - ep-attn-1
---

# Family: split_kv [arch=gfx1100] (gains=1, fails=0)

## Verified Gains (technique-card)
- [gfx1100] [ep-attn-1] ` + "`GAIN`" + `: Dynamic K loop eliminated VGPR spills
`
	genericNote := `---
verified: 2026-12-31
arch: gfx1100
sources:
  - ep-attn-1
---

# Family: general [arch=gfx1100] (gains=1, fails=0)

## Verified Gains (technique-card)
- [gfx1100] [ep-attn-1] ` + "`GAIN`" + `: General occupancy check
`
	if err := os.MkdirAll(filepath.Join(root, "notes"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "notes", "attn-spill.md"), []byte(attnNote), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "notes", "aaa-general.md"), []byte(genericNote), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := st.Close(); err != nil {
		t.Fatal(err)
	}

	// Reopen in a fresh Store instance to verify persistence & read-back closure.
	st2, err := Open(root, vc)
	if err != nil {
		t.Fatalf("reopen Open: %v", err)
	}
	defer st2.Close()

	// Refuted state (norm_elem operator fused_qkv_rope): attn-spill.md must be blocked in Recall, Routes, and ReadItem.
	ropeState := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "fused_qkv_rope",
	})
	ropeHits, err := st2.RecallWithOptions("Dynamic K loop spills", RecallOptions{
		Arch:       "gfx1100",
		Limit:      5,
		GuardState: &ropeState,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range ropeHits {
		if h.Layer == "note" && h.ID == "attn-spill.md" {
			t.Fatalf("expected attn-spill.md blocked on norm_elem state, got %+v", ropeHits)
		}
	}
	if _, rerr := st2.ReadItem("note:attn-spill.md", 1, 50, RecallOptions{Arch: "gfx1100", GuardState: &ropeState}); rerr == nil {
		t.Fatalf("expected ReadItem to block refuted note on norm_elem state")
	}

	// Entailed state (attention + n_spills=1024): attn-spill.md must rank #1 in RoutesForScope ahead of aaa-general.md.
	spills := int64(1024)
	attnState := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "mla_paged_decode",
		NSpills:    &spills,
	})
	routes, refs, err := st2.RoutesForScope(RecallOptions{
		Arch:       "gfx1100",
		GuardState: &attnState,
	}, 900)
	if err != nil {
		t.Fatal(err)
	}
	if len(routes) < 2 || !strings.Contains(routes[0], "attn-spill") || refs[0] != "note_idx:attn-spill" {
		t.Fatalf("expected entailed note attn-spill routed first, got routes=%v refs=%v", routes, refs)
	}
}
