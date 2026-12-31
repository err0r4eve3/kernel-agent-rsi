package tools_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRecallFailsWhenScopeUnavailable(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	dir := t.TempDir()
	mem, err := memory.Open(filepath.Join(dir, "memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()

	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:       "opt-secret-holdout-1",
		Family:   "tiling",
		Verdict:  "GAIN",
		Summary:  "mla_paged_decode split-k tiling speedup +25%",
		Content:  "mla_paged_decode secret answer",
		Metadata: map[string]string{memory.MetaTask: "mla_paged_decode", memory.MetaConfirmed: "true"},
	}); err != nil {
		t.Fatal(err)
	}

	reg := tools.NewBuiltinRegistry(tools.BuiltinConfig{
		Verifier: vc,
		Memory:   mem,
		KBScopeResolver: func(string) (kb.SearchOptions, error) {
			return kb.SearchOptions{}, errors.New("campaigns.db I/O fault")
		},
	})

	res := reg.Dispatch(context.Background(), "recall", json.RawMessage(`{"query":"mla_paged_decode"}`))
	if res.OK {
		t.Fatalf("recall must fail closed when KBScopeResolver fails, got OK result: %s", res.RawJSON)
	}
	if !strings.Contains(res.Error, "campaigns.db I/O fault") {
		t.Fatalf("expected scope error to propagate, got %q", res.Error)
	}

	// Corrupt ratchet_evicted.json must also fail closed via kb.RatchetOnlyOptions.
	rsiDir := store.RSIDir(dir)
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(store.RatchetEvictedPath(rsiDir), []byte("{corrupt-json"), 0o644); err != nil {
		t.Fatal(err)
	}
	regRatchet := tools.NewBuiltinRegistry(tools.BuiltinConfig{
		Verifier: vc,
		Memory:   mem,
		KBScopeResolver: func(string) (kb.SearchOptions, error) {
			return kb.RatchetOnlyOptions(rsiDir)
		},
	})
	resRatchet := regRatchet.Dispatch(context.Background(), "recall", json.RawMessage(`{"query":"mla_paged_decode"}`))
	if resRatchet.OK {
		t.Fatalf("recall must fail closed on corrupt ratchet_evicted.json, got: %s", resRatchet.RawJSON)
	}
	if !strings.Contains(resRatchet.Error, "corrupt") {
		t.Fatalf("expected corrupt ratchet error, got %q", resRatchet.Error)
	}
}

func TestToolRecallAndKBApplyGuardState(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	dir := t.TempDir()
	kbDir := filepath.Join(dir, "kb")
	if err := os.MkdirAll(kbDir, 0o755); err != nil {
		t.Fatal(err)
	}
	guardedCard := `---
id: rocm-attn-spill-ktile
title: ROCm attention high-spill K-tile staging
tags: [rocm, attention, spill, ktile]
backend: rocm
arch: [gfx1100]
card_type: technique-card
when_guard: "backend == 'rocm' && op_class == 'attention' && n_spills >= 256"
boundary_guard: "op_class == 'norm_elem'"
summary: Split K-tile accumulation when attention spills exceed 256 bytes on gfx1100.
---
Split K-tile accumulation when attention spills exceed 256 bytes on gfx1100.
`
	if err := os.WriteFile(filepath.Join(kbDir, "rocm-attn-spill-ktile.md"), []byte(guardedCard), 0o644); err != nil {
		t.Fatal(err)
	}

	memRoot := filepath.Join(dir, "memory")
	mem, err := memory.Open(memRoot, vc)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:      "opt-attn-spill-ep",
		Family:  "ktile",
		Verdict: "GAIN",
		Summary: "Split K-tile accumulation for rocm attention spill reduction",
		Content: "Reduced VGPR spill pressure on gfx1100 attention.",
		Metadata: map[string]string{
			memory.MetaArch:      "gfx1100",
			memory.MetaTask:      "mla_decode",
			memory.MetaConfirmed: "true",
		},
	}); err != nil {
		t.Fatal(err)
	}
	guardedNote := `---
verified: 2026-12-31
arch: gfx1100
when_guard: "backend == 'rocm' && op_class == 'attention' && n_spills >= 256"
boundary_guard: "op_class == 'norm_elem'"
action_key: ktile_split
sources:
  - opt-attn-spill-ep
---

# Family: ktile [arch=gfx1100] (gains=1, fails=0)

## Verified Gains (technique-card)
- [gfx1100] [opt-attn-spill-ep] ` + "`GAIN`" + `: Split K-tile accumulation for rocm attention spill reduction
`
	if err := os.MkdirAll(filepath.Join(memRoot, "notes"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(memRoot, "notes", "attn-spill-note.md"), []byte(guardedNote), 0o644); err != nil {
		t.Fatal(err)
	}
	_ = mem.Close()
	mem, err = memory.Open(memRoot, vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()

	spillsHigh := int64(512)
	attnGuard := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "mla_paged_decode",
		NSpills:    &spillsHigh,
	})
	ropeGuard := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "fused_qkv_rope",
	})

	activeGuard := &attnGuard
	reg := tools.NewBuiltinRegistry(tools.BuiltinConfig{
		Verifier: vc,
		Memory:   mem,
		KBDir:    kbDir,
		ScopeResolver: func(string) (tools.CampaignScope, error) {
			return tools.CampaignScope{
				ArchSpec: &verify.ArchSpec{Name: "gfx1100"},
				KBDir:    kbDir,
			}, nil
		},
		KBScopeResolver: func(string) (kb.SearchOptions, error) {
			return kb.SearchOptions{
				RequireArch: "gfx1100",
				GuardState:  activeGuard,
			}, nil
		},
	})

	// Under high-spill attention state, recall (search + note read) and kb_search return the guarded items.
	recAttn := reg.Dispatch(context.Background(), "recall", json.RawMessage(`{"query":"ktile spill attention"}`))
	if !recAttn.OK || !strings.Contains(recAttn.RawJSON, "attn-spill-note") {
		t.Fatalf("expected recall to include guarded note on attention+spill state, got: %s (err=%s)", recAttn.RawJSON, recAttn.Error)
	}
	readAttn := reg.Dispatch(context.Background(), "recall", json.RawMessage(`{"id":"note:attn-spill-note"}`))
	if !readAttn.OK || !strings.Contains(readAttn.RawJSON, "Split K-tile accumulation") {
		t.Fatalf("expected recall(id=note:attn-spill-note) to succeed on attention+spill state, got: %s (err=%s)", readAttn.RawJSON, readAttn.Error)
	}
	kbAttn := reg.Dispatch(context.Background(), "kb_search", json.RawMessage(`{"query":"ktile spill attention"}`))
	if !kbAttn.OK || !strings.Contains(kbAttn.RawJSON, "rocm-attn-spill-ktile") {
		t.Fatalf("expected kb_search to include guarded card on attention+spill state, got: %s", kbAttn.RawJSON)
	}

	// Switch active GuardState to norm_elem (fused_qkv_rope): boundary_guard refutes both KB card and L1 note.
	activeGuard = &ropeGuard
	recRope := reg.Dispatch(context.Background(), "recall", json.RawMessage(`{"query":"ktile spill attention"}`))
	if !recRope.OK || strings.Contains(recRope.RawJSON, "attn-spill-note") {
		t.Fatalf("expected recall to filter out refuted note on norm_elem state, got: %s", recRope.RawJSON)
	}
	readRope := reg.Dispatch(context.Background(), "recall", json.RawMessage(`{"id":"note:attn-spill-note"}`))
	if readRope.OK {
		t.Fatalf("expected recall(id=note:attn-spill-note) to fail closed when refuted on norm_elem state, got: %s", readRope.RawJSON)
	}
	kbRope := reg.Dispatch(context.Background(), "kb_search", json.RawMessage(`{"query":"ktile spill attention"}`))
	if !kbRope.OK || strings.Contains(kbRope.RawJSON, "rocm-attn-spill-ktile") {
		t.Fatalf("expected kb_search to filter out refuted card on norm_elem state, got: %s", kbRope.RawJSON)
	}
}

// Without the campaign ID a gain from an ad-hoc screen has no confirmed=false mark, and Dream takes it as confirmed.
func TestScopeTiesAdHocScreenToItsCampaign(t *testing.T) {
	t.Parallel()
	cfg := funnel.ScreenConfig{}
	tools.CampaignScope{CampaignID: "c1"}.ApplyToScreenConfig(&cfg)
	if cfg.CampaignID != "c1" || cfg.Confirmed {
		t.Fatalf("campaign=%q confirmed=%v; want c1 and not confirmed", cfg.CampaignID, cfg.Confirmed)
	}
}
