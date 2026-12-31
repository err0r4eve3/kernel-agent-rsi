package kb

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestFormalGuardPredicateVetoEntailmentRescueAndSingleVarAblation(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()

	cards := []struct {
		name string
		body string
	}{
		{
			name: "dynamic-ktile-spill.md",
			body: `---
id: dynamic-ktile-vs-static-range-spill
title: Dynamic K-tile loop eliminates static_range VGPR spills
arch: [gfx1100]
card_type: technique-card
status: validated
verified: 2026-12-31
when_guard: "backend == 'rocm' && op_class in ['attention', 'gemm_moe', 'scan_recurrence'] && n_spills >= 256"
boundary_guard: "op_class == 'norm_elem'"
action_key: ktile_dynamic_loop
---
Replace tl.static_range K unrolling with dynamic range(0, K, BLOCK_K) to collapse VGPR live ranges.`,
		},
		{
			name: "mla-split-kv.md",
			body: `---
id: mla-latent-split-kv
title: Split-KV latent cache tiling for tiling throughput
arch: [gfx1100]
card_type: technique-card
status: validated
verified: 2026-12-31
when_guard: "arch == 'gfx1100' && op_class == 'attention'"
action_key: latent_split_kv
---
Partition shared ckv and kpe across sequence blocks and merge LSE in stage 2 tiling.`,
		},
		{
			name: "stream-cg-modifier.json",
			body: `{
  "wiki_id": "rocm-stream-cg-cache",
  "source": "kernel_wiki",
  "schema_version": "karsi-kb-card/v1",
  "type": "technique-card",
  "status": "validated",
  "applies_to": {"arch": ["gfx1100"], "dsl": ["triton"]},
  "when_conditions": {
    "when_narrow": "Large streaming tensor reads/writes on gfx1100",
    "boundary": "Never apply read .cg on overlapping stencil/conv1d windows",
    "when_guard": "arch == 'gfx1100'",
    "boundary_guard": "op_class == 'conv_stencil'",
    "action_key": "cache_cg_read"
  },
  "index_summary": "Apply .cg cache modifier on streaming memory loads",
  "payload": {"mechanism": "Bypass L1 temporal pollution on streaming HBM loads."},
  "provenance": {"verified": "2026-12-31"}
}`,
		},
	}

	for _, c := range cards {
		if err := os.WriteFile(filepath.Join(dir, c.name), []byte(c.body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	st, err := loadUncached([]string{dir})
	if err != nil {
		t.Fatalf("loadUncached: %v", err)
	}

	// 1. Reactive spill drift rescue (kbab3m-r2 regression): query has ZERO lexical overlap with
	// dynamic-ktile-vs-static-range-spill, yet n_spills=2500 on attention entails its guard.
	spillsHigh := int64(2500)
	attnHighSpill := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "mla_paged_decode",
		NSpills:    &spillsHigh,
	})
	rescued := st.SearchWithOptions("shared memory swizzling bank conflict", SearchOptions{
		RequireArch: "gfx1100",
		Limit:       3,
		GuardState:  &attnHighSpill,
	})
	if len(rescued) == 0 || rescued[0].ID != "dynamic-ktile-vs-static-range-spill" {
		t.Fatalf("expected entailed spill card rescued at rank 1 despite lexical drift, got %+v", rescued)
	}

	// 2. Single-variable ablation: arch+lexical baseline (GuardState=nil) vs +FormalGuard (GuardState!=nil)
	// across mismatched operator states (fused_qkv_rope norm_elem & causal_conv1d conv_stencil).
	ropeState := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "fused_qkv_rope",
	})
	convState := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "causal_conv1d",
	})

	type ablationProbe struct {
		query       string
		state       verify.GuardState
		forbiddenID string
	}
	mismatched := []ablationProbe{
		{query: "tiling throughput stage", state: ropeState, forbiddenID: "mla-latent-split-kv"},
		{query: "streaming memory cache loads", state: convState, forbiddenID: "rocm-stream-cg-cache"},
		{query: "dynamic loop unrolling VGPR", state: ropeState, forbiddenID: "dynamic-ktile-vs-static-range-spill"},
	}

	baseFalseInjections := 0
	guardedFalseInjections := 0
	for _, p := range mismatched {
		baseHits := st.SearchWithOptions(p.query, SearchOptions{RequireArch: "gfx1100", Limit: 5})
		for _, h := range baseHits {
			if h.ID == p.forbiddenID {
				baseFalseInjections++
			}
		}
		guardHits := st.SearchWithOptions(p.query, SearchOptions{RequireArch: "gfx1100", Limit: 5, GuardState: &p.state})
		for _, h := range guardHits {
			if h.ID == p.forbiddenID {
				guardedFalseInjections++
			}
		}
	}
	if baseFalseInjections != len(mismatched) {
		t.Fatalf("ablation control sanity failed: expected arch-only baseline to false-inject %d/%d cards, got %d", len(mismatched), len(mismatched), baseFalseInjections)
	}
	if guardedFalseInjections != 0 {
		t.Fatalf("expected 0 false cross-operator injections with formal guard, got %d", guardedFalseInjections)
	}

	// 3. Turn-0 partial state (n_spills unknown on attention): spill card must remain Consistent (not vetoed).
	attnTurn0 := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       "gfx1100",
		TaskOrPath: "mla_paged_decode",
	})
	turn0Hits := st.SearchWithOptions("dynamic range VGPR spills", SearchOptions{
		RequireArch: "gfx1100",
		Limit:       5,
		GuardState:  &attnTurn0,
	})
	foundTurn0 := false
	for _, h := range turn0Hits {
		if h.ID == "dynamic-ktile-vs-static-range-spill" {
			foundTurn0 = true
			break
		}
	}
	if !foundTurn0 {
		t.Fatalf("expected partial turn-0 attention state to keep spill card consistent, got %+v", turn0Hits)
	}
}
