package kb

import (
	"slices"
	"testing"
)

func TestSelectLayeredEcosystemCardsC600(t *testing.T) {
	t.Parallel()
	s := loadSharedRepoKB(t)
	hits := s.SelectLayeredEcosystemCards("xcore1500", "mla_decode.py", "@T.prim_func\ndef mla(): pass", SearchOptions{})
	if len(hits) < 3 {
		t.Fatalf("expected >=3 layered C600 cards, got %d: %+v", len(hits), hits)
	}
	seenIDs := map[string]bool{}
	for _, h := range hits {
		seenIDs[h.ID] = true
	}
	for _, want := range []string{
		"karsi::maca.c600.xcore1500.subsystem-cliffs",
		"karsi::maca.c600.tilelang-and-cpp-lowering",
		"karsi::maca.c600.mcflashinfer-and-pr-levers",
	} {
		if !seenIDs[want] {
			t.Fatalf("expected C600 layered card %q in %+v", want, hits)
		}
	}
	cudaHits := s.SelectLayeredEcosystemCards("sm_89", "mla_decode.py", "def mla(): pass", SearchOptions{})
	for _, h := range cudaHits {
		if h.ID == "karsi::maca.c600.xcore1500.subsystem-cliffs" {
			t.Fatalf("C600 card leaked into sm_89 layered selection: %+v", h)
		}
	}
}

func TestSelectLayeredEcosystemCardsRDNA3DSABaseline(t *testing.T) {
	t.Parallel()
	s := loadSharedRepoKB(t)
	baseline := "def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale): pass"
	hits := s.SelectLayeredEcosystemCards("rx7900xtx-gfx1100", "/problems/dsa_sparse_attention/baseline.py", baseline, SearchOptions{})
	seen := map[string]bool{}
	for _, h := range hits {
		seen[h.ID] = true
		if h.ID == "karsi::maca.c600.xcore1500.subsystem-cliffs" {
			t.Fatalf("C600 card leaked into gfx1100 selection: %+v", hits)
		}
		for _, a := range h.Arch {
			if a == "sm_80" || a == "sm_90" || a == "c600" {
				t.Fatalf("foreign arch card %q leaked into gfx1100 selection", h.ID)
			}
		}
	}
	for _, want := range []string{
		"triton-rocm-rdna3-tuning",
		"karsi::generic.triton.high-leverage-structural-laws",
		"zoo-sparse-attention-dsa",
	} {
		if !seen[want] {
			t.Fatalf("expected gfx1100 DSA layered card %q in %+v", want, hits)
		}
	}
}

// The fixed cards of a vendor describe one chip. Another chip of that vendor gets its own cards first, and no
// card with the numbers of a foreign chip.
func TestSelectLayeredEcosystemCardsPrefersTheChip(t *testing.T) {
	t.Parallel()
	s := loadSharedRepoKB(t)
	for _, control := range []string{"/problems/dsa_lightning_indexer/baseline.cu", "/problems/mxfp4_moe/baseline.cu", "/problems/unknown_op/baseline.py"} {
		hits := s.SelectLayeredEcosystemCards("xcore1020", control, "__global__ void k() {}", SearchOptions{})
		if len(hits) == 0 {
			t.Fatalf("%s: no card", control)
		}
		if !slices.Contains(hits[0].Arch, "xcore1020") {
			t.Errorf("%s: the first card is for %v", control, hits[0].Arch)
		}
		for _, h := range hits {
			if slices.Contains(h.Arch, "xcore1500") && !slices.Contains(h.Arch, "xcore1020") {
				t.Errorf("%s: card %s is for %v", control, h.ID, h.Arch)
			}
		}
	}
	held := s.SelectLayeredEcosystemCards("xcore1020", "/problems/mxfp4_moe/baseline.cu", "", SearchOptions{HoldoutTask: "mxfp4_moe"})
	for _, h := range held {
		if slices.Contains(s.SameTaskCards("mxfp4_moe"), h.ID) {
			t.Errorf("recommended the held-out card %s", h.ID)
		}
	}
	if family := s.SelectLayeredEcosystemCards("maca", "k.cu", "__global__ void k() {}", SearchOptions{}); len(family) == 0 || family[0].ID != "karsi::maca.c600.xcore1500.subsystem-cliffs" {
		t.Errorf("a target without a chip keeps the fixed cards, got %+v", family)
	}
}
