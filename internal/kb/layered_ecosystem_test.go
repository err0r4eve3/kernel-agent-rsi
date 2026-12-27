package kb

import (
	"path/filepath"
	"testing"
)

func TestSelectLayeredEcosystemCardsC600(t *testing.T) {
	s, err := Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatalf("Load kb: %v", err)
	}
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
	s, err := Load(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatalf("Load kb: %v", err)
	}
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
