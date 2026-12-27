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
