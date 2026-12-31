package kb

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestXcore1500RecallsMacaCardsAndRatchetEvictionAndVetoPreservation(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	cardJSON := `{
  "id": "karsi::maca.c600.test-card",
  "title": "MACA C600 Wave64 Soft-FP8 Law",
  "backend": "maca",
  "arch": ["maca", "c600"],
  "wave_mode": "wave64",
  "card_type": "technique-card",
  "cost_veto": "doubles BF16 register pressure when M > 128",
  "when_narrow": "soft-fp8 prefill dense on C600",
  "summary": "Use consumer-side dequantization after LDS load to avoid 2x WSM footprint and preserve occupancy across long sequences on wave64 APs.",
  "content": "Detailed MACA wave64 softfp8 body."
}`
	cudaJSON := `{
  "id": "karsi::cuda.sm90.tma-card",
  "title": "Hopper TMA Soft-FP8 Law",
  "backend": "cuda",
  "arch": ["sm_90"],
  "wave_mode": "wave32",
  "card_type": "technique-card",
  "summary": "Use TMA async multicast.",
  "content": "Hopper sm90 softfp8 body."
}`
	if err := os.WriteFile(filepath.Join(dir, "maca.json"), []byte(cardJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "cuda.json"), []byte(cudaJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	st, err := Load(dir)
	if err != nil {
		t.Fatalf("LoadDir: %v", err)
	}

	// 1. RequireArch="xcore1500" must recall maca/c600 cards and block sm_90/wave32 cards.
	hits := st.SearchWithOptions("softfp8 wave64", SearchOptions{
		RequireArch: "xcore1500",
		Limit:       5,
	})
	if len(hits) != 1 || hits[0].ID != "karsi::maca.c600.test-card" {
		t.Fatalf("xcore1500 search expected maca card only, got %+v", hits)
	}

	// 2. Bounded micro-card formatting must preserve [VETO: ...] even under 180B cap.
	bounded := FormatBoundedIndexLine(hits[0], 180)
	if len(bounded) > 180 || !strings.Contains(bounded, "[VETO:") {
		t.Fatalf("expected bounded line <=180B preserving [VETO:], got len=%d: %q", len(bounded), bounded)
	}

	// 3. LoadRatchetFilter must suppress evicted cards from SearchWithOptions.
	rsiDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(rsiDir, "ratchet_evicted.json"),
		[]byte(`[{"id":"kb:karsi::maca.c600.test-card","trials":5,"passes":0}]`), 0o644)
	evicted, mults, err := LoadRatchetFilter(rsiDir)
	if err != nil {
		t.Fatal(err)
	}
	hitsAfter := st.SearchWithOptions("softfp8 wave64", SearchOptions{
		RequireArch:        "xcore1500",
		ExcludeCardIDs:     evicted,
		RatchetMultipliers: mults,
		Limit:              5,
	})
	if len(hitsAfter) != 0 {
		t.Fatalf("expected evicted card to be filtered out, got %+v", hitsAfter)
	}

	// 4. LoadRatchetFilter must also consume ratchet_pool.json directly: auto-evict Trials>=3 && contrib<=-0.5
	// and compute positive >1.0 multipliers for high-pass cards.
	rsiPoolDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(rsiPoolDir, "ratchet_pool.json"),
		[]byte(`[{"id":"kb:karsi::maca.c600.test-card","trials":4,"passes":0},{"id":"kb:karsi::cuda.sm90.tma-card","trials":4,"passes":4}]`), 0o644)
	poolEvicted, poolMults, err := LoadRatchetFilter(rsiPoolDir)
	if err != nil {
		t.Fatal(err)
	}
	if !poolEvicted["karsi::maca.c600.test-card"] {
		t.Fatalf("expected 0/4 card in ratchet_pool.json to be auto-evicted, got %+v", poolEvicted)
	}
	if poolMults["karsi::cuda.sm90.tma-card"] <= 1.0 {
		t.Fatalf("expected 4/4 card in ratchet_pool.json to receive >1.0 multiplier, got %+v", poolMults)
	}
	hitsPool := st.SearchWithOptions("softfp8 wave64", SearchOptions{
		RequireArch:        "xcore1500",
		ExcludeCardIDs:     poolEvicted,
		RatchetMultipliers: poolMults,
		Limit:              5,
	})
	if len(hitsPool) != 0 {
		t.Fatalf("expected ratchet_pool auto-evicted card to be suppressed, got %+v", hitsPool)
	}
}
