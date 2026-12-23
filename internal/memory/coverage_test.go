package memory

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestClosedIndexAndMixedEffects(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer c.Close()

	st, err := Open(filepath.Join(t.TempDir(), "mem"), c)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	if _, err := st.AppendEpisode(EpisodeInput{
		ID: "ep-inc", Kind: "experiment", Cases: []string{"6"}, Family: "load-width", Verdict: "INCONCLUSIVE", Summary: "underpowered",
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := st.AppendEpisode(EpisodeInput{
		ID: "ep-reg", Kind: "experiment", Cases: []string{"7"}, Family: "tile-reuse", Verdict: "REGRESSION", Summary: "slow on case 7",
	}); err != nil {
		t.Fatal(err)
	}
	pairedMixed := []byte(`{"verdicts":[{"case":8,"verdict":"GAIN"},{"case":7,"verdict":"REGRESSION"}]}`)
	if _, err := st.AppendEpisode(EpisodeInput{
		ID: "ep-mix", Kind: "experiment", Cases: []string{"7", "8"}, Family: "tile-reuse", Verdict: "GAIN", Summary: "mixed across shapes", PairedJSON: pairedMixed,
	}); err != nil {
		t.Fatal(err)
	}

	// COMPILE_ONLY_OK must NEVER be marked CLOSED_REFUTED.
	if _, err := st.AppendEpisode(EpisodeInput{
		ID: "ep-co", Kind: "experiment", Cases: []string{"9"}, Family: "grid-shape", Verdict: "COMPILE_ONLY_OK", Summary: "impact check passed",
	}); err != nil {
		t.Fatal(err)
	}
	// INCONCLUSIVE and COMPILE_ONLY_OK must NEVER appear under --closed-only.
	closed, err := st.ClosedIndex(ClosedIndexOptions{ClosedOnly: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range closed.Entries {
		if e.ID == "ep-inc" || e.ID == "ep-co" {
			t.Fatalf("non-refuted episode %s must not be listed as closed: %+v", e.ID, closed)
		}
	}
	if closed.TotalMatched != 2 || closed.Matrix["tile-reuse"]["7"] != "CLOSED_REFUTED" {
		t.Fatalf("expected ep-reg and ep-mix case 7 closed under --closed-only, got %+v", closed)
	}
	if _, hasCase8 := closed.Matrix["tile-reuse"]["8"]; hasCase8 {
		t.Fatalf("GAIN case 8 from mixed episode must not leak into --closed-only matrix: %+v", closed.Matrix)
	}

	// Full matrix distinguishes INCONCLUSIVE_OPEN vs MIXED.
	full, err := st.ClosedIndex(ClosedIndexOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if full.Matrix["load-width"]["6"] != "INCONCLUSIVE_OPEN" {
		t.Fatalf("expected INCONCLUSIVE_OPEN, got %q", full.Matrix["load-width"]["6"])
	}
	if full.Matrix["tile-reuse"]["7"] != "CLOSED_REFUTED" || full.Matrix["tile-reuse"]["8"] != "GAIN" {
		t.Fatalf("unexpected tile-reuse matrix: %+v", full.Matrix["tile-reuse"])
	}

	// Also merge optional 11-col TSV ledger.
	tsv := filepath.Join(t.TempDir(), "EXPERIMENTS.tsv")
	content := "id\ttimestamp\tparent\ttarget_cases\tmechanism_family\thypothesis\texact_change\tcorrectness\tlocal_result\tdecision\tnotes\n" +
		"tsv-1\t2026-12-21\tp0\t12\tgrid-shape\tsplit\tgrid2\tPASS\t+4.7%\tGAIN\tok\n"
	_ = os.WriteFile(tsv, []byte(content), 0o644)
	withTSV, err := st.ClosedIndex(ClosedIndexOptions{LedgerTSV: tsv, Case: "12"})
	if err != nil || withTSV.TotalMatched != 1 || withTSV.Matrix["grid-shape"]["12"] != "GAIN" {
		t.Fatalf("unexpected TSV closed-index: %+v err=%v", withTSV, err)
	}

	// Mixed effects detector finds ep-mix.
	mixed, err := st.FindMixedEffects()
	if err != nil || len(mixed) != 1 || mixed[0].EpisodeID != "ep-mix" {
		t.Fatalf("expected ep-mix in FindMixedEffects, got %+v err=%v", mixed, err)
	}
}

func TestRefutationIsBoundToItsParent(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	st, err := Open(filepath.Join(t.TempDir(), "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	for _, ep := range []EpisodeInput{
		{ID: "bound", Kind: "experiment", Cases: []string{"1"}, Family: "tiling", Verdict: "INCORRECT", Summary: "x", Metadata: map[string]string{MetaParentSHA256: "aaa"}},
		{ID: "legacy", Kind: "experiment", Cases: []string{"1"}, Family: "fusion", Verdict: "REGRESSION", Summary: "x"},
	} {
		if _, err := st.AppendEpisode(ep); err != nil {
			t.Fatal(err)
		}
	}
	status := func(parent, family string) string {
		rep, err := st.ClosedIndex(ClosedIndexOptions{ParentSHA256: parent})
		if err != nil {
			t.Fatal(err)
		}
		return rep.Matrix[family]["1"]
	}
	for _, tc := range []struct{ parent, family, want string }{
		{"", "tiling", "CLOSED_REFUTED"},
		{"aaa", "tiling", "CLOSED_REFUTED"},
		{"bbb", "tiling", StatusRefutedElsewhere},
		{"aaa", "fusion", StatusRefutedElsewhere},
	} {
		if got := status(tc.parent, tc.family); got != tc.want {
			t.Errorf("parent %q, family %s: %s, want %s", tc.parent, tc.family, got, tc.want)
		}
	}
	rep, err := st.ClosedIndex(ClosedIndexOptions{ParentSHA256: "bbb", ClosedOnly: true})
	if err != nil || len(rep.Entries) != 0 {
		t.Fatalf("closed-only on a new parent: %+v err=%v", rep.Entries, err)
	}
}
