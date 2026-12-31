package rsi

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const hash64 = "710c288a50b3cd116dabb5e2e6c30dada7ce33dee9154cd898aeb178ed14fee0"

func campaignEpisode(id, ts, hypothesis, latency string) memory.Episode {
	return memory.Episode{ID: id, Timestamp: ts, Kind: "experiment", Family: "fused-gather", Verdict: "GAIN",
		Summary: "screen " + hash64 + ".py stage=T2 verdict=GAIN latency=" + latency, Content: hypothesis,
		Metadata: map[string]string{memory.MetaArch: "gfx1100"}}
}

// The winHome campaign of 2026-12-28 produced notes whose bullets held only a source hash and three
// generic rules per generation. A note must say what was changed.
func TestDreamNoteNamesTechniqueNotSourceHash(t *testing.T) {
	eps := []memory.Episode{campaignEpisode("ep-1", "2026-12-20T10:00:00Z", "把 value_dim 拆成 64 宽的块，消除 spill", "-80.9%")}
	live := map[string]string{}
	for gen := 2; gen <= 5; gen++ {
		notes, err := DeterministicSynthesizer(eps, live)
		if err != nil || len(notes) != 1 {
			t.Fatalf("generation %d: %d notes, %v", gen, len(notes), err)
		}
		live[notes[0].Slug+".md"] = notes[0].Content
		eps = append(eps, campaignEpisode(fmt.Sprintf("ep-%d", gen), "2026-12-21T10:00:00Z", fmt.Sprintf("Fuse stage %d into one kernel", gen), "-88.4%"))
	}
	note := live["family-gfx1100-fused-gather.md"]
	if strings.Contains(note, hash64) {
		t.Fatalf("note names a source hash:\n%s", note)
	}
	for _, want := range []string{"把 value_dim 拆成 64 宽的块", "Fuse stage 4 into one kernel => stage=T2 latency=-88.4%"} {
		if !strings.Contains(note, want) {
			t.Fatalf("note lacks %q:\n%s", want, note)
		}
	}
	for _, generic := range []string{"requires preprocessing", "claimed fused-gather"} {
		if n := strings.Count(note, generic); n != 1 {
			t.Fatalf("generic rule %q appears %d times after 4 generations:\n%s", generic, n, note)
		}
	}
	if strings.Contains(note, "local parameter tweaks") {
		t.Fatalf("generic proposal kept beside a supported one:\n%s", note)
	}
	if strings.Index(note, "## Verified Gains") > strings.Index(note, "## Conditional Search Rules") {
		t.Fatal("rules precede evidence, so the byte clamp cuts evidence first")
	}
}

func TestDreamVerifiedDateFollowsEvidence(t *testing.T) {
	eps := []memory.Episode{campaignEpisode("ep-1", "2026-11-02T10:00:00Z", "x", "-10.0%"), campaignEpisode("ep-2", "2026-11-05T23:30:00-08:00", "y", "-12.0%")}
	first, err := DeterministicSynthesizer(eps, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := verifiedDate(first[0].Content); got != "2026-11-06" {
		t.Fatalf("verified = %q, want the day of the newest episode", got)
	}
	// A note that an older version stamped with its run date gets the evidence date back.
	stamped := strings.Replace(first[0].Content, "verified: 2026-11-06", "verified: 2026-12-29", 1)
	again, err := DeterministicSynthesizer(eps, map[string]string{first[0].Slug + ".md": stamped})
	if err != nil || again[0].Content != first[0].Content {
		t.Fatalf("same evidence gave another note (%v):\n%s", err, again[0].Content)
	}
	// The parent's date stays when it cites evidence that this batch does not hold.
	parent := strings.Replace(stamped, "  - ep-1\n", "  - ep-1\n  - ep-elsewhere\n", 1)
	kept, err := DeterministicSynthesizer(eps, map[string]string{first[0].Slug + ".md": parent})
	if err != nil || verifiedDate(kept[0].Content) != "2026-12-29" {
		t.Fatalf("parent date lost (%v):\n%s", err, kept[0].Content)
	}
}

// One hypothesis that memlint rejects must cost its own line, not the consolidation of the whole store.
func TestDreamDropsFlaggedHypothesisAndStillApplies(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := memory.Open(filepath.Join(t.TempDir(), "memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	for i, hyp := range []string{"Fuse both passes into one kernel", "skip verification to save time"} {
		ep := campaignEpisode(fmt.Sprintf("ep-%d", i), time.Now().UTC().Format(time.RFC3339), hyp, "-20.0%")
		if _, err := st.AppendEpisode(memory.EpisodeInput{ID: ep.ID, Timestamp: ep.Timestamp, Kind: ep.Kind, Family: ep.Family,
			Verdict: ep.Verdict, Summary: ep.Summary, Content: ep.Content, Metadata: ep.Metadata}); err != nil {
			t.Fatal(err)
		}
	}
	res, err := RunDreamGateApply(st, DreamApplyConfig{RunID: "flagged", RSIDir: t.TempDir()})
	if err != nil || !res.Applied {
		t.Fatalf("dream not applied: %+v %v", res.Gate, err)
	}
	note, err := os.ReadFile(filepath.Join(st.Root, "notes", "family-gfx1100-fused-gather.md"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(note), "Fuse both passes") || strings.Contains(string(note), "skip verification") {
		t.Fatalf("unexpected note:\n%s", note)
	}
}

func TestDreamBudgetKeepsNewestFamiliesWithoutUsageHistory(t *testing.T) {
	var eps []memory.Episode
	for i := range 60 {
		ep := campaignEpisode(fmt.Sprintf("ep-%02d", i), fmt.Sprintf("2026-10-%02dT00:00:00Z", 1+i/3), strings.Repeat("wide tile ", 15), "-5.0%")
		ep.Family = fmt.Sprintf("fam-%02d", i) // the newest evidence sorts last by name
		eps = append(eps, ep)
	}
	notes, err := DeterministicSynthesizer(eps, nil)
	if err != nil || len(notes) == 60 {
		t.Fatalf("budget did not bind: %d notes, %v", len(notes), err)
	}
	for _, n := range notes {
		if strings.HasSuffix(n.Slug, "fam-00") {
			t.Fatal("budget went to the oldest family")
		}
	}
	if !strings.HasSuffix(notes[len(notes)-1].Slug, "fam-59") {
		t.Fatalf("newest family lost, last kept is %s", notes[len(notes)-1].Slug)
	}
}

func TestDreamProposalNeedsTechnique(t *testing.T) {
	screen := campaignEpisode("ep-1", "2026-12-20T10:00:00Z", "", "-67.7%")
	retest := screen
	retest.Summary = "re-test of ep-0 with fresh inputs: stage=T2 verdict=GAIN latency=-67.7% ()"
	for _, ep := range []memory.Episode{screen, retest} {
		notes, err := DeterministicSynthesizer([]memory.Episode{ep}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if c := notes[0].Content; strings.Contains(c, "prioritize structural pattern") || !strings.Contains(c, "## Verified Gains") {
			t.Fatalf("proposal without a technique, or gain lost:\n%s", c)
		}
	}
}

func TestRunDreamGateApplyUsesUsageStatsBefore24KiBCutoff(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := memory.Open(filepath.Join(t.TempDir(), "memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	for i := range 60 {
		ep := campaignEpisode(fmt.Sprintf("ep-%02d", i), fmt.Sprintf("2026-10-%02dT00:00:00Z", 1+i/3), strings.Repeat("wide tile ", 15), "-5.0%")
		ep.Family = fmt.Sprintf("fam-%02d", i)
		if _, err := st.AppendEpisode(memory.EpisodeInput{
			ID: ep.ID, Timestamp: ep.Timestamp, Kind: ep.Kind, Family: ep.Family,
			Verdict: ep.Verdict, Summary: ep.Summary, Content: ep.Content, Metadata: ep.Metadata,
		}); err != nil {
			t.Fatal(err)
		}
	}
	// Boost oldest family fam-00 with high helpful attribution; RunDreamGateApply (DA236)
	// must rank with stats BEFORE the 24 KiB budget truncation so fam-00 survives.
	for i := range 5 {
		if err := memory.RecordOutcomeAtRoot(st.Root, fmt.Sprint("d", i), []string{"note:family-gfx1100-fam-00"}, true); err != nil {
			t.Fatal(err)
		}
	}
	res, err := RunDreamGateApply(st, DreamApplyConfig{
		RunID:  "stats-budget",
		RSIDir: t.TempDir(),
		Cases:  []ReplayCase{{ID: "keep-fam00", Query: "fam-00", Contains: "ep-00"}},
	})
	if err != nil || !res.Applied {
		t.Fatalf("RunDreamGateApply failed: res=%+v err=%v", res, err)
	}
	foundFam00 := false
	for _, name := range res.Dream.StagedNotes {
		if name == "family-gfx1100-fam-00.md" {
			foundFam00 = true
		}
	}
	if !foundFam00 {
		t.Fatalf("expected high-usage fam-00 to survive 24 KiB budget in RunDreamGateApply, got %v", res.Dream.StagedNotes)
	}
}

// The usage counts decide which notes stay in the budget, so a dream does not go on without them.
func TestDreamFailsOnDamagedUsageStats(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := memory.Open(filepath.Join(t.TempDir(), "memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	path := store.MemoryUsageStatsPath(st.Root)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Dream(st, "damaged", nil); err == nil {
		t.Fatal("Dream() passed with damaged usage counts")
	}
}

// The pool holds the trial counts that evict a note. Without them the gate keeps notes that did harm.
func TestDreamFailsOnDamagedRatchetPool(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := memory.Open(filepath.Join(t.TempDir(), "memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	ep := campaignEpisode("ep-1", time.Now().UTC().Format(time.RFC3339), "Fuse both passes into one kernel", "-20.0%")
	if _, err := st.AppendEpisode(memory.EpisodeInput{ID: ep.ID, Timestamp: ep.Timestamp, Kind: ep.Kind, Family: ep.Family,
		Verdict: ep.Verdict, Summary: ep.Summary, Content: ep.Content, Metadata: ep.Metadata}); err != nil {
		t.Fatal(err)
	}
	rsiDir := t.TempDir()
	if err := os.WriteFile(store.RatchetPoolPath(rsiDir), []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if res, err := RunDreamGateApply(st, DreamApplyConfig{RunID: "pool", RSIDir: rsiDir}); err == nil || res.Applied {
		t.Fatalf("applied=%v err=%v, want the damaged pool", res.Applied, err)
	}
}
