package rsi

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func newEvidenceStore(t *testing.T, eps ...memory.EpisodeInput) *memory.Store {
	t.Helper()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { vc.Close() })
	st, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	for _, in := range eps {
		if _, err := st.AppendEpisode(in); err != nil {
			t.Fatal(err)
		}
	}
	return st
}

func writeLive(t *testing.T, st *memory.Store, slug, verified, body string, sources ...string) string {
	t.Helper()
	doc := "---\nverified: " + verified + "\nsources:\n  - " + strings.Join(sources, "\n  - ") + "\n---\n\n" + body
	if _, err := st.WriteNote(slug, doc, verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	return doc
}

func gfx(id, family, verdict, summary, supersedes string) memory.EpisodeInput {
	meta := map[string]string{"arch": "gfx1100"}
	if supersedes != "" {
		meta[memory.SupersedesKey] = supersedes
	}
	return memory.EpisodeInput{ID: id, Family: family, Verdict: verdict, Summary: summary, Metadata: meta}
}

func gateAndApply(t *testing.T, st *memory.Store, d DreamResult) {
	t.Helper()
	eps, err := st.ListEpisodes()
	if err != nil {
		t.Fatal(err)
	}
	rec, err := RunGate(st, GateConfig{RunID: d.RunID, StagingDir: d.StagingDir,
		Cases: BuildAutoReplayCases(memory.EffectiveEpisodes(eps)), RequireNoMemoryFail: true, StrictSources: true})
	if err != nil || !rec.Passed {
		t.Fatalf("gate: %+v err=%v", rec, err)
	}
	if err := Apply(st, d.RunID); err != nil {
		t.Fatal(err)
	}
}

func TestDreamStripsSupersededEvidenceFromInheritedNotes(t *testing.T) {
	// ep-a <- ep-b <- ep-c is a correction chain; ep-a1 only shares a prefix with ep-a.
	st := newEvidenceStore(t,
		gfx("ep-a", "vector", "GAIN", "stale lesson alpha", ""),
		gfx("ep-b", "vector", "GAIN", "stale lesson beta", "ep-a"),
		gfx("ep-c", "vector", "REGRESSION", "failed retest", "ep-b"),
		gfx("ep-a1", "other", "GAIN", "unrelated keeper", ""),
	)
	body := "## Conditional Search Rules\n- [ep-a1] [ep-b] `PROPOSAL`: joint rule\n" +
		"## Verified Gains\n- [gfx1100] [ep-a] `GAIN`: stale lesson alpha\n- [gfx1100] [ep-a1] `GAIN`: unrelated keeper\n" +
		"## Deterministic Anti-Strategies\n- [gfx1100] [ep-b] `REGRESSION`: stale anti\n" +
		"## Observations\n- [gfx1100] [ep-a1] `NOISY`: compare with ep-a\n"
	writeLive(t, st, "family-gfx1100-vector", "2026-12-01", body, "ep-a", "ep-b", "ep-a1")
	writeLive(t, st, "mixed", "2026-12-01", body, "ep-a", "ep-a1")

	d, err := Dream(st, "strip", nil)
	if err != nil {
		t.Fatal(err)
	}
	gateAndApply(t, st, d)
	_, notes, err := st.ListNotes()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"family-gfx1100-vector.md", "mixed.md"} {
		got := notes[name]
		for _, bad := range []string{"[ep-a]", "- ep-a\n", "ep-b", "with ep-a\n", "stale"} {
			if strings.Contains(got, bad) {
				t.Errorf("%s keeps revoked %q:\n%s", name, bad, got)
			}
		}
		if !strings.Contains(got, "unrelated keeper") {
			t.Errorf("%s lost the surviving source:\n%s", name, got)
		}
	}
}

func TestDreamRemovesNoteWithoutSurvivingSources(t *testing.T) {
	st := newEvidenceStore(t,
		gfx("ep-old", "vector", "GAIN", "stale lesson", ""),
		gfx("ep-new", "tiling", "REGRESSION", "failed retest", "ep-old"),
	)
	orig := writeLive(t, st, "orphan", "2026-12-01", "## Verified Gains\n- [ep-old] `GAIN`: stale lesson\n", "ep-old")

	d, err := Dream(st, "drop", nil)
	if err != nil {
		t.Fatal(err)
	}
	gateAndApply(t, st, d)
	if _, notes, _ := st.ListNotes(); notes["orphan.md"] != "" {
		t.Fatalf("fully revoked note is still live:\n%s", notes["orphan.md"])
	}
	if err := Rollback(st, d.RunID); err != nil {
		t.Fatal(err)
	}
	if _, notes, _ := st.ListNotes(); notes["orphan.md"] != orig {
		t.Fatalf("rollback did not restore the removed note: %q", notes["orphan.md"])
	}
}

func TestDreamReusedRunIDDropsStaleStagedNotes(t *testing.T) {
	st := newEvidenceStore(t, gfx("ep-old", "vector", "GAIN", "stale lesson", ""))
	if _, err := Dream(st, "again", nil); err != nil {
		t.Fatal(err)
	}
	if _, err := st.AppendEpisode(gfx("ep-new", "tiling", "GAIN", "retest", "ep-old")); err != nil {
		t.Fatal(err)
	}
	d, err := Dream(st, "again", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(d.StagingDir, "notes", "family-gfx1100-vector.md")); !os.IsNotExist(err) {
		t.Fatalf("note from the earlier dream is still staged: %v", err)
	}
}

func TestGateWithoutReplayOnlyStages(t *testing.T) {
	st := newEvidenceStore(t, gfx("ep-1", "vector", "GAIN", "vec4 win", ""))
	for name, cases := range map[string][]ReplayCase{
		"none":    nil,
		"invalid": {{ID: "leaky", Query: "vector", Excludes: "no-such-token"}},
	} {
		d, err := Dream(st, name, nil)
		if err != nil {
			t.Fatal(err)
		}
		rec, err := RunGate(st, GateConfig{RunID: name, StagingDir: d.StagingDir, Cases: cases, RequireNoMemoryFail: true})
		if err != nil {
			t.Fatal(err)
		}
		if rec.Passed || !strings.Contains(strings.Join(rec.Reasons, " "), "no usable replay") {
			t.Errorf("%s: passed=%v reasons=%v", name, rec.Passed, rec.Reasons)
		}
		// Receipts written by an older binary claim a pass without any replay.
		rec.Passed = true
		b, _ := json.Marshal(rec)
		if err := os.WriteFile(filepath.Join(st.Root, "gates", name+".json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := Apply(st, name); err == nil {
			t.Errorf("%s: Apply accepted a receipt without replay", name)
		}
	}
	if names, _, _ := st.ListNotes(); len(names) != 0 {
		t.Errorf("live notes written without replay: %v", names)
	}
}

func TestGateCapacityEvictionWithoutStatistics(t *testing.T) {
	st := newEvidenceStore(t, gfx("ep-1", "vector", "GAIN", "vec4 win", ""))
	writeLive(t, st, "a-stale", "2026-11-01", "old a\n", "ep-1")
	writeLive(t, st, "b-recent", "2026-12-01", "old b\n", "ep-1")
	stage := t.TempDir()
	if err := os.MkdirAll(filepath.Join(stage, "notes"), 0o755); err != nil {
		t.Fatal(err)
	}
	doc := "---\nverified: 2026-10-01\nsources:\n  - ep-1\n---\n\nfresh\n"
	if err := os.WriteFile(filepath.Join(stage, "notes", "z-new.md"), []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	cases := []ReplayCase{{ID: "c", Query: "vec4 win", Contains: "ep-1"}}
	for _, tc := range []struct {
		capacity int
		evicted  string
	}{{2, "a-stale"}, {1, "b-recent,a-stale"}} {
		rec, err := RunGate(st, GateConfig{RunID: "cap", StagingDir: stage, Cases: cases, Ratchet: RatchetConfig{Capacity: tc.capacity}})
		if err != nil {
			t.Fatal(err)
		}
		got := map[string]bool{}
		for _, id := range rec.RatchetEvicted {
			got[id] = true
		}
		for _, id := range strings.Split(tc.evicted, ",") {
			if !got[id] {
				t.Errorf("capacity %d: evicted %v, want %s", tc.capacity, rec.RatchetEvicted, tc.evicted)
			}
		}
		if got := evictionReasons(t, st, "cap"); got["a-stale"] != "capacity_without_trials" {
			t.Errorf("capacity %d: reasons = %v", tc.capacity, got)
		}
	}
	if _, err := RunGate(st, GateConfig{RunID: "stats", StagingDir: stage, Cases: cases, Ratchet: RatchetConfig{Capacity: 1},
		RatchetItems: []RatchetItem{{ID: "bad", Trials: 30, Passes: 3}, {ID: "good", Trials: 30, Passes: 27}, {ID: "meh", Trials: 30, Passes: 20}}}); err != nil {
		t.Fatal(err)
	}
	if got := evictionReasons(t, st, "stats"); got["bad"] != "negative_contribution" || got["meh"] != "capacity_low_contribution" {
		t.Errorf("reasons = %v", got)
	}
}

func evictionReasons(t *testing.T, st *memory.Store, runID string) map[string]string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(st.Root, "gates", runID+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Reasons map[string]string `json:"ratchet_reasons"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	return doc.Reasons
}

// A direct caller passes effective episodes only; their supersedes metadata still revokes the parent lines.
func TestDeterministicSynthesizerRevokesNamedSupersededEpisodes(t *testing.T) {
	first := []memory.Episode{{ID: "ep-first", Family: "vector", Verdict: "GAIN", Summary: "old lesson", Metadata: map[string]string{"arch": "gfx1100"}}}
	notes, err := DeterministicSynthesizer(first, nil)
	if err != nil {
		t.Fatal(err)
	}
	retest := memory.Episode{ID: "ep-retest", Family: "vector", Verdict: "REGRESSION", Summary: "failed retest",
		Metadata: map[string]string{"arch": "gfx1100", memory.SupersedesKey: "ep-first"}}
	next, err := DeterministicSynthesizer([]memory.Episode{retest}, map[string]string{notes[0].Slug + ".md": notes[0].Content})
	if err != nil {
		t.Fatal(err)
	}
	if len(next) != 1 || strings.Contains(next[0].Content, "ep-first") || strings.Contains(next[0].Content, "old lesson") {
		t.Fatalf("revoked evidence inherited: %+v", next)
	}
}
