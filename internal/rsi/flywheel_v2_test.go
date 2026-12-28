package rsi

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestDreamEpistemicSeparationAndAdHocConsolidation(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := memory.Open(filepath.Join(t.TempDir(), "mem"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	// Provisional mid-campaign GAIN must NOT enter Verified Gains.
	if _, err := st.AppendEpisode(memory.EpisodeInput{
		ID:      "ep-prov",
		Kind:    "experiment",
		Family:  "tiling",
		Verdict: "GAIN",
		Summary: "unconfirmed score win",
		Metadata: map[string]string{
			memory.MetaArch:       "gfx1100",
			memory.MetaTask:       "mla_paged_decode",
			memory.MetaCampaignID: "c1",
			memory.MetaConfirmed:  "false",
		},
	}); err != nil {
		t.Fatal(err)
	}
	// Confirmed GAIN enters Verified Gains with physical handles.
	if _, err := st.AppendEpisode(memory.EpisodeInput{
		ID:      "ep-conf",
		Kind:    "experiment",
		Family:  "tiling",
		Verdict: "GAIN",
		Summary: "fresh seed confirmed win",
		Metadata: map[string]string{
			memory.MetaArch:       "gfx1100",
			memory.MetaTask:       "mla_paged_decode",
			memory.MetaCampaignID: "c1",
			memory.MetaConfirmed:  "true",
			memory.MetaNRegs:      "128",
			memory.MetaNSpills:    "64",
		},
	}); err != nil {
		t.Fatal(err)
	}
	// Noisy/inconclusive episode fails the minimum-signal gate.
	if _, err := st.AppendEpisode(memory.EpisodeInput{
		ID:       "ep-noisy",
		Kind:     "experiment",
		Family:   "tiling",
		Verdict:  "NOISY",
		Summary:  "jittery timing",
		Metadata: map[string]string{memory.MetaArch: "gfx1100"},
	}); err != nil {
		t.Fatal(err)
	}
	// Append-only ad-hoc note must be consolidated with [ad-hoc note] and file preserved.
	adhoc, err := st.AppendAdHocNote(memory.AdHocNoteInput{
		Slug:    "user-tip",
		Summary: "Check tail mask on odd seqlen",
		Content: "Always guard tail mask when seqlen is odd.",
		Arch:    "gfx1100",
		Task:    "mla_paged_decode",
		Family:  "tiling",
	})
	if err != nil {
		t.Fatal(err)
	}

	res, err := Dream(st, "dream-epistemic", DeterministicSynthesizer)
	if err != nil {
		t.Fatalf("Dream failed: %v", err)
	}
	if res.AdHocNotesCount != 1 {
		t.Fatalf("expected AdHocNotesCount=1, got %d", res.AdHocNotesCount)
	}
	notePath := filepath.Join(res.StagingDir, "notes", "family-gfx1100-tiling.md")
	rawBytes, err := os.ReadFile(notePath)
	if err != nil {
		t.Fatalf("expected staged note %s: %v", notePath, err)
	}
	raw := string(rawBytes)
	if !strings.Contains(raw, "arch: gfx1100") || !strings.Contains(raw, "derived_from: [mla_paged_decode]") {
		t.Fatalf("expected arch and derived_from frontmatter, got:\n%s", raw)
	}
	if strings.Contains(raw, "ep-noisy") {
		t.Fatalf("NOISY episode leaked past minimum-signal gate:\n%s", raw)
	}
	if !strings.Contains(raw, "[ad-hoc note]") {
		t.Fatalf("expected [ad-hoc note] tag in consolidated note:\n%s", raw)
	}
	if _, statErr := os.Stat(filepath.Join(st.Root, "ad_hoc", adhoc.FileName)); statErr != nil {
		t.Fatalf("ad-hoc source file must be preserved after Dream: %v", statErr)
	}
	gainsSec := ""
	obsSec := ""
	if idx := strings.Index(raw, "## Verified Gains"); idx >= 0 {
		rest := raw[idx:]
		if next := strings.Index(rest[1:], "## "); next >= 0 {
			gainsSec = rest[:next+1]
		} else {
			gainsSec = rest
		}
	}
	if idx := strings.Index(raw, "## Observations"); idx >= 0 {
		obsSec = raw[idx:]
	}
	if !strings.Contains(gainsSec, "ep-conf") || !strings.Contains(gainsSec, "register spill n_spills") {
		t.Fatalf("expected confirmed ep-conf with spill handle in Verified Gains, got:\n%s", gainsSec)
	}
	if strings.Contains(gainsSec, "ep-prov") {
		t.Fatalf("provisional unconfirmed GAIN leaked into Verified Gains:\n%s", gainsSec)
	}
	if !strings.Contains(obsSec, "ep-prov") || !strings.Contains(obsSec, "(provisional-unconfirmed)") {
		t.Fatalf("expected ep-prov downgraded into Observations, got:\n%s", obsSec)
	}
}

func TestShouldAutoDreamWatermarkAndLock(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := memory.Open(filepath.Join(t.TempDir(), "mem"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	// Cross-process flock prevents concurrent dream runs.
	unlock, ok, err := TryAcquireDreamLock(st.Root)
	if err != nil || !ok {
		t.Fatalf("first TryAcquireDreamLock failed: ok=%v err=%v", ok, err)
	}
	if _, ok2, err2 := TryAcquireDreamLock(st.Root); err2 != nil || ok2 {
		t.Fatalf("expected second TryAcquireDreamLock to skip while locked: ok=%v err=%v", ok2, err2)
	}
	unlock()

	if _, err := st.AppendEpisode(memory.EpisodeInput{ID: "ep-1", Family: "tiling", Verdict: "GAIN", Summary: "win 1"}); err != nil {
		t.Fatal(err)
	}
	should, wm, err := ShouldAutoDream(st)
	if err != nil || !should {
		t.Fatalf("expected ShouldAutoDream=true for new eligible episode: should=%v err=%v", should, err)
	}
	if _, _, err := st.RebuildL0Index(20); err != nil {
		t.Fatal(err)
	}
	if err := WriteDreamWatermark(st.Root, wm); err != nil {
		t.Fatal(err)
	}
	should2, _, err := ShouldAutoDream(st)
	if err != nil || should2 {
		t.Fatalf("expected ShouldAutoDream=false when watermark matches: should=%v err=%v", should2, err)
	}
	if _, err := st.AppendEpisode(memory.EpisodeInput{ID: "ep-2", Family: "tiling", Verdict: "GAIN", Summary: "win 2"}); err != nil {
		t.Fatal(err)
	}
	should3, _, err := ShouldAutoDream(st)
	if err != nil || !should3 {
		t.Fatalf("expected ShouldAutoDream=true after new episode: should=%v err=%v", should3, err)
	}
}
