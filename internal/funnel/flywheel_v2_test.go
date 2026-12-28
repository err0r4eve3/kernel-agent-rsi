package funnel

import (
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRecordEpisodeWritesPhysicalAndEpistemicMetadata(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	ms, err := memory.Open(filepath.Join(t.TempDir(), "mem"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer ms.Close()

	nRegs := 192
	nSpills := 256
	smem := int64(32768)
	cfg := &ScreenConfig{
		MemoryStore:   ms,
		EpisodeID:     "ep-funnel-meta",
		SubmissionID:  "sub-42",
		CampaignID:    "camp-7",
		Task:          "ops/mla_paged_decode/baseline.py",
		Hypothesis:    "Test larger BLOCK_N tile",
		Confirmed:     false,
		Family:        "tiling",
		ControlPath:   "ops/mla_paged_decode/baseline.py",
		CandidatePath: "ops/mla_paged_decode/cand.py",
		Cases:         []int{1, 2},
		ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
	}
	rep := &ScreenReport{
		StageReached: "T2",
		Passed:       true,
		NRegs:        &nRegs,
		NSpills:      &nSpills,
		SharedBytes:  &smem,
	}
	recordEpisodeIfEnabled(cfg, rep, "ctrl\n", "cand\n", nil)

	if rep.EpisodeRecorded != "ep-funnel-meta" {
		t.Fatalf("expected recorded episode ep-funnel-meta, got %q", rep.EpisodeRecorded)
	}
	hits, err := ms.RecallWithOptions("register spill n_spills", memory.RecallOptions{Arch: "gfx1100", Limit: 5})
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, h := range hits {
		if h.ID == "ep-funnel-meta" {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected ep-funnel-meta to match 'register spill n_spills', got %+v", hits)
	}
	ep, ok, err := ms.GetEpisode("ep-funnel-meta")
	if err != nil || !ok {
		t.Fatalf("GetEpisode failed: ok=%v err=%v", ok, err)
	}
	if ep.Metadata[memory.MetaTask] != "mla_paged_decode" ||
		ep.Metadata[memory.MetaCampaignID] != "camp-7" ||
		ep.Metadata[memory.MetaConfirmed] != "false" ||
		ep.Metadata[memory.MetaNRegs] != "192" ||
		ep.Metadata[memory.MetaNSpills] != "256" ||
		ep.Metadata[memory.MetaSharedBytes] != "32768" ||
		ep.Content != "Test larger BLOCK_N tile" {
		t.Fatalf("unexpected episode metadata/content: meta=%+v content=%q", ep.Metadata, ep.Content)
	}
}
