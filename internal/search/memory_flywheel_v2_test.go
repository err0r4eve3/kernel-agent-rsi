package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestSettleLockedUpdatesMemoryUsageAndRatchet(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	memDir := filepath.Join(root, "memory")
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	ms, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ms.AppendEpisode(memory.EpisodeInput{
		ID:       "ep-attr",
		Family:   "tiling",
		Verdict:  "GAIN",
		Summary:  "tiling note anchor",
		Metadata: map[string]string{memory.MetaArch: "sm_89", memory.MetaTask: "other_op"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.WriteNote("attr-note", "---\nverified: 2026-12-29\narch: sm_89\nsources:\n  - ep-attr\nsummary: Attributed note\n---\n\n# Attributed Note\nBody.\n", verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	_ = ms.Close()

	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	ctx := context.Background()
	campDir := filepath.Join(root, "c-attr")
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfgJSON, _ := json.Marshal(CampaignSpec{Optimize: OptimizeConfig{MemoryRoot: memDir}})
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-attr", Name: "c-attr", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c-attr",
		BaselineSHA256: "base-sha",
		ConfigJSON:     string(cfgJSON),
	}); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: root}
	o := &openCampaign{
		Ledger: &campaign.Ledger{DB: db, ID: "c-attr", Dir: campDir},
		spec:   CampaignSpec{Optimize: OptimizeConfig{MemoryRoot: memDir}},
	}
	st := &sessionAttributionState{
		CreditedSHAs:       map[string]bool{},
		QuickTentativeRefs: map[string][]string{},
	}

	// Settle a GAIN submission citing note:attr-note and ep:ep-attr.
	sub1 := store.Submission{
		ID:           "s1",
		CampaignID:   "c-attr",
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		SourceSHA256: "sha-gain",
		CasesJSON:    "[1]",
		DedupKey:     "k1",
		EvidenceRefs: []string{"note:attr-note", "ep:ep-attr"},
		ResultJSON:   `{"verdict":"GAIN","gain_vs_baseline_pct":12.0,"gain_vs_parent_pct":12.0}`,
	}
	if _, _, err := db.ReserveSubmission(ctx, sub1); err != nil {
		t.Fatal(err)
	}
	svc.settleLocked(ctx, o, sub1, st, "GAIN", "T2")

	// Settle a harmful COMPILE_ERROR submission citing note:attr-note.
	sub2 := store.Submission{
		ID:           "s2",
		CampaignID:   "c-attr",
		Purpose:      campaign.PurposeScore,
		State:        store.SubmissionDone,
		SourceSHA256: "sha-fail",
		CasesJSON:    "[1]",
		DedupKey:     "k2",
		EvidenceRefs: []string{"note:attr-note"},
		ResultJSON:   `{"verdict":"COMPILE_ERROR","stage":"compile"}`,
	}
	if _, _, err := db.ReserveSubmission(ctx, sub2); err != nil {
		t.Fatal(err)
	}
	svc.settleLocked(ctx, o, sub2, st, "COMPILE_ERROR", "compile")

	ms2, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	stats, err := ms2.UsageStats()
	_ = ms2.Close()
	if err != nil {
		t.Fatal(err)
	}
	if stats["note:attr-note"].HelpfulCount != 1 || stats["note:attr-note"].HarmfulCount != 1 {
		t.Fatalf("unexpected usage stats for note:attr-note: %+v", stats["note:attr-note"])
	}
	if stats["ep:ep-attr"].HelpfulCount != 1 {
		t.Fatalf("unexpected usage stats for ep:ep-attr: %+v", stats["ep:ep-attr"])
	}
	poolBytes, err := os.ReadFile(store.RatchetPoolPath(store.RSIDir(root)))
	if err != nil {
		t.Fatalf("expected ratchet_pool.json: %v", err)
	}
	if !strings.Contains(string(poolBytes), `"note:attr-note"`) {
		t.Fatalf("expected note:attr-note in ratchet_pool.json, got %s", poolBytes)
	}

	// Push note:attr-note past DefaultRatchetMinTrials with harmful outcomes to trigger real eviction.
	for i := 3; i <= 20; i++ {
		sf := store.Submission{
			ID:           fmt.Sprintf("s%d", i),
			CampaignID:   "c-attr",
			Purpose:      campaign.PurposeScore,
			State:        store.SubmissionDone,
			SourceSHA256: fmt.Sprintf("sha-fail-%d", i),
			CasesJSON:    "[1]",
			DedupKey:     fmt.Sprintf("k%d", i),
			EvidenceRefs: []string{"note:attr-note"},
			ResultJSON:   `{"verdict":"COMPILE_ERROR","stage":"compile"}`,
		}
		if _, _, err := db.ReserveSubmission(ctx, sf); err != nil {
			t.Fatal(err)
		}
		svc.settleLocked(ctx, o, sf, st, "COMPILE_ERROR", "compile")
	}
	evicted, _ := kb.LoadRatchetFilter(store.RSIDir(root))
	if !evicted["note:attr-note"] {
		t.Fatalf("expected note:attr-note evicted into ratchet_evicted.json, got %+v", evicted)
	}
	ms3, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	afterHits, err := ms3.RecallWithOptions("Attributed note", memory.RecallOptions{Arch: "sm_89", ExcludedIDs: evicted})
	_ = ms3.Close()
	if err != nil {
		t.Fatal(err)
	}
	for _, h := range afterHits {
		if h.ID == "attr-note.md" {
			t.Fatalf("evicted note:attr-note still returned after real settleLocked eviction: %+v", afterHits)
		}
	}
}

func TestCampaignRunConfigPreservesTaskAndRelatedEpisodesEnforceHoldout(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	opDir := filepath.Join(dir, "chunk_delta_rule_output")
	if err := os.MkdirAll(opDir, 0o755); err != nil {
		t.Fatal(err)
	}
	origCtrl := filepath.Join(opDir, "reference.py")
	if err := os.WriteFile(origCtrl, []byte("def run(x): return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	ledger := &campaign.Ledger{ID: "h29-cdro-r1", Dir: filepath.Join(dir, "camp")}
	sha := "bd6fe9b4923da379508ebf3f987258fe1083f1e6cd25bc86e2433e0a4b22d6a8"
	rcfg := campaignRunConfig(OptimizeConfig{ControlPath: origCtrl}, ledger, sha)
	if rcfg.taskName != "chunk_delta_rule_output" {
		t.Fatalf("expected canonical taskName chunk_delta_rule_output preserved across sealed ControlPath rewrite, got %q (ControlPath=%q)", rcfg.taskName, rcfg.ControlPath)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	memDir := filepath.Join(dir, "memory")
	ms, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	for _, ep := range []memory.EpisodeInput{
		{ID: "ep-same-task", Family: "fusion", Verdict: "GAIN", Summary: "cdro same-task spill fix", Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "chunk_delta_rule_output"}},
		{ID: "ep-no-arch", Family: "fusion", Verdict: "GAIN", Summary: "untagged arch spill fix", Metadata: map[string]string{memory.MetaTask: "other_op"}},
		{ID: "ep-evicted", Family: "fusion", Verdict: "GAIN", Summary: "evicted gfx1100 spill fix", Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "other_op"}},
		{ID: "ep-valid-cross", Family: "fusion", Verdict: "GAIN", Summary: "valid cross-task gfx1100 spill fix", Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "dsa_sparse_attention"}},
	} {
		if _, err := ms.AppendEpisode(ep); err != nil {
			t.Fatal(err)
		}
	}
	_ = ms.Close()

	rel := matchRelatedEpisodes(memDir, "rx7900xtx-gfx1100", "chunk_delta_rule_output", "", "fusion", "spill fix", map[string]bool{"ep:ep-evicted": true}, 5)
	if len(rel) != 1 || rel[0].ID != "ep-valid-cross" {
		t.Fatalf("expected only ep-valid-cross after arch/holdout/ratchet filtering, got %+v", rel)
	}
}

func TestTeamDeltaSuppressesInternalSelfEchoAndKnobSweepDominatedPivot(t *testing.T) {
	t.Parallel()
	campDir := filepath.Join(t.TempDir(), "h29-cdro-r1")
	wsDir := filepath.Join(t.TempDir(), "ws_agent")
	if err := os.MkdirAll(filepath.Join(campDir, "sources"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(wsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	wsFile := filepath.Join(wsDir, "cand1.py")
	internalFile := filepath.Join(campDir, "sources", "promoted.py")

	// 1) Quick submission from agent workspace initializes cursor.
	registerSubmissionIntent(campDir, "", wsFile, store.Submission{ID: "s0001"}, false)
	rep1 := &SubmissionReply{NextState: &SubmissionNextState{ParentID: "root"}}
	recordAndCollectTeamDelta(campDir, "", wsFile, store.Submission{
		ID: "s0001", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, Family: "tiling",
		ResultJSON: `{"verdict":"PASS_FASTER"}`,
	}, harness.DefaultHintPolicy(), rep1)

	// 2) Auto-promoted score submission runs on internal <campDir>/sources/promoted.py with ParentID="s0001".
	registerSubmissionIntent(campDir, "", internalFile, store.Submission{ID: "s0002"}, false)
	rep2 := &SubmissionReply{NextState: &SubmissionNextState{ParentID: "s0002", BestID: "s0002", BestGainPct: 81.2}}
	recordAndCollectTeamDelta(campDir, "", internalFile, store.Submission{
		ID: "s0002", ParentID: "s0001", Purpose: campaign.PurposeScore, State: store.SubmissionDone, Family: "tiling",
		ResultJSON: `{"verdict":"GAIN"}`,
	}, harness.DefaultHintPolicy(), rep2)

	// 3) Next submission from the SAME agent workspace must NOT receive a self-echo "Peer promoted s0002".
	rep3 := &SubmissionReply{NextState: &SubmissionNextState{ParentID: "s0002", BestID: "s0002", BestGainPct: 81.2}}
	recordAndCollectTeamDelta(campDir, "", wsFile, store.Submission{
		ID: "s0003", ParentID: "s0002", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, Family: "tiling",
		ResultJSON: `{"verdict":"PASS_SLOWER"}`,
	}, harness.DefaultHintPolicy(), rep3)
	if len(rep3.NextState.TeamDelta) != 0 {
		t.Fatalf("expected 0 self-echo team_delta items in single-workspace campaign, got %v", rep3.NextState.TeamDelta)
	}

	// 4) Dominated pre-sweep parent s0004 (tiling, +81.2%) must NOT be suggested as ArchivePivot over s0005 (knob_sweep, +82.5%).
	s4Src := filepath.Join(wsDir, "s4.py")
	s5Src := filepath.Join(wsDir, "s5.py")
	_ = os.WriteFile(s4Src, []byte("def k():\n    num_warps = 8\n    return num_warps\n"), 0o644)
	_ = os.WriteFile(s5Src, []byte("def k():\n    num_warps = 4\n    return num_warps\n"), 0o644)
	arch := NewArchive(StrategyMAPElites, 2, 2, 4)
	c4 := &Candidate{ID: "s0004", ParentID: "root", Family: "tiling", Valid: true, Verdict: "GAIN", SpeedupPct: 81.23, SourcePath: s4Src, CaseLatenciesUs: map[int]float64{1: 42.0, 2: 210.0}}
	c5 := &Candidate{ID: "s0005", ParentID: "s0004", Family: "knob_sweep", Valid: true, Verdict: "GAIN", SpeedupPct: 82.51, SourcePath: s5Src, CaseLatenciesUs: map[int]float64{1: 39.0, 2: 195.0}}
	arch.All = append(arch.All, c4, c5)
	arch.rebuildDerived()
	piv := selectHeterogeneousArchivePivot(arch, []int{1, 2}, 3, 2)
	if piv != nil && piv.ParentID == "s0004" {
		t.Fatalf("dominated pre-sweep parent s0004 must not be suggested as heterogeneous pivot: %+v", piv)
	}
}
