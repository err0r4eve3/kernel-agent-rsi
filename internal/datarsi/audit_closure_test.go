package datarsi

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCodexCachedInputTokensAndMultiStepTreeTurnIndexAndProcessCredit(t *testing.T) {
	ctx := context.Background()
	tmp := t.TempDir()

	// 1. Codex turn.completed embeds cached_input_tokens inside input_tokens.
	// 10,000 input_tokens with 9,000 cached_input_tokens + 100 output_tokens:
	// uncached=1000, cacheRead=9000 -> billed = 1000 + 0.10*9000 + 3*100 = 2200 (not 13,200!).
	sessDir := filepath.Join(tmp, "sessions")
	if err := os.MkdirAll(sessDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Intentionally omit sessions.jsonl to also verify orphan .log recovery!
	codexLine := `{"type":"turn.completed","usage":{"input_tokens":10000,"cached_input_tokens":9000,"output_tokens":100}}` + "\n"
	if err := os.WriteFile(filepath.Join(sessDir, "001.log"), []byte(codexLine), 0o644); err != nil {
		t.Fatal(err)
	}
	led := computeSessionTokenLedger(tmp, 1)
	if led == nil {
		t.Fatal("expected orphan 001.log to be recovered into SessionTokenLedger")
	}
	if led.UncachedInputTokens != 1000 || led.CacheReadTokens != 9000 || led.OutputTokens != 100 {
		t.Fatalf("unexpected Codex token split: %+v", led)
	}
	if led.BilledEquivalentTokens != 2200 {
		t.Fatalf("expected BilledEquivalentTokens=2200, got %.2f", led.BilledEquivalentTokens)
	}

	// 2. Multi-step tree lineage must compute ascending TurnIndex (0, 1, 2, 3) and persist ProcessCredit.
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	steps := []Trajectory{
		{EpisodeID: "c1:root", CampaignID: "c1", Verdict: "CONTROL_ONLY"},
		{EpisodeID: "c1-s0001", CampaignID: "c1", SubmissionID: "c1-s0001", ParentID: "c1:root", Verdict: "COMPILE_ERROR", DiffHunk: "+int x = 1;"},
		{EpisodeID: "c1-s0002", CampaignID: "c1", SubmissionID: "c1-s0002", ParentID: "c1-s0001", Verdict: "REGRESSION", SpeedupPct: -2.0, DiffHunk: "+int x = 2;"},
		{EpisodeID: "c1-s0003", CampaignID: "c1", SubmissionID: "c1-s0003", ParentID: "c1-s0002", Verdict: "GAIN", SpeedupPct: 25.0, DiffHunk: "+int x = 4;"},
	}
	rep, err := IngestTrajectories(ctx, db, steps, IngestOptions{CampaignID: "c1", ArchTag: "xcore1500"})
	if err != nil {
		t.Fatalf("IngestTrajectories: %v", err)
	}
	if rep.CompileRecov < 1 {
		t.Fatalf("expected multi-step compile recovery to be detected, got %+v", rep)
	}
	got, err := ListTrajectories(ctx, db, "c1")
	if err != nil {
		t.Fatalf("ListTrajectories: %v", err)
	}
	turnByID := map[string]int{}
	creditByID := map[string]float64{}
	for _, tr := range got {
		turnByID[tr.EpisodeID] = tr.TurnIndex
		creditByID[tr.EpisodeID] = tr.ProcessCredit
	}
	if turnByID["c1-s0001"] != 1 || turnByID["c1-s0002"] != 2 || turnByID["c1-s0003"] != 3 {
		t.Fatalf("expected ascending TurnIndex 1->2->3, got %v", turnByID)
	}
	if creditByID["c1-s0003"] <= 0 {
		t.Fatalf("expected positive persisted ProcessCredit on breakthrough step c1-s0003, got %v", creditByID)
	}
}
