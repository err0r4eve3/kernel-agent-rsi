package datarsi

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCodexCachedInputTokensAndMultiStepTreeTurnIndexAndProcessCredit(t *testing.T) {
	t.Parallel()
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
	led := LoadSessionTokenLedger(tmp, 1)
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

func TestParseLatestTurnUsageClaudeAndCodexParity(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()

	// 1. Claude stream-json with 3 assistant turns + cumulative result:
	// ParseLatestTurnUsage must return the last assistant turn (25k), NOT cumulative sum (60k).
	claudeLog := filepath.Join(tmp, "claude.log")
	claudeData := strings.Join([]string{
		`{"type":"assistant","message":{"usage":{"input_tokens":2000,"cache_read_input_tokens":15000,"output_tokens":300}}}`,
		`{"type":"assistant","message":{"usage":{"input_tokens":1000,"cache_read_input_tokens":20000,"output_tokens":400}}}`,
		`{"type":"assistant","message":{"usage":{"input_tokens":500,"cache_read_input_tokens":25000,"output_tokens":250}}}`,
		`{"type":"result","num_turns":3,"usage":{"input_tokens":3500,"cache_read_input_tokens":60000,"output_tokens":950}}`,
	}, "\n") + "\n"
	if err := os.WriteFile(claudeLog, []byte(claudeData), 0o644); err != nil {
		t.Fatal(err)
	}
	cum, ok := ParseSessionLogUsage(claudeLog)
	if !ok || cum.CacheReadTokens != 60000 || cum.UncachedInputTokens != 3500 || cum.OutputTokens != 950 {
		t.Fatalf("unexpected Claude cumulative usage: ok=%v %+v", ok, cum)
	}
	last, ok := ParseLatestTurnUsage(claudeLog)
	if !ok || last.CacheReadTokens != 25000 || last.UncachedInputTokens != 500 || last.OutputTokens != 250 {
		t.Fatalf("unexpected Claude latest-turn usage: ok=%v %+v", ok, last)
	}

	// 2. Claude result-only summary with num_turns > 1 divides cumulative tokens to avoid false rollover.
	resOnlyLog := filepath.Join(tmp, "claude-result.log")
	if err := os.WriteFile(resOnlyLog, []byte(`{"type":"result","num_turns":6,"usage":{"input_tokens":6000,"cache_read_input_tokens":180000,"output_tokens":600}}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	resLast, ok := ParseLatestTurnUsage(resOnlyLog)
	if !ok || resLast.CacheReadTokens != 30000 || resLast.UncachedInputTokens != 1000 {
		t.Fatalf("expected result-only num_turns=6 average 30k cache_read, got ok=%v %+v", ok, resLast)
	}

	// 3. Codex turn.completed embeds cached_input_tokens inside input_tokens.
	codexLog := filepath.Join(tmp, "codex.log")
	codexData := strings.Join([]string{
		`{"type":"turn.completed","usage":{"input_tokens":50000,"cached_input_tokens":40000,"output_tokens":200}}`,
		`{"type":"turn.completed","usage":{"input_tokens":120000,"cached_input_tokens":112000,"output_tokens":500}}`,
	}, "\n") + "\n"
	if err := os.WriteFile(codexLog, []byte(codexData), 0o644); err != nil {
		t.Fatal(err)
	}
	codexLast, ok := ParseLatestTurnUsage(codexLog)
	if !ok || codexLast.UncachedInputTokens != 8000 || codexLast.CacheReadTokens != 112000 || codexLast.OutputTokens != 500 {
		t.Fatalf("unexpected Codex latest-turn usage: ok=%v %+v", ok, codexLast)
	}
}
