package search

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestZeroRecompileSchedulePlanEvaluatesUniqueQueuesOnce(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer vc.Close()

	l0 := uint32(0)
	graph := verify.TaskGraphSpec{
		Workers: 2,
		Tasks: []verify.TaskNode{
			{ID: 0, Opcode: 10, Layer: &l0, NominalBytes: 8_000_000},
			{ID: 1, Opcode: 20, Layer: &l0, NominalBytes: 2_000_000},
			{ID: 2, Opcode: 30, Layer: &l0, NominalBytes: 4_000_000, Parents: []int{1}},
			{ID: 3, Opcode: 30, Layer: &l0, NominalBytes: 4_000_000, Parents: []int{1}},
		},
	}

	bw := 1000.0
	res, err := RunSchedulePlan(SchedulePlanConfig{
		Verifier:      vc,
		Graph:         graph,
		InitialQueues: [][]int{{0, 1}, {2, 3}},
		CostSpec: verify.CostTableSpec{
			Base: "bytes",
			Global: map[string][]float64{
				"20": {1.0, 1.0, 5.0}, // 1.0 appears twice -> duplicate queue skipped!
			},
		},
		BandwidthGBPS: &bw,
	})
	if err != nil {
		t.Fatalf("RunSchedulePlan: %v", err)
	}
	if res.Grid.DuplicatesSkipped < 1 {
		t.Fatalf("expected >=1 duplicate skipped, got %+v", res.Grid)
	}
}

func TestComputeCampaignEfficiencySiemensTurnsMetrics(t *testing.T) {
	dir := t.TempDir()
	sessDir := filepath.Join(dir, "sessions")
	if err := os.MkdirAll(sessDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// Simulate 1 Claude Code session (4 turns, 5 tool_use calls) and 1 Codex CLI session (2 turns, 3 mcp_tool_call items).
	log1 := filepath.Join(sessDir, "001.log")
	if err := os.WriteFile(log1, []byte(
		`{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use"}]}}`+"\n"+
			`{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use"},{"type":"tool_use"}]}}`+"\n"+
			`{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use"}]}}`+"\n"+
			`{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use"}]}}`+"\n",
	), 0o644); err != nil {
		t.Fatal(err)
	}
	log2 := filepath.Join(sessDir, "002.log")
	if err := os.WriteFile(log2, []byte(
		`{"type":"item.completed","item":{"type":"mcp_tool_call"}}`+"\n"+
			`{"type":"turn.completed"}`+"\n"+
			`{"type":"item.completed","item":{"type":"mcp_tool_call"}}`+"\n"+
			`{"type":"item.completed","item":{"type":"command_execution"}}`+"\n"+
			`{"type":"turn.completed"}`+"\n",
	), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(sessDir, "sessions.jsonl"), []byte(
		`{"session":1,"agent":"claude","submissions":2,"log":"001.log"}`+"\n"+
			`{"session":2,"agent":"codex","submissions":1,"log":"002.log"}`+"\n",
	), 0o644); err != nil {
		t.Fatal(err)
	}

	subs := []store.Submission{
		{ID: "s1", Purpose: "quick", State: store.SubmissionDone, ResultJSON: `{"verdict":"REJECTED_T0","error_stage":"t0_lint"}`},
		{ID: "s1b", Purpose: "score", State: store.SubmissionDone, ResultJSON: `{"verdict":"CHECK_MEASUREMENT"}`},
		{ID: "s_ablate", Purpose: "ablate", State: store.SubmissionDone, ResultJSON: `{"verdict":"ABLATION_TIMED"}`},
		{ID: "s2", Purpose: "quick", State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_FASTER"}`},
		{ID: "s3", Purpose: "score", State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN"}`},
		{ID: "s4", Purpose: "score", State: store.SubmissionInfra, Reason: "GPU busy"},
		{ID: "c1", Purpose: store.PurposeConfirm, State: store.SubmissionDone, ResultJSON: `{"champion":"s3"}`},
	}

	eff := ComputeCampaignEfficiency(dir, subs)
	if eff == nil {
		t.Fatal("expected non-nil efficiency summary")
	}
	if eff.SessionsRun != 2 || eff.AgentTurns != 6 || eff.ToolCalls != 8 {
		t.Fatalf("unexpected session/turn/tool counts: %+v", eff)
	}
	if eff.TotalSubmissions != 4 || eff.AblateSubmissions != 1 || eff.ValidTimedSubmissions != 2 || eff.RejectedSubmissions != 2 || eff.InfraOrVoidSubmissions != 1 {
		t.Fatalf("unexpected submission counts: %+v", eff)
	}
	if eff.TurnsPerValidSubmit == nil || *eff.TurnsPerValidSubmit != 3.0 {
		t.Fatalf("expected turns_per_valid_submit=3.0 (6 turns / 2 valid submits), got %v", eff.TurnsPerValidSubmit)
	}
}

// TestOnlyAKnownVerdictCountsAsAValidTiming: an empty or unknown result says nothing about a timing.
func TestOnlyAKnownVerdictCountsAsAValidTiming(t *testing.T) {
	t.Parallel()
	done := func(result string) store.Submission {
		return store.Submission{ID: "s", Purpose: "score", State: store.SubmissionDone, ResultJSON: result}
	}
	eff := ComputeCampaignEfficiency(t.TempDir(), []store.Submission{
		done(`{"verdict":"GAIN"}`), done(``), done(`{}`), done(`{"verdict":"A_NEW_NAME"}`), done(`{"verdict":"INCORRECT"}`),
	})
	if eff.TotalSubmissions != 5 || eff.ValidTimedSubmissions != 1 || eff.RejectedSubmissions != 1 {
		t.Errorf("total %d, valid %d, rejected %d; want 5, 1, 1", eff.TotalSubmissions, eff.ValidTimedSubmissions, eff.RejectedSubmissions)
	}
}
