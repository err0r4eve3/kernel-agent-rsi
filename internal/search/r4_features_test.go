package search

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestBestFallbackForConfirmRescueLogic(t *testing.T) {
	a := NewArchive(Strategy("map-elites"), 4, 1, 0)
	a.Record(Candidate{ID: "root", Valid: true, Verdict: "CONTROL_ONLY", SpeedupPct: 0}, "root")
	a.Record(Candidate{
		ID: "noisy-bad", Valid: false, Verdict: "NOISY", SpeedupPct: 40,
		CaseVerdicts: map[int]string{1: "GAIN", 2: "REGRESSION"},
	}, "bad")
	a.Record(Candidate{
		ID: "noisy-good", Valid: false, Verdict: "NOISY", SpeedupPct: 35.2,
		CaseVerdicts: map[int]string{1: "GAIN", 2: "GAIN", 3: "NOISY"},
	}, "good")
	fb := a.BestFallbackForConfirm()
	if fb == nil || fb.ID != "noisy-good" {
		t.Fatalf("expected noisy-good fallback candidate, got %+v", fb)
	}
}

func TestRunOptimizeAcceptsToolLoopWithoutDirectProposer(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "stop",
				"message": map[string]any{
					"role":    "assistant",
					"content": "{\"hypothesis\":\"tune\",\"family\":\"tiling\",\"edits\":[{\"search\":\"100.0\",\"replace\":\"42.0\"}]}",
				},
			}},
			"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
		})
	}))
	defer srv.Close()

	cli := buildCLIForSearch(t)
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "kernel.json")
	if err := os.WriteFile(ctrl, []byte(`{"latency_us": 100.0, "jitter_pct": 0.2, "correct": true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
		"fast_worker":     {Name: "fast_worker", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
		"repairer":        {Name: "repairer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
	})
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1},
		Budget:            1,
		OutputDir:         dir,
		Adapter:           &adapter.Runner{BridgeCmd: []string{cli, "adapter-synthetic"}},
		Verifier:          v,
		UseToolMicroLoop:  true,
		OrchestrateClient: cl,
		MaxToolTurns:      1,
		PairedProcs:       4,
		PairedSamples:     4,
		FlushBytes:        1024 * 1024,
	})
	if err != nil {
		t.Fatalf("RunOptimize with UseToolMicroLoop failed: %v", err)
	}
	if sum.Duplicates != 0 || sum.Telemetry.CandidatesEvaluated != 1 {
		t.Fatalf("first tool draft should reach screening once: duplicates=%d evaluated=%d stop=%v", sum.Duplicates, sum.Telemetry.CandidatesEvaluated, sum.StopReason)
	}
	if sum.Best == nil || sum.Best.ID == "root" || !sum.Telemetry.ChampionConfirmed {
		t.Fatalf("synthetic tool draft should pass fresh confirmation: best=%+v", sum.Best)
	}
	if sum.IterationsRun != 1 {
		t.Fatalf("expected 1 iteration run, got %d", sum.IterationsRun)
	}
}

func TestPurePyTorchRootSweepRejected(t *testing.T) {
	r := &optimizeRun{ext: ".py"}
	c := &candidateEval{
		snap: loopSnapshot{
			parentID:     "root",
			parentSource: "import torch\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return x * 2\n",
		},
		prop: ProposalResponse{
			TuneSpace: &TuneSpace{Params: map[string][]string{"BLOCK": {"64", "128"}}},
		},
	}
	res := r.materialize(c)
	if res != attemptRepair {
		t.Fatalf("expected attemptRepair when sweeping pure PyTorch root, got %v", res)
	}
	if !strings.Contains(c.diagTrace, "pure PyTorch root") {
		t.Fatalf("expected diagnostic explaining root sweep rejection, got %q", c.diagTrace)
	}
}

func TestDiffHunksAndRevert(t *testing.T) {
	parent := "a\nb\nc\nd\ne\n"
	cand := "a\nB\nc\nD\ne\n"
	pLines, cLines, hunks := computeDiffHunks(parent, cand)
	if len(hunks) != 2 {
		t.Fatalf("expected 2 hunks, got %d: %+v", len(hunks), hunks)
	}
	rev := revertHunk(pLines, cLines, hunks[1])
	if rev != "a\nB\nc\nd\ne\n" {
		t.Fatalf("unexpected reverted source: %q", rev)
	}
}

func TestBuildToolLoopSystemPromptAvoidsJSONAndSingleVariableRules(t *testing.T) {
	p := buildToolLoopSystemPrompt("")
	for _, banned := range []string{"Return ONLY valid JSON", "minimal and single-variable", "Never emit full-file candidate_source"} {
		if strings.Contains(p, banned) {
			t.Fatalf("tool loop system prompt must not contain %q:\n%s", banned, p)
		}
	}
	if !strings.Contains(p, "candidate_source") || !strings.Contains(p, "quick_eval") {
		t.Fatalf("tool loop system prompt missing tool/rewrite guidance:\n%s", p)
	}
}

func TestToolLoopFirstCandidateNotSelfDeduplicatedWithT0Active(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "tool_calls",
				"message": map[string]any{
					"role": "assistant",
					"tool_calls": []any{map[string]any{
						"id":   "call_1",
						"type": "function",
						"function": map[string]any{
							"name":      "lint_and_check_patch",
							"arguments": `{"hypothesis":"rewrite1","family":"fusion","candidate_source":"{\"latency_us\": 42.0, \"jitter_pct\": 0.2, \"correct\": true}"}`,
						},
					}},
				},
			}},
			"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
		})
	}))
	defer srv.Close()

	cli := buildCLIForSearch(t)
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "kernel.json")
	if err := os.WriteFile(ctrl, []byte(`{"latency_us": 100.0, "jitter_pct": 0.2, "correct": true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
		"fast_worker":     {Name: "fast_worker", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
		"repairer":        {Name: "repairer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
	})
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1},
		Budget:            2,
		MaxToolTurns:      1,
		MaxRepairAttempts: 0,
		OutputDir:         dir,
		Adapter:           &adapter.Runner{BridgeCmd: []string{cli, "adapter-synthetic"}},
		Verifier:          v,
		UseToolMicroLoop:  true,
		OrchestrateClient: cl,
		SkipT0:            false,
		PairedProcs:       4,
		PairedSamples:     4,
		FlushBytes:        1024 * 1024,
	})
	if err != nil {
		t.Fatalf("RunOptimize failed: %v", err)
	}
	if sum.Telemetry.CandidatesEvaluated != 1 {
		t.Fatalf("expected exactly 1 evaluation (first accepted, second blocked as duplicate/noop_revert), got evals=%d dups=%d failed_llm=%d",
			sum.Telemetry.CandidatesEvaluated, sum.Duplicates, sum.Telemetry.FailedLLMCalls)
	}
	if sum.Duplicates < 1 && sum.Telemetry.FailedLLMCalls < 1 {
		t.Fatalf("expected second identical candidate to be blocked as duplicate or noop_revert, got dups=%d failed_llm=%d",
			sum.Duplicates, sum.Telemetry.FailedLLMCalls)
	}
}
