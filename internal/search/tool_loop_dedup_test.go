package search

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestFirstToolDraftReachesConfirmation(t *testing.T) {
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
