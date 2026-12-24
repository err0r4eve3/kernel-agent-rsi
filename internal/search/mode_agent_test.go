package search

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestAgentModeWhiteBoxLineageCheckoutSweepDropoutAndEpochReset(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	cfg.Cases = []int{1, 2}
	cfg.OrchestratorMode = "agent"
	cfg.Budget = 5
	cfg.ShortBudget = true
	cfg.EnableDropout = true
	cfg.SkipT0 = false
	cfg.SkipChampionConfirm = false

	kbs, err := kb.Load("../../kb")
	if err != nil {
		t.Fatalf("kb.Load: %v", err)
	}
	cfg.KBStore = kbs

	db, err := store.Open(filepath.Join(tmp, "karsi.sqlite"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	cfg.Store = db
	cfg.CampaignID = "agent-wb"
	if err := db.EnsureCampaign(context.Background(), cfg.CampaignID, "Agent WhiteBox"); err != nil {
		t.Fatal(err)
	}
	if err := db.ApplyPlaybookDeltas(context.Background(), []store.PlaybookDelta{{
		Action:  "add",
		ID:      "pb-test-tile",
		Scope:   cfg.CampaignID,
		Section: "technique-card",
		Content: "Reduce loop work constant A while preserving kernel return semantics",
	}}); err != nil {
		t.Fatal(err)
	}

	// Build a 2-hunk improved source: hunk 1 gives real speedup (A 40 -> A 8), hunk 2 is a removable comment hunk.
	twoHunkWinner := strings.Replace(lifecycleCtrl, "A 40", "A 8", 1) + "\n/* removable-parasitic-hunk */\n"
	slowBranch1 := strings.Replace(lifecycleCtrl, "A 40", "A 95", 1)
	slowBranch2 := strings.Replace(lifecycleCtrl, "A 40", "A 110", 1)
	nearMissStone := strings.Replace(lifecycleCtrl, "A 40", "A 42", 1)

	var call atomic.Int32
	var sawEpoch2 atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := call.Add(1)
		var reqBody struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&reqBody)
		for _, m := range reqBody.Messages {
			if m.Role == "user" && strings.Contains(m.Content, "Agent Search Epoch 2") {
				sawEpoch2.Store(true)
			}
		}

		replyTool := func(name string, args any) {
			ab, _ := json.Marshal(args)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []any{map[string]any{
					"finish_reason": "tool_calls",
					"message": map[string]any{
						"role": "assistant",
						"tool_calls": []any{map[string]any{
							"id":       "tc_" + string(rune('a'+n)),
							"type":     "function",
							"function": map[string]any{"name": name, "arguments": string(ab)},
						}},
					},
				}},
				"usage": map[string]any{"prompt_tokens": 200, "cached_tokens": 120, "completion_tokens": 40, "reasoning_tokens": 15, "total_tokens": 240},
			})
		}

		switch n {
		case 1:
			replyTool("list_archive", map[string]any{})
		case 2:
			replyTool("lint_and_check_patch", map[string]any{
				"candidate_source": twoHunkWinner,
				"family":           "tiling-smem",
				"hypothesis":       "cut A from 40 to 8",
				"evidence_refs":    []string{"pb-test-tile", "karsi::generic.triton.flash-attention.split-kv"},
			})
		case 3:
			replyTool("quick_eval", map[string]any{})
		case 4:
			// Verify black-box promotion without hypothesis is rejected deterministically.
			replyTool("promote_candidate", map[string]any{"mechanism_tag": "tiling-smem", "hypothesis": ""})
		case 5:
			replyTool("promote_candidate", map[string]any{
				"mechanism_tag": "tiling-smem",
				"hypothesis":    "cut A from 40 to 8 based on tile latency",
				"evidence_refs": []string{"pb-test-tile", "karsi::generic.triton.flash-attention.split-kv"},
			})
		case 6:
			// Model voluntarily branches back to root (must reset lastFam/lastHyp/lastRefs).
			replyTool("checkout_parent", map[string]any{"node_id": "root"})
		case 7:
			replyTool("lint_and_check_patch", map[string]any{"candidate_source": slowBranch1})
		case 8:
			replyTool("quick_eval", map[string]any{})
		case 9:
			replyTool("promote_candidate", map[string]any{
				"mechanism_tag": "bad-idea-1",
				"hypothesis":    "test A=95 slowdown",
				"evidence_refs": []string{"bad-ref"},
			})
		case 10:
			replyTool("checkout_parent", map[string]any{"node_id": "root"})
		case 11:
			replyTool("lint_and_check_patch", map[string]any{"candidate_source": slowBranch2})
		case 12:
			replyTool("promote_candidate", map[string]any{
				"mechanism_tag": "bad-idea-2",
				"hypothesis":    "test A=110 slowdown",
			})
		case 13:
			// Now in Epoch 2: branch from root to test a near-miss structural stepping stone (-2% vs root).
			replyTool("checkout_parent", map[string]any{"node_id": "root"})
		case 14:
			replyTool("lint_and_check_patch", map[string]any{"candidate_source": nearMissStone})
		case 15:
			replyTool("promote_candidate", map[string]any{
				"mechanism_tag":        "refactor-stone",
				"hypothesis":           "stage structural layout refactor within staging tolerance",
				"stage_stepping_stone": true,
			})
		case 16:
			// Delegate discrete knob sweep on C without promoting afterward, then call finish_search
			// to verify !doneRequested prevents an unwanted post-finish promotion.
			replyTool("sweep_knobs", map[string]any{
				"params":     map[string]any{"C": []string{"20", "10"}},
				"strategy":   "grid",
				"max_trials": 2,
			})
		default:
			replyTool("finish_search", map[string]any{"summary": "converged"})
		}
	}))
	defer srv.Close()

	cfg.OrchestrateClient = gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {
			Name:          "strong_proposer",
			BaseURL:       srv.URL,
			Model:         "agent-test-model",
			AllowNoAPIKey: true,
		},
	})
	cfg.Proposer = nil

	sum, err := RunOptimize(context.Background(), cfg)
	if err != nil {
		t.Fatalf("RunOptimize(agent) failed: %v", err)
	}
	if sum.Best == nil || sum.Best.ID == "root" || !sum.Telemetry.ChampionConfirmed {
		t.Fatalf("expected confirmed non-root champion, got best=%+v confirmed=%v", sum.Best, sum.Telemetry.ChampionConfirmed)
	}
	if !sawEpoch2.Load() || sum.Telemetry.AgentEpochResets < 1 {
		t.Fatalf("expected stagnation Epoch Reset to fire, sawEpoch2=%v resets=%d", sawEpoch2.Load(), sum.Telemetry.AgentEpochResets)
	}
	if sum.Telemetry.StagedCandidates < 1 {
		t.Fatalf("expected stage_stepping_stone=true to stage near-miss candidate, got %d", sum.Telemetry.StagedCandidates)
	}
	if sum.Telemetry.AutotuneTrials < 2 {
		t.Fatalf("expected sweep_knobs to run >= 2 zero-LLM trials, got %d", sum.Telemetry.AutotuneTrials)
	}
	if sum.IterationsRun != 4 {
		t.Fatalf("expected finish_search to stop at 4 promotions without post-loop fallback promotion, got %d", sum.IterationsRun)
	}
	if len(sum.DropoutHunks) != 2 {
		t.Fatalf("expected 2 hunk attribution entries from Optimization Dropout, got %+v", sum.DropoutHunks)
	}

	exp, err := ExplainRunDir(cfg.OutputDir)
	if err != nil {
		t.Fatalf("ExplainRunDir failed: %v", err)
	}
	if exp.EpochResets < 1 || len(exp.LineageSteps) < 6 || len(exp.EvidenceStats) < 2 || len(exp.DropoutHunks) != 2 {
		t.Fatalf("unexpected ExplainReport: resets=%d steps=%d ev=%d hunks=%d",
			exp.EpochResets, len(exp.LineageSteps), len(exp.EvidenceStats), len(exp.DropoutHunks))
	}
	if exp.TotalGPUEvalMs <= 0 {
		t.Fatalf("expected positive TotalGPUEvalMs, got %d", exp.TotalGPUEvalMs)
	}
	for _, st := range exp.LineageSteps {
		if st.Kind == "quick_eval" && st.StepID == "qe02" {
			if st.MechanismTag != "general" || len(st.EvidenceRefs) != 0 {
				t.Fatalf("expected checkout_parent to clear previous branch attribution on qe02, got mech=%q refs=%v", st.MechanismTag, st.EvidenceRefs)
			}
		}
	}
	md := exp.Markdown()
	for _, want := range []string{"Lineage & Bucket Waterfall", "Evidence & Knowledge Card Attribution", "Hunk-Level Ablation Net Contribution", "pb-test-tile"} {
		if !strings.Contains(md, want) {
			t.Errorf("ExplainReport.Markdown missing %q:\n%s", want, md)
		}
	}

	bullets, err := db.ListActivePlaybookBullets(context.Background(), cfg.CampaignID, 10)
	if err != nil {
		t.Fatal(err)
	}
	foundBumped := false
	for _, b := range bullets {
		if b.ID == "pb-test-tile" && b.HelpfulCount >= 2 && b.HarmfulCount == 0 {
			foundBumped = true
		}
	}
	if !foundBumped {
		t.Fatalf("expected cited pb-test-tile helpful_count >= 2 after verified win, got %+v", bullets)
	}
}
