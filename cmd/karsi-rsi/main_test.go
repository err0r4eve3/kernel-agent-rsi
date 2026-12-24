package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCLIFlywheelEndToEnd(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "rsi.sqlite")
	stateDir := filepath.Join(tmp, "state")
	liveDir := filepath.Join(tmp, "live")
	outDir := filepath.Join(tmp, "out")
	sumPath := filepath.Join(tmp, "summary.json")

	raw := `{
		"strategy": "map-elites",
		"candidates": [
			{"id":"root","family":"baseline","verdict":"CONTROL_ONLY","speedup_pct":0,"valid":true,"case_verdicts":{"1":"CONTROL_ONLY"}},
			{"id":"it01-r0","parent_id":"root","family":"tiling-smem","verdict":"GAIN","speedup_pct":28.5,"valid":true,"case_verdicts":{"1":"GAIN"}}
		]
	}`
	if err := os.WriteFile(sumPath, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"flywheel", "--db", dbPath, "--campaign", "cli-test", "--state-dir", stateDir, "--live-dir", liveDir, "--out-dir", outDir, "--summaries", sumPath, "--run-id", "cli-fw-1"}); err != nil {
		t.Fatalf("flywheel CLI failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "flywheel-report.json")); err != nil {
		t.Fatalf("expected flywheel-report.json: %v", err)
	}
	if err := run([]string{"rollback", "--kind", "harness", "--db", dbPath, "--state-dir", stateDir, "--live-dir", liveDir, "--run-id", "cli-fw-1"}); err != nil {
		t.Fatalf("rollback --kind harness --db CLI failed: %v", err)
	}
	if err := run([]string{"rollback", "--kind", "harness", "--db", dbPath, "--state-dir", stateDir, "--live-dir", liveDir, "--run-id", "nonexistent-hv"}); err == nil {
		t.Fatalf("expected rollback --db to reject unknown harness version")
	}

	// Verify CLI `karsi-rsi ingest` directly against SQLite campaign_submissions without --summaries.
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	ctx := t.Context()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "cli-ledger", State: "active"}); err != nil {
		db.Close()
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "cli-ledger", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: "b0",
	}); err != nil {
		db.Close()
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "cli-ledger", DedupKey: "dk1", Purpose: "score", ParentID: "root", SourceSHA256: "s1", SourceExt: ".py", Family: "split_kv",
	})
	if err != nil {
		db.Close()
		t.Fatal(err)
	}
	_, _ = db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":22.0,"weighted_sol":0.71}`,
	})
	conf, _, _ := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "cli-ledger", DedupKey: "dk2", Purpose: store.PurposeConfirm, ParentID: sub.ID, SourceSHA256: "s1", SourceExt: ".py",
	})
	_, _ = db.FinishSubmission(ctx, conf.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, ResultJSON: `{"verdict":"CONFIRMED","champion":"` + sub.ID + `","gain_vs_baseline_pct":21.8}`,
	})
	_ = db.Close()
	if err := run([]string{"ingest", "--db", dbPath, "--campaign", "cli-ledger"}); err != nil {
		t.Fatalf("ingest campaign_submissions CLI failed: %v", err)
	}
	if err := run([]string{"audit", "--db", dbPath, "--campaign", "cli-test"}); err != nil {
		t.Fatalf("audit CLI failed: %v", err)
	}
	if err := run([]string{"active-context", "--db", dbPath, "--campaign", "cli-test", "--max-bytes", "512"}); err != nil {
		t.Fatalf("active-context CLI failed: %v", err)
	}
	if err := run([]string{"transfer", "--db", dbPath, "--from", "cli-test", "--to", "cli-dst", "--arch", "gfx1100", "--bottleneck", "tiling-smem"}); err != nil {
		t.Fatalf("transfer CLI failed: %v", err)
	}
	if err := run([]string{"rubrics", "--db", dbPath, "--campaign", "cli-test", "--workloads", "sparse_valid,non_unit_stride"}); err != nil {
		t.Fatalf("rubrics CLI failed: %v", err)
	}
	if err := run([]string{"evolve-harness", "--db", dbPath, "--campaign", "cli-test", "--state-dir", stateDir, "--version-id", "hv-cost-cli", "--enforce-cost-gate", "--max-cost-ratio", "1.05", "--improver-tokens", "1000"}); err != nil {
		t.Fatalf("evolve-harness cost gate CLI failed: %v", err)
	}
	mdPath := filepath.Join(tmp, "traj-audit.md")
	if err := run([]string{"audit-trajectory", "--db", dbPath, "--format", "md", "--out", mdPath}); err != nil {
		t.Fatalf("audit-trajectory CLI failed: %v", err)
	}
	if _, err := os.Stat(mdPath); err != nil {
		t.Fatalf("expected trajectory audit markdown file: %v", err)
	}
}

func TestCLIDistillOfflineAndMockGateway(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "rsi.sqlite")
	sumPath := filepath.Join(tmp, "summary.json")
	cardsDet := filepath.Join(tmp, "cards-det")
	cardsLLM := filepath.Join(tmp, "cards-llm")

	raw := `{
		"strategy": "map-elites",
		"candidates": [
			{"id":"root","family":"baseline","verdict":"CONTROL_ONLY","speedup_pct":0,"valid":true,"case_verdicts":{"1":"CONTROL_ONLY"}},
			{"id":"it01-r0","parent_id":"root","family":"split_kv","verdict":"GAIN","speedup_pct":32.0,"valid":true,"case_verdicts":{"1":"GAIN"}}
		]
	}`
	if err := os.WriteFile(sumPath, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"ingest", "--db", dbPath, "--campaign", "dtest", "--arch", "gfx1100", "--summaries", sumPath}); err != nil {
		t.Fatalf("ingest failed: %v", err)
	}

	// 1. Deterministic offline distill.
	if err := run([]string{"distill", "--db", dbPath, "--campaign", "dtest", "--vendor", "amd", "--arch", "gfx1100", "--wave-mode", "wave32", "--deterministic-only", "--out-dir", cardsDet}); err != nil {
		t.Fatalf("deterministic distill CLI failed: %v", err)
	}
	ents, err := os.ReadDir(cardsDet)
	if err != nil || len(ents) != 1 {
		t.Fatalf("expected 1 distilled card in %s, got %v err=%v", cardsDet, ents, err)
	}

	// 2. Mock OpenAI-compatible gateway distill (routes through L2 internal/gateway).
	var gotGuided bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if rf, ok := body["response_format"].(map[string]any); ok && rf["type"] == "json_schema" {
			gotGuided = true
		}
		if body["guided_json"] != nil {
			gotGuided = true
		}
		reply := map[string]any{
			"error_or_gain_identification": "split_kv gained 32%",
			"root_cause_analysis":          "More CTAs saturate 96 CUs on gfx1100 decode.",
			"correct_approach":             "Use split-KV with LSE reduction.",
			"should_emit_card":             true,
			"candidate_card": map[string]any{
				"source":            "kernel_wiki",
				"type":              "technique-card",
				"arch":              []string{"gfx1100"},
				"wave_mode":         "wave32",
				"when_narrow":       "small batch decode",
				"when_broad":        "memory-bound online softmax",
				"index_summary":     "Split KV across CTAs with LSE combine on gfx1100.",
				"mechanism":         "Splitting KV across CTAs increases Wave32 occupancy across all 96 CUs on gfx1100.",
				"measured_evidence": map[string]any{"speedup_median": 1.32},
			},
		}
		rb, _ := json.Marshal(reply)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": string(rb)}},
			},
			"usage": map[string]any{"prompt_tokens": 100, "completion_tokens": 80},
		})
	}))
	defer srv.Close()

	if err := run([]string{"distill", "--db", dbPath, "--campaign", "dtest", "--vendor", "amd", "--arch", "gfx1100", "--wave-mode", "wave32", "--base-url", srv.URL, "--model", "mock-weak", "--allow-no-api-key", "--out-dir", cardsLLM}); err != nil {
		t.Fatalf("gateway distill CLI failed: %v", err)
	}
	if !gotGuided {
		t.Fatalf("expected gateway distill request to carry json_schema or guided_json")
	}
	entsLLM, err := os.ReadDir(cardsLLM)
	if err != nil || len(entsLLM) != 1 {
		t.Fatalf("expected 1 gateway-distilled card in %s, got %v err=%v", cardsLLM, entsLLM, err)
	}
}
