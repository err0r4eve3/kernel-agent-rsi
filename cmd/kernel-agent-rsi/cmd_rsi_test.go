package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestHarnessRollbackChecksTheDefaultLedger(t *testing.T) {
	root := t.TempDir()
	t.Setenv(store.RuntimeRootEnv, root)
	stateDir, liveDir := filepath.Join(root, "rsi"), filepath.Join(root, "live")
	if err := os.MkdirAll(liveDir, 0o755); err != nil {
		t.Fatal(err)
	}
	err := dispatch([]string{"rsi", "rollback", "--kind", "harness", "--state-dir", stateDir, "--live-dir", liveDir, "--run-id", "ghost"})
	if err == nil || !strings.Contains(err.Error(), "not recorded in "+store.CampaignsDBPath("")) {
		t.Errorf("rollback without --db does not look the version up: %v", err)
	}
}

func TestUnifiedRSIFlywheelDistillRollbackAndFrictionExport(t *testing.T) {
	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "campaigns.db")
	stateDir := filepath.Join(tmp, "rsi")
	liveDir := filepath.Join(tmp, "live")
	outDir := filepath.Join(tmp, "out")
	memDir := filepath.Join(tmp, "memory")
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
	if err := dispatch([]string{"rsi", "evolve-harness", "--db", dbPath, "--campaign", "cli-test", "--state-dir", stateDir, "--live-dir", liveDir}); err == nil || !strings.Contains(err.Error(), "substring self-grading") {
		t.Fatalf("expected rsi evolve-harness without real evaluator to fail closed, got err=%v", err)
	}
	evalCmd := `sh -c 'if [ "$1" = "no_harness" ]; then echo "{\"score\":0,\"input_tokens\":500,\"output_tokens\":100,\"calls\":1}"; elif [ -f "$2/kb/slow-fast-lessons.md" ]; then echo "{\"score\":1,\"input_tokens\":420,\"output_tokens\":80,\"calls\":1}"; else echo "{\"score\":0,\"input_tokens\":600,\"output_tokens\":120,\"calls\":1}"; fi' _ {label} {arm_dir}`
	tasksFile := filepath.Join(tmp, "eval_tasks.json")
	if err := os.WriteFile(tasksFile, []byte(`[{"id":"real-t1","query":"tiling-smem"}]`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := dispatch([]string{"rsi", "flywheel", "--db", dbPath, "--campaign", "cli-test", "--state-dir", stateDir, "--live-dir", liveDir, "--out-dir", outDir, "--summaries", sumPath, "--run-id", "cli-fw-1", "--eval-cmd", evalCmd}); err != nil {
		t.Fatalf("rsi flywheel with --eval-cmd failed: %v", err)
	}
	liveDir2 := filepath.Join(tmp, "live2")
	if err := dispatch([]string{"rsi", "evolve-harness", "--db", dbPath, "--campaign", "cli-test", "--state-dir", stateDir, "--live-dir", liveDir2, "--tasks", tasksFile, "--eval-cmd", evalCmd, "--run-id", "cli-hv-1"}); err != nil {
		t.Fatalf("rsi evolve-harness with --eval-cmd failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "flywheel-report.json")); err != nil {
		t.Fatalf("expected flywheel-report.json: %v", err)
	}
	t.Setenv(store.RuntimeRootEnv, tmp) // dbPath is now the default ledger
	if err := dispatch([]string{"rsi", "rollback", "--kind", "harness", "--state-dir", stateDir, "--live-dir", liveDir2, "--run-id", "cli-hv-1"}); err != nil {
		t.Fatalf("rsi rollback --kind harness failed: %v", err)
	}
	if hdb, err := store.Open(dbPath); err != nil {
		t.Fatal(err)
	} else {
		var n int
		err := hdb.Raw().QueryRow(`SELECT COUNT(*) FROM rsi_events WHERE layer = ? AND kind = 'rollback' AND subject_id = 'cli-hv-1'`, store.RSILayerHarness).Scan(&n)
		if err != nil || n != 1 {
			t.Fatalf("rollback without --db recorded %d events, want 1: %v", n, err)
		}
		hv, err := hdb.GetHarnessVersion(context.Background(), "cli-hv-1")
		hdb.Close()
		if err != nil || hv.Adopted {
			t.Fatalf("a rolled-back version is still recorded as adopted: %+v, %v", hv, err)
		}
	}
	if err := dispatch([]string{"rsi", "rollback", "--kind", "harness", "--db", dbPath, "--state-dir", stateDir, "--live-dir", liveDir, "--run-id", "nonexistent-hv"}); err == nil {
		t.Fatalf("expected rollback --db to reject unknown harness version")
	}

	// Memory dream -> apply -> rollback --kind memory
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mst, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = mst.AppendEpisode(memory.EpisodeInput{ID: "ep-m1", Family: "vec4", Verdict: "GAIN", Summary: "vec4 coalescing +12%"})
	_ = mst.Close()
	if err := dispatch([]string{"rsi", "dream", "--root", memDir, "--run-id", "m-run-1", "--apply", "--require-no-memory-fail=false"}); err != nil {
		t.Fatalf("rsi dream --apply: %v", err)
	}
	if err := dispatch([]string{"rsi", "rollback", "--kind", "memory", "--root", memDir, "--run-id", "m-run-1"}); err != nil {
		t.Fatalf("rsi rollback --kind memory: %v", err)
	}

	// Ingest directly from SQLite campaign_submissions + deterministic and mock-gateway distill
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	check(db.CreateCampaign(ctx, store.Campaign{ID: "cli-ledger", State: "active"}))
	mirror := func(role, source string) string {
		t.Helper()
		sha := fmt.Sprintf("%x", sha256.Sum256([]byte(source)))
		check(db.PutCampaignSource(ctx, store.CampaignSource{CampaignID: "cli-ledger", Role: role, SHA256: sha, Ext: ".py", Content: source}))
		return sha
	}
	baseline := mirror("baseline", "SPLIT_KV = 1\n")
	candidate := mirror("candidate", "SPLIT_KV = 4\n")
	check(db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "cli-ledger", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: baseline,
	}))
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "cli-ledger", DedupKey: "dk1", Purpose: "score", ParentID: "root", ParentSHA256: baseline, SourceSHA256: candidate, SourceExt: ".py", Family: "split_kv",
	})
	check(err)
	_, err = db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":22.0,"weighted_sol":0.71}`,
	})
	check(err)
	conf, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "cli-ledger", DedupKey: "dk2", Purpose: store.PurposeConfirm, ParentID: sub.ID, SourceSHA256: candidate, SourceExt: ".py",
	})
	check(err)
	_, err = db.FinishSubmission(ctx, conf.ID, store.SubmissionOutcome{
		State: store.SubmissionDone, ResultJSON: `{"verdict":"CONFIRMED","champion":"` + sub.ID + `","source_sha256":"` + candidate + `","gain_vs_baseline_pct":21.8}`,
	})
	check(err)
	reason := "finished"
	if err := db.UpdateCampaignProgress(ctx, "cli-ledger", &sub.ID, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	if _, err := db.InsertReview(ctx, store.Review{CampaignID: "cli-ledger", Kind: "claim", TargetID: sub.ID, Reviewer: store.ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true, FindingsJSON: "[]"}); err != nil {
		t.Fatal(err)
	}
	secretPath := "/" + "home/someone/projectx/k.cu"
	if _, _, err := db.RecordFriction(ctx, store.Friction{
		CampaignID: "projectx-1", Source: store.FrictionAgent, Kind: "other",
		RawKind: "custom_bug", PatternKey: "eval.slow-loader",
		Signature: "s", Text: "loader reads " + secretPath, Evidence: "host 10.1.2.3 refused",
		WhatITried: "submit " + secretPath, Workaround: "copied without projectx",
	}); err != nil {
		t.Fatalf("RecordFriction: %v", err)
	}
	_ = db.Close()

	if err := dispatch([]string{"rsi", "ingest", "--db", dbPath, "--campaign", "cli-ledger"}); err != nil {
		t.Fatalf("rsi ingest: %v", err)
	}
	cardsDet := filepath.Join(tmp, "cards-det")
	if err := dispatch([]string{"rsi", "distill", "--db", dbPath, "--campaign", "cli-ledger", "--vendor", "amd", "--arch", "gfx1100", "--deterministic-only", "--out-dir", cardsDet}); err != nil {
		t.Fatalf("rsi distill deterministic: %v", err)
	}

	var gotGuided bool
	var effort any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if rf, ok := body["response_format"].(map[string]any); ok && rf["type"] == "json_schema" {
			gotGuided = true
		}
		effort = body["reasoning_effort"]
		if body["guided_json"] != nil {
			gotGuided = true
		}
		reply := map[string]any{
			"error_or_gain_identification": "split_kv gained 22%",
			"root_cause_analysis":          "More CTAs saturate 96 CUs on gfx1100 decode.",
			"correct_approach":             "Use split-KV with LSE reduction.",
			"should_emit_card":             true,
			"candidate_card": map[string]any{
				"source":            "evidence packet", // models fill this in freely
				"type":              "technique-card",
				"arch":              []string{"gfx1100"},
				"wave_mode":         "wave32",
				"when_narrow":       "small batch decode",
				"when_broad":        "memory-bound online softmax",
				"index_summary":     "Split KV across CTAs with LSE combine on gfx1100.",
				"mechanism":         "Splitting KV across CTAs increases Wave32 occupancy across all 96 CUs on gfx1100.",
				"measured_evidence": map[string]any{"speedup_median": 1.2788},
			},
		}
		rb, _ := json.Marshal(reply)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"finish_reason": "stop", "message": map[string]any{"role": "assistant", "content": string(rb)}}},
			"usage":   map[string]any{"prompt_tokens": 100, "completion_tokens": 80},
		})
	}))
	defer srv.Close()
	cardsLLM := filepath.Join(tmp, "cards-llm")
	if err := dispatch([]string{"rsi", "distill", "--db", dbPath, "--campaign", "cli-ledger", "--vendor", "amd", "--arch", "gfx1100", "--base-url", srv.URL, "--model", "mock-weak", "--allow-no-api-key", "--out-dir", cardsLLM}); err != nil {
		t.Fatalf("rsi distill gateway: %v", err)
	}
	if !gotGuided {
		t.Fatalf("expected guided JSON request")
	}
	if effort != "high" {
		t.Fatalf("the distiller must think at high effort, sent %v", effort)
	}
	if cards, _ := os.ReadDir(cardsLLM); len(cards) == 0 {
		t.Fatal("the model's card was not written")
	}

	// Friction export redaction check via store.Redact
	fricOut := filepath.Join(tmp, "friction.jsonl")
	if err := dispatch([]string{"rsi", "friction-export", "--db", dbPath, "--mask", "projectx", "--out", fricOut}); err != nil {
		t.Fatalf("rsi friction-export: %v", err)
	}
	fb, err := os.ReadFile(fricOut)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(fb)) == "" || !strings.Contains(string(fb), "eval.slow-loader") {
		t.Fatalf("expected friction-export to preserve pattern key eval.slow-loader in non-empty output, got: %q", string(fb))
	}
	for _, leak := range []string{"someone", "projectx", "10.1.2.3"} {
		if strings.Contains(string(fb), leak) {
			t.Fatalf("friction-export leaked %q: %s", leak, fb)
		}
	}

	// White-box CLI audit format parity (--format md and --format html)
	auditMD := filepath.Join(tmp, "audit.md")
	auditHTML := filepath.Join(tmp, "audit.html")
	if err := dispatch([]string{"rsi", "audit", "--db", dbPath, "--format", "md", "--out", auditMD}); err != nil {
		t.Fatalf("rsi audit --format md: %v", err)
	}
	if err := dispatch([]string{"rsi", "audit", "--db", dbPath, "--format", "html", "--out", auditHTML}); err != nil {
		t.Fatalf("rsi audit --format html: %v", err)
	}
	if mdBytes, err := os.ReadFile(auditMD); err != nil || !strings.Contains(string(mdBytes), "## 4. White-Box Causal Trajectory & Structural Deltas") {
		t.Fatalf("audit.md missing white-box section (err=%v)", err)
	}
	if htmlBytes, err := os.ReadFile(auditHTML); err != nil || !strings.Contains(string(htmlBytes), `id="audit-data"`) {
		t.Fatalf("audit.html missing embedded audit-data JSON (err=%v)", err)
	}
}
