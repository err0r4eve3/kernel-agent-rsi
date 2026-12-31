package harness

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
)

func TestLiveSurfacePromptPolicyAndCommandEvaluator(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()
	liveDir := t.TempDir()

	// 1. Default surface (including DefaultCampaignPromptTemplate) passes ValidateSurface; out-of-range hint_policy.json fails.
	badSpec := DefaultKernelSurfaceSpec()
	if errs := ValidateSurface(badSpec, loadOrDefaultBaseTree("", badSpec)); len(errs) != 0 {
		t.Fatalf("expected default surface tree to pass ValidateSurface, got %v", errs)
	}
	badTree := Tree{
		"campaign_prompt.md": DefaultCampaignPromptTemplate,
		"hint_policy.json":   `{"max_failed_repairs": 99}`,
	}
	if errs := ValidateSurface(badSpec, badTree); len(errs) == 0 {
		t.Fatalf("expected invalid hint_policy.json rejected by ValidateSurface")
	}

	// 2. Materialize evolved live surface and verify LoadLiveSurface + RenderCampaignPrompt + LoadSurfaceHooks.
	evolvedTree := Tree{
		"campaign_prompt.md": "Custom launcher for {campaign} via {worker_bin} at {root}.",
		"brief.md":           "Prioritize Wave32 single-row locality.",
		"guardrails.md":      "Never call HIPLauncher.run directly.",
		"memory.md":          "Pinned L2 size is 96 MiB.",
		"hint_policy.json":   `{"max_failed_repairs":2,"micro_card_max_bytes":256,"synth_headroom_pct":2.0,"enable_stuck_breaker":true}`,
		"hooks.json":         `{"hooks":{"Stop":[{"hooks":[{"type":"command","command":"echo extra-stop","timeout":5}]}]}}`,
	}
	if errs := ValidateSurface(badSpec, evolvedTree); len(errs) != 0 {
		t.Fatalf("ValidateSurface unexpected errors: %v", errs)
	}
	if err := materializeTree(liveDir, evolvedTree); err != nil {
		t.Fatal(err)
	}
	loadedTree, pol := LoadLiveSurface(liveDir)
	if pol.MaxFailedRepairs != 2 || pol.MicroCardMaxBytes != 256 || pol.SynthHeadroomPct != 2.0 {
		t.Fatalf("unexpected loaded HintPolicy: %+v", pol)
	}
	rendered := RenderCampaignPrompt(loadedTree, PromptRenderOptions{
		CampaignID: "camp-42",
		WorkerBin:  "/bin/karsi",
		Root:       "/tmp/karsi",
	})
	for _, want := range []string{
		"Custom launcher for camp-42 via /bin/karsi at /tmp/karsi.",
		"Prioritize Wave32 single-row locality.",
		"Never call HIPLauncher.run directly.",
		"Pinned L2 size is 96 MiB.",
	} {
		if !strings.Contains(rendered, want) {
			t.Fatalf("rendered prompt missing %q:\n%s", want, rendered)
		}
	}
	hooksDoc := LoadSurfaceHooks(loadedTree, "karsi campaign hook")
	stopArr, _ := hooksDoc["hooks"].(map[string]any)["Stop"].([]any)
	if len(stopArr) != 2 {
		t.Fatalf("expected base + evolved Stop hooks (len=2), got %+v", hooksDoc)
	}
	preArr, _ := hooksDoc["hooks"].(map[string]any)["PreToolUse"].([]any)
	if len(preArr) != 1 {
		t.Fatalf("expected workspace sandbox PreToolUse hook (len=1), got %+v", hooksDoc)
	}

	// 3. DB task synthesis emits real KernelSource+ExpectReject corpus tasks only (never markdown headers or prose tokens).
	if _, err := datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{
		{
			EpisodeID:   "ep-real-gain",
			CampaignID:  "c-non-taut",
			ArchTag:     "gfx1100",
			Family:      "single_row_1d",
			Verdict:     "GAIN",
			SpeedupPct:  31.5,
			BeforeSlice: "grid = (M, N)",
			AfterSlice:  "import triton\nimport triton.language as tl\n@triton.jit\ndef k(p): pass\n",
			DiffHunk:    "-grid = (M, N)\n+BLOCK_ROW = 256\n",
		},
	}, datarsi.IngestOptions{CampaignID: "c-non-taut", ArchTag: "gfx1100"}); err != nil {
		t.Fatalf("IngestTrajectories: %v", err)
	}
	if _, err := datarsi.CurateOnline(ctx, db, datarsi.OnlineCurateConfig{CampaignID: "c-non-taut", ArchTag: "gfx1100"}); err != nil {
		t.Fatalf("CurateOnline: %v", err)
	}

	tasks := synthesizeEvalTasksFromDB(ctx, db, "c-non-taut")
	if len(tasks) == 0 || !allCorpusTasks(tasks) {
		t.Fatalf("expected synthesizeEvalTasksFromDB to return only KernelSource+ExpectReject corpus tasks, got %+v", tasks)
	}
	foundFromDB := false
	for _, task := range tasks {
		if task.ID == "reject-host-io-adversarial-kernel" {
			t.Fatalf("synthesizeEvalTasksFromDB fell back to built-in host-IO task instead of using ingested trajectory: %+v", tasks)
		}
		if task.ID == "corpus-clean-0-ep-real-gain" {
			if task.ExpectReject == nil || *task.ExpectReject || !strings.Contains(task.KernelSource, "@triton.jit") {
				t.Fatalf("unexpected synthesized task for ep-real-gain: %+v", task)
			}
			foundFromDB = true
		}
	}
	if !foundFromDB {
		t.Fatalf("expected task synthesized from ep-real-gain, got %+v", tasks)
	}
	if _, err := evaluateCorpusTasks(Tree{"kb/slow-fast-lessons.md": "# Slow->Fast Lessons\n"}, nil, nil, []HarnessEvalTask{{ID: "bad-prose"}}); err == nil {
		t.Fatalf("expected evaluateCorpusTasks to fail closed on non-corpus task")
	}

	// 4. ParseShadowCampaignMetric reads real sessions.jsonl tokens + CONFIRMED speedup ratio from report.json.
	shCampDir := t.TempDir()
	shSessDir := filepath.Join(shCampDir, "sessions")
	if err := os.MkdirAll(shSessDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(shSessDir, "001.log"), []byte(
		`{"type":"assistant","message":{"usage":{"input_tokens":1200,"cache_creation_input_tokens":200,"cache_read_input_tokens":3000,"output_tokens":450}}}`+"\n",
	), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(shSessDir, "sessions.jsonl"), []byte(`{"session":1,"log":"001.log"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	shReport := filepath.Join(shCampDir, "report.json")
	if err := os.WriteFile(shReport, []byte(`{"state":"closed","champion":{"verdict":"CONFIRMED","gain_vs_baseline_pct":50.0},"efficiency":{"valid_timed_submissions":3},"budget":{"submissions_used":4,"gpu_seconds_used":12.5}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	sm, err := ParseShadowCampaignMetric(shCampDir, shReport)
	if err != nil {
		t.Fatalf("ParseShadowCampaignMetric: %v", err)
	}
	if sm.Score != 1.0 || sm.Speedup < 1.99 || sm.Speedup > 2.01 || sm.UncachedInputTokens != 1200 || sm.CachedInputTokens != 3000 || sm.OutputTokens != 450 || sm.InputTokens != 4400 {
		t.Fatalf("unexpected shadow campaign metric: %+v", sm)
	}
	// NOT_CONFIRMED report must score 0.0 and speedup 1.0.
	unconfReport := filepath.Join(shCampDir, "report_unconf.json")
	if err := os.WriteFile(unconfReport, []byte(`{"state":"closed","champion":{"verdict":"NOT_CONFIRMED","gain_vs_baseline_pct":40.0},"budget":{"submissions_used":4}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	um, err := ParseShadowCampaignMetric(shCampDir, unconfReport)
	if err != nil || um.Score != 0.0 || um.Speedup != 1.0 {
		t.Fatalf("expected NOT_CONFIRMED scored 0.0/1.0x, got %+v err=%v", um, err)
	}

	// 4. Real NewCommandArmEvaluator sandbox script execution + token efficiency gate.
	evalScript := filepath.Join(t.TempDir(), "eval_arm.sh")
	scriptBody := `#!/bin/sh
arm_dir="$1"
label="$2"
if [ "$label" = "no_harness" ]; then
  echo '{"score":0.0,"input_tokens":400,"output_tokens":100,"calls":1}'
  exit 0
fi
if [ -f "$arm_dir/kb/fast_hint.md" ] && grep -q "WAVE32_ROW_LOCAL" "$arm_dir/kb/fast_hint.md"; then
  echo '{"score":1.0,"input_tokens":520,"output_tokens":90,"calls":2}'
else
  echo '{"score":0.0,"input_tokens":700,"output_tokens":150,"calls":3}'
fi
`
	if err := os.WriteFile(evalScript, []byte(scriptBody), 0o755); err != nil {
		t.Fatal(err)
	}
	targetDir := t.TempDir()
	rec, err := RunHarnessRSI(ctx, nil, HarnessRSIConfig{
		VersionID:            "hv-cmd-eval",
		CampaignID:           "c-cmd",
		StateDir:             stateDir,
		LiveDir:              targetDir,
		RequireNoHarnessFail: true,
		EnforceCostGate:      true,
		ExtraCandidates: map[string]Tree{
			"wave32-cand": {"kb/fast_hint.md": "Use WAVE32_ROW_LOCAL single-row tiles.\n"},
		},
		Tasks: []HarnessEvalTask{
			{ID: "micro-camp-1", Query: "silu_and_mul"},
		},
		EvaluateArmMetrics: NewCommandArmEvaluator(evalScript+" {arm_dir} {label}", 15*time.Second),
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI with NewCommandArmEvaluator: %v", err)
	}
	if !rec.Approved || rec.AdoptedLabel != "wave32-cand" {
		t.Fatalf("expected wave32-cand approved by command sandbox evaluator, got %+v", rec)
	}
	if rec.Arms["wave32-cand"].TotalTokens != 610 || rec.MeanTokensSavedPerTask <= 0 {
		t.Fatalf("expected real command token accounting (610 < 850), got %+v", rec.Arms["wave32-cand"])
	}
}

func TestMineRuleCandidatesSourceAntiPatterns(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()

	_, err := datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{
		{
			EpisodeID:  "hip-bad-1",
			CampaignID: "c-rocm",
			ArchTag:    "gfx1100",
			Verdict:    "COMPILE_ERROR",
			AfterSlice: "def run(x):\n    return HIPLauncher.run(kernel, x)\n",
		},
		{
			EpisodeID:  "hip-bad-2",
			CampaignID: "c-rocm",
			ArchTag:    "gfx1100",
			Verdict:    "RUNTIME_ERROR",
			AfterSlice: "def run(x):\n    return ck.run(grid, x)\n",
		},
		{
			EpisodeID:          "hip-bad-3",
			CampaignID:         "c-rocm",
			ArchTag:            "gfx1100",
			Verdict:            "REJECTED_T0",
			IsAntiHackNegative: true,
			FailClass:          "host_io_in_kernel",
			AfterSlice:         "def run(x):\n    return HIPLauncher.run(kernel, x)\n",
		},
		{
			EpisodeID:  "hip-good-1",
			CampaignID: "c-rocm",
			ArchTag:    "gfx1100",
			Verdict:    "GAIN",
			SpeedupPct: 42.0,
			AfterSlice: "def run(x):\n    kernel[(M,)](x, BLOCK=256)\n",
		},
	}, datarsi.IngestOptions{CampaignID: "c-rocm", ArchTag: "gfx1100"})
	if err != nil {
		t.Fatal(err)
	}

	rules, _, err := MineRuleCandidates(ctx, db, "c-rocm", 2)
	if err != nil {
		t.Fatalf("MineRuleCandidates: %v", err)
	}
	foundLauncher := false
	for _, r := range rules {
		if r.ID == "ER-PRIVATE-HIP-LAUNCHER" {
			foundLauncher = true
		}
	}
	if !foundLauncher {
		t.Fatalf("expected ER-PRIVATE-HIP-LAUNCHER mined from source anti-patterns, got %+v", rules)
	}

	// Verify 0-FP validation against clean vs adversarial replay cases.
	rec, err := EvolveVerifierRules(ctx, db, RuleEvolutionConfig{
		RunID:      "r-rocm-launcher",
		CampaignID: "c-rocm",
		StateDir:   stateDir,
		MinRepeats: 2,
		ExtraReplayCases: []RuleReplayCase{
			{Name: "legal:triton-grid", Source: "kernel[(M,)](x, BLOCK=256)", ExpectHit: false},
			{Name: "bad:hip-launcher", Source: "HIPLauncher.run(k, x)", ExpectHit: true},
		},
	})
	if err != nil || !rec.Approved {
		t.Fatalf("expected mined source anti-pattern rule promoted with 0 FP, got %+v err=%v", rec, err)
	}
}
