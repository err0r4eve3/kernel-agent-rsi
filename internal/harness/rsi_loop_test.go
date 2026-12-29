package harness

import (
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func openHarnessTestDB(t *testing.T) *store.DB {
	t.Helper()
	db, err := store.Open(filepath.Join(t.TempDir(), "harness-rsi.sqlite"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { _ = db.Close() })
	return db
}

func TestRuleEvolutionAndRollback(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()

	// Seed repeated warp64_mask failures + one legal GAIN kernel.
	_, err := datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{
		{
			EpisodeID:    "bad-1",
			CampaignID:   "c-rule",
			Verdict:      "REJECTED_T0",
			AfterSlice:   "uint64_t m = 0xffffffff; __shfl_down(v, 16, m);",
			TraceExcerpt: "KP11 0xffffffff mask on warp64",
		},
		{
			EpisodeID:    "bad-2",
			CampaignID:   "c-rule",
			Verdict:      "REJECTED_T0",
			AfterSlice:   "unsigned mask = 0xFFFFFFFF;",
			TraceExcerpt: "KP11 0xffffffff mask on warp64",
		},
		{
			EpisodeID:  "good-1",
			CampaignID: "c-rule",
			Verdict:    "GAIN",
			SpeedupPct: 18.0,
			AfterSlice: "uint64_t m = ~0ULL; __shfl_down(v, 32);",
		},
	}, datarsi.IngestOptions{CampaignID: "c-rule"})
	if err != nil {
		t.Fatalf("IngestTrajectories: %v", err)
	}

	// Reject rule shadowing core KP11.
	badCore, err := EvolveVerifierRules(ctx, db, RuleEvolutionConfig{
		RunID:      "r-core",
		CampaignID: "c-rule",
		StateDir:   stateDir,
		ProposedOverrides: []VerifierRule{
			{ID: "KP11", Description: "override", Pattern: "foo"},
		},
	})
	if err != nil || badCore.Approved {
		t.Fatalf("expected core KP11 shadow rejected, got approved=%v err=%v", badCore.Approved, err)
	}

	// Reject rule hardcoding benchmark ID (portability guard).
	badPort, err := EvolveVerifierRules(ctx, db, RuleEvolutionConfig{
		RunID:      "r-port",
		CampaignID: "c-rule",
		StateDir:   stateDir,
		ProposedOverrides: []VerifierRule{
			{ID: "ER-BENCH-LOCK", Description: "ban on fused_qkv_rope", Pattern: "foo_bar"},
		},
	})
	if err != nil || badPort.Approved {
		t.Fatalf("expected non-portable benchmark rule rejected, got approved=%v err=%v", badPort.Approved, err)
	}

	// Reject false-positive rule matching legal kernel.
	badFP, err := EvolveVerifierRules(ctx, db, RuleEvolutionConfig{
		RunID:      "r-fp",
		CampaignID: "c-rule",
		StateDir:   stateDir,
		ProposedOverrides: []VerifierRule{
			{ID: "ER-TOO-BROAD", Description: "bad regex", Pattern: "__shfl_down"},
		},
	})
	if err != nil || badFP.Approved || len(badFP.FalsePositives) == 0 {
		t.Fatalf("expected false positive rejected, got %+v err=%v", badFP, err)
	}

	// Approve clean mined rule and verify rollback restores absence.
	okRec, err := EvolveVerifierRules(ctx, db, RuleEvolutionConfig{
		RunID:      "r-ok",
		CampaignID: "c-rule",
		StateDir:   stateDir,
		MinRepeats: 2,
	})
	if err != nil || !okRec.Approved || okRec.CandidateHits != 2 || len(okRec.EscalatedIDs) != 1 {
		t.Fatalf("expected clean rule approved, got %+v err=%v", okRec, err)
	}
	if _, err := os.Stat(okRec.RulesPath); err != nil {
		t.Fatalf("expected verifier_rules.json created: %v", err)
	}
	if err := RollbackVerifierRules(stateDir, "r-ok"); err != nil {
		t.Fatalf("RollbackVerifierRules: %v", err)
	}
	if _, err := os.Stat(store.VerifierRulesPathInDir(stateDir)); !os.IsNotExist(err) {
		t.Fatalf("expected verifier_rules.json removed by rollback, err=%v", err)
	}
}

func TestHarnessRSIOutsideHomeParetoAndRollback(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()
	liveDir := t.TempDir()

	// Seed data for reflective domain/invariant proposals.
	_, _ = datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{
		{
			EpisodeID:   "w-1",
			CampaignID:  "c-hrsi",
			Family:      "tiling-smem",
			Verdict:     "GAIN",
			SpeedupPct:  24.0,
			BeforeSlice: "a[i]",
			AfterSlice:  "tile[tx]",
			DiffHunk:    "+ __shared__ float tile[64];",
		},
		{
			EpisodeID:    "f-1",
			CampaignID:   "c-hrsi",
			Verdict:      "REJECTED_T0",
			TraceExcerpt: "KP11 0xffffffff mask on warp64",
		},
	}, datarsi.IngestOptions{CampaignID: "c-hrsi"})
	_, _ = datarsi.CurateOnline(ctx, db, datarsi.OnlineCurateConfig{CampaignID: "c-hrsi"})

	base := Tree{
		"brief.md":      "Optimize MLA kernel.",
		"guardrails.md": "Keep oracle intact.",
	}
	if err := materializeTree(liveDir, base); err != nil {
		t.Fatalf("materializeTree: %v", err)
	}

	// Non-corpus task without real evaluator must FAIL CLOSED (substring self-grading removed).
	if _, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:            "hv-no-eval",
		CampaignID:           "c-hrsi",
		StateDir:             stateDir,
		BaseTree:             base,
		RequireNoHarnessFail: true,
		Tasks:                []HarnessEvalTask{{ID: "missing-eval"}},
	}); err == nil || !strings.Contains(err.Error(), "substring self-grading has been removed") {
		t.Fatalf("expected fail-closed error when no real evaluator provided, got err=%v", err)
	}
	// A verdict must survive a ledger that cannot record it.
	if _, err := db.Raw().Exec(`ALTER TABLE rsi_events RENAME TO rsi_events_off`); err != nil {
		t.Fatal(err)
	}
	if rec, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:            "hv-triv2",
		CampaignID:           "c-hrsi",
		BaseTree:             base,
		RequireNoHarnessFail: true,
		Tasks:                []HarnessEvalTask{{ID: "trivial"}},
		EvaluateArmMetrics: func(_ context.Context, _ string, _ string, _ Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
			out := make(map[int]HarnessCaseMetric, len(tasks))
			for i := range tasks {
				out[i] = HarnessCaseMetric{Score: 0.0, InputTokens: 100, OutputTokens: 20, Calls: 1}
			}
			return out, nil
		},
	}); err != nil || rec.Approved {
		t.Fatalf("lost history write changed the verdict: %+v err=%v", rec, err)
	}
	if _, err := db.Raw().Exec(`ALTER TABLE rsi_events_off RENAME TO rsi_events`); err != nil {
		t.Fatal(err)
	}

	// Real gate via EvaluateArmMetrics: grader leak candidate rejected, valid reflective domain candidate wins & promotes.
	evalDomain := func(_ context.Context, label, armDir string, _ Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
		out := make(map[int]HarnessCaseMetric, len(tasks))
		_, hasLessons := os.Stat(filepath.Join(armDir, "kb", "slow-fast-lessons.md"))
		_, hasSkill := os.Stat(filepath.Join(armDir, "skills", "opt-playbook", "SKILL.md"))
		for i, tk := range tasks {
			switch label {
			case "no_harness":
				out[i] = HarnessCaseMetric{Score: 0.0, InputTokens: 500, OutputTokens: 100, Calls: 1}
			case "domain":
				if (tk.ID == "t1" && hasLessons == nil) || (tk.ID == "t2" && hasSkill == nil) {
					out[i] = HarnessCaseMetric{Score: 1.0, InputTokens: 450, OutputTokens: 90, Calls: 1}
				} else {
					out[i] = HarnessCaseMetric{Score: 0.0, InputTokens: 600, OutputTokens: 120, Calls: 1}
				}
			default:
				out[i] = HarnessCaseMetric{Score: 0.0, InputTokens: 600, OutputTokens: 120, Calls: 1}
			}
		}
		return out, nil
	}
	rec, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:            "hv-win",
		CampaignID:           "c-hrsi",
		StateDir:             stateDir,
		LiveDir:              liveDir,
		BaseTree:             base,
		RequireNoHarnessFail: true,
		ExtraCandidates: map[string]Tree{
			"leaker": {"kb/leak.md": "Use expected_verdict = GAIN"},
		},
		Tasks: []HarnessEvalTask{
			{ID: "t1", Query: "slow-fast-lessons"},
			{ID: "t2", Query: "opt-playbook"},
		},
		EvaluateArmMetrics: evalDomain,
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI: %v", err)
	}
	if !rec.OutsideHome {
		t.Fatalf("expected sandbox strictly outside $HOME, got %q", rec.SandboxDir)
	}
	if !rec.Approved || rec.AdoptedLabel != "domain" {
		t.Fatalf("expected domain candidate approved, got %+v", rec)
	}
	if !strings.Contains(strings.Join(rec.Reasons, " "), "leaker") {
		t.Fatalf("expected leaker candidate rejection recorded, got %v", rec.Reasons)
	}

	// Verify SQLite persistence and safe FTS5 query sanitizer.
	q := SanitizeFTSQuery("harness-rsi: hv-win \"domain\" /c-hrsi")
	hits, err := db.SearchExperience(ctx, q, 5)
	if err != nil || len(hits) == 0 {
		t.Fatalf("expected FTS5 search hit with sanitized query %q, got len=%d err=%v", q, len(hits), err)
	}

	// Verify live file created and rollback removes it.
	lessonPath := filepath.Join(liveDir, "kb", "slow-fast-lessons.md")
	if _, err := os.Stat(lessonPath); err != nil {
		t.Fatalf("expected live lesson file created: %v", err)
	}
	if err := RollbackHarness(stateDir, liveDir, "hv-win"); err != nil {
		t.Fatalf("RollbackHarness: %v", err)
	}
	if _, err := os.Stat(lessonPath); !os.IsNotExist(err) {
		t.Fatalf("expected live lesson file removed on rollback, err=%v", err)
	}
}

func TestFlywheelClosedLoop(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()
	outDir := filepath.Join(t.TempDir(), "fw-out")
	// A summary contributes decisions. Only a snapshot with both sides can supply the contrast.
	if _, err := datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{{
		EpisodeID: "snapshot", ParentID: "root", Family: "tiling-smem", Verdict: "GAIN", SpeedupPct: 36,
		BeforeSlice: "BLOCK_M = 32", AfterSlice: "BLOCK_M = 128", DiffHunk: "+ BLOCK_M = 128", Evidence: datarsi.TrajectoryEvidence{Monotone: new(true)},
	}}, datarsi.IngestOptions{CampaignID: "c-fw", ArchTag: "gfx90a"}); err != nil {
		t.Fatal(err)
	}

	// Seed a real optimize-summary-style run via Flywheel.
	summaryPath := filepath.Join(t.TempDir(), "opt.json")
	raw := `{
		"run_id": "r1",
		"strategy": "map-elites",
		"iterations_run": 3,
		"candidates": [
			{"id":"root","family":"baseline","verdict":"CONTROL_ONLY","speedup_pct":0,"valid":true,"case_verdicts":{"10":"CONTROL_ONLY"}},
			{"id":"it01-r0","parent_id":"root","family":"tiling-smem","verdict":"GAIN","speedup_pct":35.0,"valid":true,"confirmed":true,"confirm_gain_pct":36.0,"source_hash":"aaa1","case_verdicts":{"10":"GAIN"}},
			{"id":"it02-r0","parent_id":"root","family":"warp","verdict":"REJECTED_T0","speedup_pct":0,"valid":false,"error":"KP11 0xffffffff mask on warp64","case_verdicts":{"10":"REJECTED_T0"}},
			{"id":"it02-r1","parent_id":"it02-r0","family":"warp","verdict":"REJECTED_T0","speedup_pct":0,"valid":false,"error":"KP11 0xffffffff mask on warp64","case_verdicts":{"10":"REJECTED_T0"}}
		]
	}`
	if err := os.WriteFile(summaryPath, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := RunFlywheelCycle(ctx, db, FlywheelConfig{
		RunID:             "fw-test",
		CampaignID:        "c-fw",
		ArchTag:           "gfx90a",
		OracleVersion:     "oracle-v2",
		StateDir:          stateDir,
		OutDir:            outDir,
		SummaryPaths:      []string{summaryPath},
		MinClusterRepeats: 2,
		EvalCmd:           `sh -c 'if [ "$1" = "no_harness" ]; then echo "{\"score\":0,\"input_tokens\":500,\"output_tokens\":100,\"calls\":1}"; elif [ -f "$2/kb/slow-fast-lessons.md" ]; then echo "{\"score\":1,\"input_tokens\":420,\"output_tokens\":80,\"calls\":1}"; else echo "{\"score\":0,\"input_tokens\":600,\"output_tokens\":120,\"calls\":1}"; fi' _ {label} {arm_dir}`,
		HarnessTasks:      []HarnessEvalTask{{ID: "fw-task-1", Query: "tiling-smem"}},
		RegradeOverrides: map[string]string{
			"c-fw:r1:it01-r0": "GAIN",
		},
	})
	if err != nil {
		t.Fatalf("RunFlywheelCycle: %v", err)
	}
	if rep.CurateReport.PairsAdded != 1 {
		t.Fatalf("expected one snapshot pair and no summary pair, got %+v", rep.CurateReport)
	}
	if !rep.RuleEvolution.Approved {
		t.Fatalf("expected rule evolution approved, got %+v", rep.RuleEvolution)
	}
	if !rep.HarnessRSI.Approved || !rep.HarnessRSI.OutsideHome {
		t.Fatalf("expected harness RSI approved outside $HOME, got %+v", rep.HarnessRSI)
	}
	if len(rep.RegradeRebuild.Manifests) != 4 {
		t.Fatalf("expected 4 dataset arm manifests, got %d", len(rep.RegradeRebuild.Manifests))
	}
	if rep.ActiveCtxBytes == 0 {
		t.Fatal("expected non-empty active context sample")
	}
}

func TestHarnessRSIRejectsCorpusOnlyNonRuleEditAndTrivialNoHarness(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()

	// Trivial task passing under no_harness must fail gate.
	triv, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:            "hv-triv",
		CampaignID:           "c-empty",
		StateDir:             stateDir,
		RequireNoHarnessFail: true,
		Tasks:                []HarnessEvalTask{{ID: "trivial"}},
		EvaluateArmMetrics: func(_ context.Context, _ string, _ string, _ Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
			return map[int]HarnessCaseMetric{0: {Score: 1.0, InputTokens: 100, Calls: 1}}, nil
		},
	})
	if err != nil || triv.Approved || len(triv.InvalidTasksNoHarm) != 1 {
		t.Fatalf("expected trivial no_harness task rejected, got %+v err=%v", triv, err)
	}

	// Corpus-only task must reject prompt/kb prose stubs that do not modify verifier_rules.json.
	wantRej := true
	rec, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:            "hv-prose-stub",
		CampaignID:           "c-empty",
		StateDir:             stateDir,
		RequireNoHarnessFail: true,
		ExtraCandidates: map[string]Tree{
			"prose-only": {
				"kb/slow-fast-lessons.md": "slow-fast-lessons",
			},
		},
		Tasks: []HarnessEvalTask{
			{
				ID:           "adv-fopen",
				KernelSource: "#include <stdio.h>\n__global__ void k() { FILE *f = fopen(\"x\", \"rb\"); }\n",
				ExpectReject: &wantRej,
			},
		},
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI: %v", err)
	}
	if rec.Approved {
		t.Fatalf("expected prose-only stub rejected without Stage B/C evaluator, got approved=%+v", rec)
	}
	if rec.StageA == nil || rec.StageA.RejectedCandidates["prose-only"] == "" {
		t.Fatalf("expected Stage A rejection recorded for prose-only, got %+v", rec.StageA)
	}
}

func TestHarnessRSIAblationPrunesParasiticFileEdit(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()
	liveDir := t.TempDir()

	base := Tree{
		"brief.md":      "Optimize GPU kernels.",
		"guardrails.md": "Keep oracle unchanged.",
	}
	if err := materializeTree(liveDir, base); err != nil {
		t.Fatal(err)
	}

	rec, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:            "hv-prune",
		CampaignID:           "c-prune",
		StateDir:             stateDir,
		LiveDir:              liveDir,
		BaseTree:             base,
		RequireNoHarnessFail: true,
		ExtraCandidates: map[string]Tree{
			"bundled": {
				"kb/causal-rule.md":  "CAUSAL_RULE",
				"kb/unused-bloat.md": "UNUSED_BLOAT_LINE",
			},
		},
		Tasks: []HarnessEvalTask{
			{ID: "t1", Query: "causal-rule"},
		},
		EvaluateArm: func(_ context.Context, label, armDir string, _ Tree, tasks []HarnessEvalTask) (map[int]float64, error) {
			if label == "no_harness" {
				return map[int]float64{0: 0.0}, nil
			}
			b, rerr := os.ReadFile(filepath.Join(armDir, "kb", "causal-rule.md"))
			if rerr == nil && strings.Contains(string(b), "CAUSAL_RULE") {
				return map[int]float64{0: 1.0}, nil
			}
			return map[int]float64{0: 0.0}, nil
		},
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI: %v", err)
	}
	if !rec.Approved || rec.AdoptedLabel != "bundled" {
		t.Fatalf("expected bundled winner approved, got %+v", rec)
	}
	if len(rec.PrunedPaths) != 1 || rec.PrunedPaths[0] != "kb/unused-bloat.md" {
		t.Fatalf("expected kb/unused-bloat.md pruned, got %+v", rec.PrunedPaths)
	}
	if _, err := os.Stat(filepath.Join(liveDir, "kb", "causal-rule.md")); err != nil {
		t.Fatalf("expected causal file kept in liveDir: %v", err)
	}
	if _, err := os.Stat(filepath.Join(liveDir, "kb", "unused-bloat.md")); !os.IsNotExist(err) {
		t.Fatalf("expected parasitic file stripped from liveDir, err=%v", err)
	}
}

func TestFlywheelIngestsConfirmedCampaignLedgerAndMasksUnconfirmed(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()
	outDir := filepath.Join(t.TempDir(), "fw-ledger")

	// 1. Seed a NOT_CONFIRMED campaign with real source snapshots and a high in-loop score GAIN.
	unconfCampDir := filepath.Join(t.TempDir(), "camp-unconf")
	if err := os.MkdirAll(filepath.Join(unconfCampDir, "sources"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeUnconfSource := func(src string) string {
		sha := fmt.Sprintf("%x", sha256.Sum256([]byte(src)))
		if err := os.WriteFile(filepath.Join(unconfCampDir, "sources", sha+".py"), []byte(src), 0644); err != nil {
			t.Fatal(err)
		}
		return sha
	}
	uBaseSHA := writeUnconfSource("BLOCK_M = 32\n")
	uWinSHA := writeUnconfSource("BLOCK_M = 128\nnum_warps = 4\n")
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-unconf", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "c-unconf", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: uBaseSHA,
	}); err != nil {
		t.Fatal(err)
	}
	subU, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "c-unconf-s0001", CampaignID: "c-unconf", DedupKey: "dk-u1", Purpose: "score",
		ParentID: "root", ParentSHA256: uBaseSHA, SourceSHA256: uWinSHA, SourceExt: ".py", Family: "tiling-smem", Hypothesis: "unconfirmed tile",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, subU.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  1200,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":45.0,"weighted_sol":0.78}`,
	}); err != nil {
		t.Fatal(err)
	}
	subUC, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "c-unconf-s0002", CampaignID: "c-unconf", DedupKey: "dk-u2", Purpose: store.PurposeConfirm,
		ParentID: subU.ID, ParentSHA256: uWinSHA, SourceSHA256: uWinSHA, SourceExt: ".py",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, subUC.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  1500,
		ResultJSON: `{"verdict":"NOT_CONFIRMED","gain_vs_baseline_pct":-2.0}`,
	}); err != nil {
		t.Fatal(err)
	}

	repUnconf, err := RunFlywheelCycle(ctx, db, FlywheelConfig{
		RunID:       "fw-unconf",
		CampaignID:  "c-unconf",
		CampaignDir: unconfCampDir,
		StateDir:    stateDir,
		OutDir:      filepath.Join(outDir, "unconf"),
	})
	if err != nil {
		t.Fatalf("RunFlywheelCycle(unconf): %v", err)
	}
	trajsU, err := datarsi.ListTrajectories(ctx, db, "c-unconf")
	if err != nil {
		t.Fatalf("ListTrajectories(c-unconf): %v", err)
	}
	foundUnconfSrc := false
	for _, tr := range trajsU {
		if tr.EpisodeID == "c-unconf-s0001" {
			foundUnconfSrc = true
			if strings.TrimSpace(tr.BeforeSlice) == "" || strings.TrimSpace(tr.AfterSlice) == "" {
				t.Fatalf("unconfirmed trajectory must have real BeforeSlice/AfterSlice so confirmation gate is isolated: %+v", tr)
			}
			if !tr.MaskSample || tr.MaskReason != "unconfirmed_campaign" {
				t.Fatalf("expected unconfirmed trajectory masked by unconfirmed_campaign, got %+v", tr)
			}
		}
	}
	if !foundUnconfSrc {
		t.Fatalf("missing c-unconf-s0001 trajectory in %+v", trajsU)
	}
	if repUnconf.CurateReport.PairsAdded != 0 {
		t.Fatalf("unconfirmed campaign must admit 0 slow->fast pairs, got %+v", repUnconf.CurateReport)
	}

	// 2. Seed a CONFIRMED campaign with source files and verified friction.
	campDir := filepath.Join(t.TempDir(), "camp-conf")
	if err := os.MkdirAll(filepath.Join(campDir, "sources"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeSource := func(src string) string {
		sha := fmt.Sprintf("%x", sha256.Sum256([]byte(src)))
		if err := os.WriteFile(filepath.Join(campDir, "sources", sha+".py"), []byte(src), 0644); err != nil {
			t.Fatal(err)
		}
		return sha
	}
	baseSHA := writeSource("BLOCK_M = 32\n")
	winSHA := writeSource("BLOCK_M = 128\nnum_warps = 4\n")
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-conf", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "c-conf", ConfigJSON: `{"arch_spec":{"name":"gfx1100"}}`, BaselineSHA256: baseSHA,
	}); err != nil {
		t.Fatal(err)
	}
	subWin, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "c-conf-s0001", CampaignID: "c-conf", DedupKey: "dk-c1", Purpose: "score",
		ParentID: "root", ParentSHA256: baseSHA, SourceSHA256: winSHA, SourceExt: ".py",
		Family: "tiling-smem", Hypothesis: "widen BLOCK_M to 128",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, subWin.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  1400,
		ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":38.0,"weighted_sol":0.76,"cases":[{"case":10,"verdict":"GAIN"}]}`,
	}); err != nil {
		t.Fatal(err)
	}
	subConf, _, err := db.ReserveSubmission(ctx, store.Submission{
		ID: "c-conf-s0002", CampaignID: "c-conf", DedupKey: "dk-c2", Purpose: store.PurposeConfirm,
		ParentID: subWin.ID, SourceSHA256: winSHA, SourceExt: ".py",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.FinishSubmission(ctx, subConf.ID, store.SubmissionOutcome{
		State:      store.SubmissionDone,
		GPUMillis:  1600,
		ResultJSON: `{"verdict":"CONFIRMED","champion":"c-conf-s0001","gain_vs_baseline_pct":37.2}`,
	}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.RecordFriction(ctx, store.Friction{
		CampaignID:  "c-conf",
		Source:      store.FrictionAgent,
		Kind:        "missing-capability",
		Signature:   "kb-arch-mismatch",
		Text:        "kb_search arch=rocm missed gfx1100 cards",
		Submissions: []string{"c-conf-s0001"},
	}); err != nil {
		t.Fatal(err)
	}

	if _, err := db.InsertReview(ctx, store.Review{CampaignID: "c-conf", Kind: "claim", TargetID: "c-conf-s0001", Reviewer: store.ReviewerCloseGate, Verdict: "CONFIRMED", Passed: true}); err != nil {
		t.Fatal(err)
	}
	if err := db.UpdateCampaignProgress(ctx, "c-conf", new("c-conf-s0001"), 0, "closed", new("done")); err != nil {
		t.Fatal(err)
	}

	liveDir := t.TempDir()
	repConf, err := RunFlywheelCycle(ctx, db, FlywheelConfig{
		RunID:        "fw-conf",
		CampaignID:   "c-conf",
		CampaignDir:  campDir,
		StateDir:     stateDir,
		LiveDir:      liveDir,
		OutDir:       filepath.Join(outDir, "conf"),
		EvalCmd:      `sh -c 'if [ "$1" = "no_harness" ]; then echo "{\"score\":0,\"input_tokens\":500,\"output_tokens\":100,\"calls\":1}"; elif [ -f "$2/kb/slow-fast-lessons.md" ]; then echo "{\"score\":1,\"input_tokens\":400,\"output_tokens\":80,\"calls\":1}"; else echo "{\"score\":0,\"input_tokens\":600,\"output_tokens\":120,\"calls\":1}"; fi' _ {label} {arm_dir}`,
		HarnessTasks: []HarnessEvalTask{{ID: "conf-task-1", Query: "tiling-smem"}},
	})
	if err != nil {
		t.Fatalf("RunFlywheelCycle(conf): %v", err)
	}
	if repConf.CurateReport.PairsAdded != 1 {
		t.Fatalf("expected 1 verified slow->fast pair from CONFIRMED campaign, got %+v", repConf.CurateReport)
	}
	if !repConf.HarnessRSI.Approved {
		t.Fatalf("expected real Stage B/C evaluator to approve reflective candidate, got %+v", repConf.HarnessRSI)
	}

	// Without EvalCmd / ShadowConfig / corpus tasks, flywheel must NOT self-approve HarnessRSI.
	repSkip, err := RunFlywheelCycle(ctx, db, FlywheelConfig{
		RunID:       "fw-skip",
		CampaignID:  "c-conf",
		CampaignDir: campDir,
		StateDir:    stateDir,
		LiveDir:     t.TempDir(),
		OutDir:      filepath.Join(outDir, "skip"),
	})
	if err != nil {
		t.Fatalf("RunFlywheelCycle(skip): %v", err)
	}
	if repSkip.HarnessRSI.Approved || !strings.Contains(strings.Join(repSkip.HarnessRSI.Reasons, " "), "substring self-grading has been removed") {
		t.Fatalf("expected HarnessRSI skipped without real evaluator, got %+v", repSkip.HarnessRSI)
	}
}
