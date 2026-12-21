package harness

import (
	"context"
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
	if _, err := os.Stat(filepath.Join(stateDir, verifierRulesFile)); !os.IsNotExist(err) {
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

	// Trivial task passing under no_harness must fail gate.
	triv, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:            "hv-triv",
		CampaignID:           "c-hrsi",
		StateDir:             stateDir,
		BaseTree:             base,
		RequireNoHarnessFail: true,
		Tasks:                []HarnessEvalTask{{ID: "trivial", ForbiddenTokens: []string{"never_here"}}},
	})
	if err != nil || triv.Approved || len(triv.InvalidTasksNoHarm) != 1 {
		t.Fatalf("expected trivial no_harness task rejected, got %+v err=%v", triv, err)
	}

	// Real gate: grader leak candidate rejected, valid reflective domain candidate wins & promotes.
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
			{ID: "t1", RequiredTokens: []string{"slow-fast-lessons"}},
			{ID: "t2", RequiredTokens: []string{"opt-playbook"}},
		},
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
	memRoot := t.TempDir()

	// Seed a real optimize-summary-style run via Flywheel.
	summaryPath := filepath.Join(t.TempDir(), "opt.json")
	raw := `{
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
	_ = memRoot // keep optional path unused in this summary-only test

	rep, err := RunFlywheelCycle(ctx, db, FlywheelConfig{
		RunID:             "fw-test",
		CampaignID:        "c-fw",
		ArchTag:           "gfx1100",
		OracleVersion:     "oracle-v2",
		StateDir:          stateDir,
		OutDir:            outDir,
		SummaryPaths:      []string{summaryPath},
		MinClusterRepeats: 2,
		RegradeOverrides: map[string]string{
			"c-fw:it01-r0": "GAIN",
		},
	})
	if err != nil {
		t.Fatalf("RunFlywheelCycle: %v", err)
	}
	if rep.CurateReport.PairsAdded == 0 {
		t.Fatalf("expected >=1 slow->fast pair, got %+v", rep.CurateReport)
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
