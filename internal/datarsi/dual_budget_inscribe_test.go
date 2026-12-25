package datarsi

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCompareDualBudgetArmsFlip(t *testing.T) {
	// Mirrors arXiv:2612.36303 Fig. 1: heavy agent leads at K=4 candidates, lean loop leads at B=80K billed tokens.
	arms := []ArmBudgetCurve{
		{
			Arm: "heavy_agent",
			Points: []BudgetPoint{
				{CandidateIndex: 1, CumulativeBilledTokens: 20000, Score: 4.0},
				{CandidateIndex: 2, CumulativeBilledTokens: 40000, Score: 7.5},
				{CandidateIndex: 3, CumulativeBilledTokens: 60000, Score: 10.0},
				{CandidateIndex: 4, CumulativeBilledTokens: 80000, Score: 12.0},
			},
		},
		{
			Arm: "lean_loop",
			Points: []BudgetPoint{
				{CandidateIndex: 1, CumulativeBilledTokens: 3000, Score: 2.0},
				{CandidateIndex: 2, CumulativeBilledTokens: 6000, Score: 4.0},
				{CandidateIndex: 3, CumulativeBilledTokens: 9000, Score: 6.0},
				{CandidateIndex: 4, CumulativeBilledTokens: 12000, Score: 8.5},
				{CandidateIndex: 12, CumulativeBilledTokens: 50000, Score: 14.0},
				{CandidateIndex: 18, CumulativeBilledTokens: 80000, Score: 18.4},
			},
		},
	}
	cmp := CompareDualBudgetArms(arms, 0, 80000)
	if cmp.CommonCandidateCap != 4 {
		t.Fatalf("expected common candidate cap 4, got %d", cmp.CommonCandidateCap)
	}
	if !cmp.LeaderFlipped || cmp.FlippedPairs != 1 || cmp.TotalPairs != 1 {
		t.Fatalf("expected leader flip and 1/1 flipped pair, got %+v", cmp)
	}
	if cmp.RankByCandidates[0] != "heavy_agent" || cmp.RankByTokenBudget[0] != "lean_loop" {
		t.Fatalf("unexpected rankings: byCand=%v byTok=%v", cmp.RankByCandidates, cmp.RankByTokenBudget)
	}
}

func TestAncestryReuseAndSessionTokens(t *testing.T) {
	subs := []store.Submission{
		{ID: "c-s0001", Purpose: "score", ParentID: "root", State: store.SubmissionDone},
		{ID: "c-s0002", Purpose: "score", ParentID: "c-s0001", State: store.SubmissionDone},
		{ID: "c-s0003", Purpose: "score", ParentID: "c-s0001", State: store.SubmissionDone}, // older non-best parent!
	}
	parsed := []rawTrajectoryResult{
		{Verdict: "GAIN", Accepted: true, GeomeanSpeedup: 2.0},
		{Verdict: "GAIN", Accepted: true, GeomeanSpeedup: 2.5},
		{Verdict: "GAIN", Accepted: true, GeomeanSpeedup: 4.0}, // delta=1.5 out of 3.0 -> large older gain
	}
	anc := computeAncestryReuse(subs, parsed)
	if anc.ImprovingSubmissions != 3 || anc.GreedyBestParents != 2 || anc.OlderArchiveParents != 1 {
		t.Fatalf("unexpected ancestry stats: %+v", anc)
	}
	if anc.LargeImprovements != 3 || anc.LargeOlderArchiveParents != 1 {
		t.Fatalf("unexpected large ancestry stats: %+v", anc)
	}

	dir := t.TempDir()
	sessDir := filepath.Join(dir, "sessions")
	if err := os.MkdirAll(sessDir, 0o755); err != nil {
		t.Fatal(err)
	}
	logPath := filepath.Join(sessDir, "001.log")
	logLine := `{"type":"assistant","message":{"usage":{"input_tokens":1000,"cache_creation_input_tokens":200,"cache_read_input_tokens":500,"output_tokens":100}}}` + "\n"
	if err := os.WriteFile(logPath, []byte(logLine), 0o644); err != nil {
		t.Fatal(err)
	}
	journal := `{"session":1,"log":"001.log","usage":{"input_tokens":99999}}` + "\n"
	if err := os.WriteFile(filepath.Join(sessDir, "sessions.jsonl"), []byte(journal), 0o644); err != nil {
		t.Fatal(err)
	}
	ledger := computeSessionTokenLedger(dir, 2)
	if ledger == nil {
		t.Fatal("expected non-nil token ledger")
	}
	// 1000 + 1.25*200 + 0.10*500 + 3.0*100 = 1000 + 250 + 50 + 300 = 1600
	if ledger.BilledEquivalentTokens != 1600 || ledger.BilledTokensPerValidSubmit != 800 {
		t.Fatalf("unexpected billed tokens: %+v", ledger)
	}
}

func TestInScribeResidualRescueAndNoLeak(t *testing.T) {
	badCases := []TeacherDiagnosis{
		{FailureType: "implementation", Hypothesis: "ok", OverlookedEvidence: "use ```python code```", NextDirection: "fix", SuccessCheck: "pass"},
		{FailureType: "implementation", Hypothesis: "ok", OverlookedEvidence: "EXACT_SHAPE_ROUTE dict", NextDirection: "fix", SuccessCheck: "pass"},
		{FailureType: "implementation", Hypothesis: "ok", OverlookedEvidence: "seed=42 failed", NextDirection: "fix", SuccessCheck: "pass"},
		{FailureType: "implementation", Hypothesis: "ok", OverlookedEvidence: "sk-1234567890abcdef", NextDirection: "fix", SuccessCheck: "pass"},
	}
	for i, tc := range badCases {
		if err := ValidateHintNoLeak(tc); err == nil {
			t.Fatalf("case %d should have been rejected by ValidateHintNoLeak: %+v", i, tc)
		}
	}

	infraOnly := []Trajectory{{EpisodeID: "e-infra", Verdict: "INFRA_ERROR", MaskSample: true}}
	if _, err := SynthesizeResidualDiagnosis(infraOnly, nil); err == nil {
		t.Fatal("expected error for infra-only residual group")
	}
	ctrlOnly := []Trajectory{{EpisodeID: "e-root", Verdict: "CONTROL_ONLY"}}
	if _, err := SynthesizeResidualDiagnosis(ctrlOnly, nil); err == nil {
		t.Fatal("expected error for CONTROL_ONLY anchor group")
	}
	regDiag, err := SynthesizeResidualDiagnosis([]Trajectory{{EpisodeID: "e-reg", Verdict: "REGRESSION_VS_PARENT", FailClass: "regression", BottleneckTag: "memory_bw"}}, nil)
	if err != nil || regDiag.FailureType != "planning" {
		t.Fatalf("expected regression to map to planning, got err=%v diag=%+v", err, regDiag)
	}

	tmp := t.TempDir()
	dbPath := filepath.Join(tmp, "campaigns.db")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ctx := context.Background()
	if err := EnsureSchema(ctx, db); err != nil {
		t.Fatal(err)
	}
	insertTraj := func(ep, parent, verdict, failClass, trace string, sol float64) {
		t.Helper()
		_, err := db.Raw().ExecContext(ctx, `
			INSERT INTO datarsi_trajectories (
				episode_id, campaign_id, chain_id, turn_index, parent_id, family, bottleneck_tag,
				arch_tag, oracle_version, verdict, original_verdict, regraded, sol_score, sol_delta,
				speedup_pct, discounted_sol_return, compile_recovered, is_anti_hack_negative,
				template_hash, difficulty_bucket, fail_class, cases_json, trace_excerpt, summary, created_at
			) VALUES (?, 'c1', 'ch1', 0, ?, 'f', 'memory_bw', 'gfx1100', 'v1', ?, ?, 0, ?, 0, 0, ?, 0, 0, ?, 'hard', ?, '["1"]', ?, ?, '2026-12-25T00:00:00Z')`,
			ep, parent, verdict, verdict, sol, sol, ep+"-tpl", failClass, trace, trace)
		if err != nil {
			t.Fatal(err)
		}
	}
	// Group 1: mixed variance (retained normally)
	insertTraj("g1-gain", "p1", "GAIN", "", "fast", 0.5)
	insertTraj("g1-reg", "p1", "REGRESSION_VS_PARENT", "perf", "slower", 0.0)
	// Group 2: all-failure zero-variance residual group (should be rescued 1:1 clean + hinted)
	insertTraj("g2-fail1", "p2", "INCORRECT_ORACLE", "precision", "output diverged on seed=42 with EXACT_SHAPE_ROUTE", 0.0)
	insertTraj("g2-fail2", "p2", "INCORRECT_ORACLE", "precision", "bf16 tolerance exceeded", 0.0)

	outPath := filepath.Join(tmp, "out.jsonl")
	m, err := ExportDatasetArm(ctx, db, ExportArmOptions{
		CampaignID:          "c1",
		Arm:                 ArmRewritten,
		OutPath:             outPath,
		RescueResidualHints: true,
	})
	if err != nil {
		t.Fatalf("ExportDatasetArm failed: %v", err)
	}
	if m.Stats["residual_groups_rescued"] != 1 || m.Stats["residual_pairs_emitted"] != 2 {
		t.Fatalf("unexpected residual rescue stats: %+v", m.Stats)
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	var cleanSeen, hintedSeen bool
	var cleanGK, hintedGK string
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		var rec DataSampleV2
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatal(err)
		}
		if rec.HintVariant == "clean" {
			cleanSeen = true
			cleanGK = rec.GroupKey
			if rec.TeacherHint != nil || rec.HintLossMasked {
				t.Fatalf("clean record must not carry hint or mask: %+v", rec)
			}
		}
		if rec.HintVariant == "hinted" {
			hintedSeen = true
			hintedGK = rec.GroupKey
			if !rec.HintLossMasked || rec.TeacherHint == nil {
				t.Fatalf("hinted record must carry masked teacher hint: %+v", rec)
			}
			if err := ValidateHintNoLeak(*rec.TeacherHint); err != nil {
				t.Fatalf("exported hint failed leak check: %v", err)
			}
		}
	}
	if !cleanSeen || !hintedSeen || cleanGK == hintedGK {
		t.Fatalf("expected distinct 1:1 clean/hinted records, clean=%v(%q) hinted=%v(%q)", cleanSeen, cleanGK, hintedSeen, hintedGK)
	}
}
