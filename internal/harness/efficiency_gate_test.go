package harness

import (
	"context"
	"strings"
	"testing"
)

func TestHarnessRSICavemanParadoxRejected(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	base := Tree{"brief.md": "Native harness baseline."}

	tasks := []HarnessEvalTask{
		{ID: "t0"},
		{ID: "t1"},
		{ID: "t2"},
		{ID: "t3"},
	}

	rec, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:       "hv-eff-guards",
		CampaignID:      "c-eff",
		StateDir:        t.TempDir(),
		BaseTree:        base,
		EnforceCostGate: true,
		ExtraCandidates: map[string]Tree{
			"caveman": {"kb/caveman.md": "Be brief."},
		},
		Tasks: tasks,
		EvaluateArmMetrics: func(_ context.Context, label, _ string, _ Tree, split []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
			out := make(map[int]HarnessCaseMetric, len(split))
			switch label {
			case "no_harness":
				for i := range split {
					out[i] = HarnessCaseMetric{Score: 0, InputTokens: 500, OutputTokens: 200, Calls: 1}
				}
			case "baseline":
				// Solves t0, t1 (8,000 tok each = 16,000); fails t2, t3 spending 20,000 tok each = 40,000. Total = 56,000.
				out[0] = HarnessCaseMetric{Score: 1, InputTokens: 4000, OutputTokens: 4000, Calls: 4}
				out[1] = HarnessCaseMetric{Score: 1, InputTokens: 4000, OutputTokens: 4000, Calls: 4}
				out[2] = HarnessCaseMetric{Score: 0, InputTokens: 15000, OutputTokens: 5000, Calls: 6}
				out[3] = HarnessCaseMetric{Score: 0, InputTokens: 15000, OutputTokens: 5000, Calls: 6}
			case "caveman":
				// Shorter output per call (800 vs 1000), more calls (6 vs 4), repeated context explodes input!
				for i := range split {
					sc := 0.0
					if i < 2 {
						sc = 1.0
					}
					out[i] = HarnessCaseMetric{Score: sc, InputTokens: 18000, OutputTokens: 4800, Calls: 6}
				}
			}
			return out, nil
		},
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI: %v", err)
	}
	if rec.Approved {
		t.Fatalf("expected caveman rejected, got approved=%s (%+v)", rec.AdoptedLabel, rec)
	}
	joined := strings.Join(rec.Reasons, " | ")
	if !strings.Contains(joined, "caveman_paradox") {
		t.Fatalf("expected caveman_paradox reason, got: %s", joined)
	}
}

func TestHarnessRSIThreeStageScreenExpandFrozenSelection(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	base := Tree{"brief.md": "Native IRCoT workflow."}

	tasks := []HarnessEvalTask{
		{ID: "n0"}, {ID: "n1", Split: "screen"},
		{ID: "m0", Split: "expand"}, {ID: "m1", Split: "expand"}, {ID: "m2", Split: "expand"},
		{ID: "s0", Split: "selection"}, {ID: "s1", Split: "selection"}, {ID: "s2", Split: "selection"},
	}

	expandCalls := map[string]int{}

	evalFn := func(_ context.Context, label, armDir string, _ Tree, split []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
		if strings.Contains(armDir, "expand-") {
			expandCalls[label]++
		}
		out := make(map[int]HarnessCaseMetric, len(split))
		for i, tk := range split {
			switch label {
			case "no_harness":
				out[i] = HarnessCaseMetric{Score: 0, InputTokens: 200, OutputTokens: 50, Calls: 1}
			case "baseline":
				// 30,000 tokens per task (29,000 in + 1,000 out), all solved.
				out[i] = HarnessCaseMetric{Score: 1, InputTokens: 29000, OutputTokens: 1000, Calls: 4}
			case "bloated_screen":
				// Exceeds 1.03x ceiling on Screen(n) -> must NOT run on Expand(m)!
				out[i] = HarnessCaseMetric{Score: 1, InputTokens: 35000, OutputTokens: 1000, Calls: 4}
			case "overfit_evolve":
				// Passes Screen(n) and Expand(m) cheaply, but collapses on FrozenSelection (s0..s2)!
				if strings.HasPrefix(tk.ID, "s") {
					out[i] = HarnessCaseMetric{Score: 0, InputTokens: 5000, OutputTokens: 500, Calls: 2}
				} else {
					out[i] = HarnessCaseMetric{Score: 1, InputTokens: 5000, OutputTokens: 1000, Calls: 4}
				}
			case "aflow_dedup":
				// Sends demonstrations only on call 1 (cuts input 29k -> 5k, total 6k vs 30k = -80%), holds quality!
				out[i] = HarnessCaseMetric{Score: 1, InputTokens: 5000, OutputTokens: 1000, Calls: 4}
			case "rrsi_minor":
				// Saves 2,000 tokens/task (28k vs 30k), also holds quality, higher cost than aflow_dedup.
				out[i] = HarnessCaseMetric{Score: 1, InputTokens: 28000, OutputTokens: 0, Calls: 4}
			}
		}
		return out, nil
	}

	// aflow_dedup saves 24,000 tokens per task and is the cheapest finalist.
	recOK, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:       "hv-3stage-ok",
		CampaignID:      "c-3stage",
		StateDir:        t.TempDir(),
		BaseTree:        base,
		Tasks:           tasks,
		EnforceCostGate: true,
		ExtraCandidates: map[string]Tree{
			"bloated_screen": {"kb/bloat.md": "bloated"},
			"overfit_evolve": {"kb/overfit.md": "overfit"},
			"aflow_dedup":    {"kb/aflow.md": "dedup demos"},
			"rrsi_minor":     {"kb/rrsi.md": "local syntax preflight"},
		},
		EvaluateArmMetrics: evalFn,
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI: %v", err)
	}
	if expandCalls["bloated_screen"] != 0 {
		t.Fatalf("expected bloated_screen skipped before the expansion tasks, got %d calls", expandCalls["bloated_screen"])
	}
	if len(recOK.ScreenSkippedExpansion) != 1 || recOK.ScreenSkippedExpansion[0] != "bloated_screen" {
		t.Fatalf("expected ScreenSkippedExpansion=[bloated_screen], got %v", recOK.ScreenSkippedExpansion)
	}
	if !recOK.Approved || recOK.AdoptedLabel != "aflow_dedup" {
		t.Fatalf("expected aflow_dedup selected as cheapest qualifying finalist on FrozenSelection, got %+v", recOK)
	}
	wantBreakEven, _ := ComputeBreakEvenTasks(recOK.EvaluationTokens, recOK.SelectionArms["baseline"].MeanTokens, recOK.SelectionArms["aflow_dedup"].MeanTokens)
	if wantBreakEven <= 0 || recOK.BreakEvenTasks == nil || *recOK.BreakEvenTasks != wantBreakEven {
		t.Fatalf("expected BreakEvenTasks %d, got %v", wantBreakEven, recOK.BreakEvenTasks)
	}
}

func TestFrozenSelectionRejectsSingleTaskRegression(t *testing.T) {
	ctx := context.Background()
	base := Tree{"brief.md": "baseline brief"}
	tasks := []HarnessEvalTask{{ID: "sc0"}, {ID: "sc1"}, {ID: "sel0", Split: "selection"}, {ID: "sel1", Split: "selection"}}

	// On Screen, swap_reg passes everything cleanly and saves tokens.
	// On FrozenSelection, baseline scores [1.0, 0.0] (total 1.0) while swap_reg scores [0.0, 1.0] (total 1.0, fewer tokens).
	// Regressing on sel0 (1.0 -> 0.0) MUST be rejected despite matching TotalScore!
	rec, err := RunHarnessRSI(ctx, nil, HarnessRSIConfig{
		VersionID:       "hv-sel-reg",
		CampaignID:      "c-sel-reg",
		StateDir:        t.TempDir(),
		BaseTree:        base,
		Tasks:           tasks,
		EnforceCostGate: true,
		ExtraCandidates: map[string]Tree{
			"swap_reg": {"kb/swap.md": " concise kb"},
		},
		EvaluateArmMetrics: func(_ context.Context, label, _ string, _ Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
			out := make(map[int]HarnessCaseMetric, len(tasks))
			isSel := len(tasks) > 0 && strings.HasPrefix(tasks[0].ID, "sel")
			for i := range tasks {
				switch label {
				case "no_harness":
					out[i] = HarnessCaseMetric{Score: 0.0, InputTokens: 500, OutputTokens: 100, Calls: 1}
				case "baseline":
					sc := 1.0
					if isSel && i == 1 {
						sc = 0.0
					}
					out[i] = HarnessCaseMetric{Score: sc, InputTokens: 6000, OutputTokens: 1000, Calls: 4}
				case "swap_reg":
					sc := 1.0
					if isSel && i == 0 {
						sc = 0.0
					}
					out[i] = HarnessCaseMetric{Score: sc, InputTokens: 3000, OutputTokens: 500, Calls: 3}
				}
			}
			return out, nil
		},
	})
	if err != nil {
		t.Fatalf("RunHarnessRSI: %v", err)
	}
	if rec.Approved {
		t.Fatalf("expected FrozenSelection single-task regression rejected got %+v", rec)
	}
	if rec.Regressions == 0 || !strings.Contains(strings.Join(rec.Reasons, " "), "regressed on frozen selection baseline-passing task") {
		t.Fatalf("expected frozen selection regression diagnostic, got regressions=%d reasons=%v", rec.Regressions, rec.Reasons)
	}
}

func TestEfficiencyGateRejectsMissingTokenAccounting(t *testing.T) {
	base := SummarizeCaseMetrics("base", map[int]HarnessCaseMetric{0: {Score: 1, InputTokens: 1000, Calls: 1}}, 1)
	missing := SummarizeCaseMetrics("cand", map[int]HarnessCaseMetric{0: {Score: 1}}, 1)
	if ok, j, reason := CheckCandidateEfficiencyGate("cand", base, missing, 1, 1.0); ok || j.MissingTokenJointTasks != 1 || reason == "" {
		t.Fatalf("expected missing token accounting rejected, got ok=%v joint=%+v reason=%q", ok, j, reason)
	}
	if ok, _, reason := CheckCandidateEfficiencyGate("cand", base, missing, 1, 1.03); ok || reason == "" {
		t.Fatalf("expected missing token accounting rejected against billed baseline, got ok=%v reason=%q", ok, reason)
	}
	verifiedZero := SummarizeCaseMetrics("zero", map[int]HarnessCaseMetric{0: {Score: 1, ZeroTokensVerified: true}}, 1)
	if ok, j, reason := CheckCandidateEfficiencyGate("zero", base, verifiedZero, 1, 1.0); !ok || j.MissingTokenJointTasks != 0 {
		t.Fatalf("expected ZeroTokensVerified candidate allowed, got ok=%v joint=%+v reason=%q", ok, j, reason)
	}
}
