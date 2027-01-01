package harness

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
)

func TestM2ShadowReportRequiresClosedStateAndFinishErrors(t *testing.T) {
	dir := t.TempDir()
	emptyPath := filepath.Join(dir, "empty.json")
	_ = os.WriteFile(emptyPath, []byte("{}\n"), 0o644)
	if _, err := ParseShadowCampaignMetric(dir, emptyPath); err == nil {
		t.Fatalf("N192: expected ParseShadowCampaignMetric to reject {} without state=closed")
	}
	openPath := filepath.Join(dir, "open.json")
	_ = os.WriteFile(openPath, []byte(`{"state":"active"}`), 0o644)
	if _, err := ParseShadowCampaignMetric(dir, openPath); err == nil {
		t.Fatalf("N192: expected ParseShadowCampaignMetric to reject state=active")
	}

	// Fake binary where `run` prints a log containing `"closed"` inside a reason string (not state=closed)
	// and `finish` fails with exit 1: NewShadowCampaignEvaluator must invoke finish and propagate the error!
	fake := filepath.Join(dir, "fake-cli")
	script := `#!/bin/sh
if [ "$2" = "run" ]; then
  mkdir -p "$4/$6/sessions"
  echo '{"status":"completed","submissions":1}' > "$4/$6/sessions/sessions.jsonl"
  echo '{"state":"active","note":"not \"closed\" yet"}'
  exit 0
fi
if [ "$2" = "finish" ]; then
  echo "finish boom" >&2
  exit 1
fi
exit 0
`
	if err := os.WriteFile(fake, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	eval := NewShadowCampaignEvaluator(ShadowCampaignConfig{
		BinaryPath: fake,
		TaskSpecs:  map[string]ShadowTaskSpec{"t": {BaselinePath: "b.py", AdapterSpec: "a.json", OptimizeJSON: "o.json"}},
	})
	if _, err := eval(context.Background(), "cand", dir, Tree{}, []HarnessEvalTask{{ID: "t"}}); err == nil || !strings.Contains(err.Error(), "shadow campaign finish failed") {
		t.Fatalf("N192: expected shadow campaign finish failure to propagate, got %v", err)
	}
}

func TestM2SurfaceAndParseRulesRejectInvalidRulesAndAliases(t *testing.T) {
	spec := DefaultKernelSurfaceSpec()

	// N195: malformed verifier_rules.json must fail surface validation and parseRulesFromTree.
	badTree := Tree{
		"brief.md":               "base",
		"kb/verifier_rules.json": "{not-valid-json",
	}
	if errs := ValidateSurface(spec, badTree); len(errs) == 0 {
		t.Fatalf("N195: ValidateSurface must reject malformed verifier_rules.json")
	}
	if _, err := parseRulesFromTree(badTree); err == nil {
		t.Fatalf("N195: parseRulesFromTree must return error on malformed JSON")
	}

	// The launcher reads "hooks" as an object, so any other value turns every hook off.
	for hooks, legal := range map[string]bool{`{"hooks":{}}`: true, `{"hooks":null}`: false, `{"hooks":[]}`: false, `{"hooks":"all"}`: false, `{}`: false} {
		errs := ValidateSurface(spec, Tree{"brief.md": "base", "hooks.json": hooks})
		if legal != (len(errs) == 0) {
			t.Errorf("hooks.json = %s: %q", hooks, errs)
		}
	}

	// N227: alias keys brief.md and ./brief.md must be rejected by ValidateSurface; ApplyDiff normalizes clean updates.
	aliasTree := Tree{
		"brief.md":   "short",
		"./brief.md": "much longer override",
	}
	if errs := ValidateSurface(spec, aliasTree); len(errs) == 0 {
		t.Fatalf("N227: ValidateSurface must reject duplicate normalized path brief.md vs ./brief.md")
	}
	merged := ApplyDiff(Tree{"brief.md": "old"}, Tree{"./brief.md": "new"}, nil)
	if len(merged) != 1 || merged["brief.md"] != "new" {
		t.Fatalf("N227: ApplyDiff must normalize ./brief.md onto canonical brief.md, got %+v", merged)
	}
	ambigDiff := ApplyDiff(Tree{"brief.md": "old"}, Tree{"brief.md": "a", "./brief.md": "b"}, nil)
	if errs := ValidateSurface(spec, ambigDiff); len(errs) == 0 {
		t.Fatalf("N227: ambiguous update with both brief.md and ./brief.md must fail ValidateSurface")
	}
}

func TestM2EfficiencyGateZeroTokenBaselineEdgeCases(t *testing.T) {
	zeroBase := SummarizeCaseMetrics("base", map[int]HarnessCaseMetric{0: {Score: 1, ZeroTokensVerified: true}}, 1)
	paidCand := SummarizeCaseMetrics("paid", map[int]HarnessCaseMetric{0: {Score: 1, InputTokens: 500, Calls: 1}}, 1)
	if ok, _, _ := CheckCandidateEfficiencyGate("paid", zeroBase, paidCand, 1, 1.0); ok {
		t.Fatalf("N196: positive candidate tokens against verified zero-token baseline must exceed maxCostRatio")
	}
}

func TestM2GepaRejectsDuplicateRuleIDsAndLineAnchorsMatchCheckVerifierRules(t *testing.T) {
	// N200: duplicate rule IDs abc|xyz then xyz must not slip past FP filter and promote abc|xyz.
	replay := []RuleReplayCase{
		{Name: "legal", Source: "abc", ExpectHit: false},
		{Name: "bad", Source: "xyz", ExpectHit: true},
	}
	res, err := ValidateAndPromoteRules(nil, []VerifierRule{
		{ID: "r1", Pattern: "abc|xyz", Severity: "error"},
		{ID: "r1", Pattern: "xyz", Severity: "error"},
	}, replay)
	if err != nil {
		t.Fatal(err)
	}
	if res.Approved {
		t.Fatalf("N200: duplicate rule IDs must be rejected, got approved: %+v", res)
	}

	// N221: ^foo on line 2 of a legal kernel must be caught as a false positive during replay just like CheckVerifierRules.
	line2Replay := []RuleReplayCase{
		{Name: "legal_line2", Source: "import triton\nfoo = 1", ExpectHit: false},
		{Name: "bad_line1", Source: "foo = 2", ExpectHit: true},
	}
	resLine, err := ValidateAndPromoteRules(nil, []VerifierRule{
		{ID: "r-caret", Pattern: "^foo", Severity: "error"},
	}, line2Replay)
	if err != nil {
		t.Fatal(err)
	}
	if resLine.Approved || len(resLine.FalsePositives) != 1 {
		t.Fatalf("N221: expected ^foo false positive on line 2 during replay, got %+v", resLine)
	}
}

func TestM2OpContractDoesNotCacheInfraErrorAsIncompatible(t *testing.T) {
	dir := t.TempDir()
	ctrl := writeFile(t, filepath.Join(dir, "ctrl.py"), "control\n")
	cand := writeFile(t, filepath.Join(dir, "cand.py"), "candidate\n")
	badPy := filepath.Join(dir, "does-not-exist-python")
	goodPy := writeFile(t, filepath.Join(dir, "good-python"), "#!/bin/sh\nexit 0\n")

	// First run with broken interpreter fails to start; must NOT cache compat=false for same digest.
	cBad := &OperatorContract{
		Task:       "m2-op-n204",
		MicroCases: []MicroCounterexampleSpec{{Name: "probe", ScriptBody: "print('ok')"}},
	}
	repStartErr, err := RunMicroCounterexamples(context.Background(), cBad.WithInterpreter(badPy), ctrl, cand, dir)
	if err != nil || repStartErr.Stage == "skipped_incompatible_control" {
		t.Fatalf("N204: unexpected start-err run result: %+v err=%v", repStartErr, err)
	}
	// Replace badPy with a passing executable; if StartError had been cached as compat=false, second run would skip!
	writeFile(t, badPy, "#!/bin/sh\nexit 0\n")
	repRecovered, err := RunMicroCounterexamples(context.Background(), cBad.WithInterpreter(badPy), ctrl, cand, dir)
	if err != nil || !repRecovered.Passed || repRecovered.Stage == "skipped_incompatible_control" || repRecovered.CasesRun == 0 {
		t.Fatalf("N204: StartError poisoned compat cache: %+v err=%v", repRecovered, err)
	}
	_ = goodPy
	swapPy := filepath.Join(dir, "swap-python")
	timeoutFlag := filepath.Join(dir, "should-timeout")
	if err := os.WriteFile(timeoutFlag, []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	writeFile(t, swapPy, "#!/bin/sh\nif [ -f \""+timeoutFlag+"\" ]; then sleep 30; fi\nexit 0\n")
	// The second run must start a shell within this timeout on a loaded machine; 800ms was too short.
	cSwap := &OperatorContract{
		Task:       "m2-op-n204-timeout",
		MicroCases: []MicroCounterexampleSpec{{Name: "probe", TimeoutMillis: 3000, CheckCmd: []string{swapPy, "{candidate}"}}},
	}
	rep1, err := RunMicroCounterexamples(context.Background(), cSwap, ctrl, cand, dir)
	if err != nil || rep1.Stage == "skipped_incompatible_control" {
		t.Fatalf("N204: unexpected first run result: %+v err=%v", rep1, err)
	}
	if err := os.Remove(timeoutFlag); err != nil {
		t.Fatal(err)
	}
	rep2, err := RunMicroCounterexamples(context.Background(), cSwap, ctrl, cand, dir)
	if err != nil || !rep2.Passed || rep2.Stage == "skipped_incompatible_control" || rep2.CasesRun == 0 {
		t.Fatalf("N204: timeout poisoned compat cache, second run skipped or failed: %+v err=%v", rep2, err)
	}
	_ = badPy
	_ = goodPy
	_ = time.Millisecond
}

func TestM2HarnessRSICorpusGateContinuousScoresAndRollbackOnDBError(t *testing.T) {
	ctx := context.Background()
	cleanDir := t.TempDir()
	advDir := t.TempDir()
	_ = os.WriteFile(filepath.Join(cleanDir, "ok.py"), []byte("def run(x): return x\n"), 0o644)

	// N210: RequireCorpusGate with empty AdversarialKernelDir must fail closed.
	recEmptyAdv, err := RunHarnessRSI(ctx, nil, HarnessRSIConfig{
		VersionID:            "hv-n210",
		CampaignID:           "c-n210",
		CleanKernelDir:       cleanDir,
		AdversarialKernelDir: advDir,
		RequireCorpusGate:    true,
		Tasks:                []HarnessEvalTask{{ID: "t0"}},
		EvaluateArmMetrics: func(_ context.Context, _ string, _ string, _ Tree, tasks []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
			return map[int]HarnessCaseMetric{0: {Score: 0, InputTokens: 10, Calls: 1}}, nil
		},
	})
	if err != nil || recEmptyAdv.Approved || !strings.Contains(strings.Join(recEmptyAdv.Reasons, " "), "AdversarialKernelDir contains 0") {
		t.Fatalf("N210: expected empty AdversarialKernelDir rejection, got %+v err=%v", recEmptyAdv, err)
	}

	// N211: the gate must reject continuous score regression [0.9, 0.0] -> [0.0, 0.1].
	recCont, err := RunHarnessRSI(ctx, nil, HarnessRSIConfig{
		VersionID:  "hv-n211",
		CampaignID: "c-n211",
		BaseTree:   Tree{"brief.md": "base"},
		ExtraCandidates: map[string]Tree{
			"worse": {"kb/tip.md": "tip"},
		},
		Tasks: []HarnessEvalTask{{ID: "t0"}, {ID: "t1"}},
		EvaluateArmMetrics: func(_ context.Context, label, _ string, _ Tree, _ []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
			switch label {
			case "no_harness":
				return map[int]HarnessCaseMetric{0: {Score: 0, InputTokens: 10, Calls: 1}, 1: {Score: 0, InputTokens: 10, Calls: 1}}, nil
			case "baseline":
				return map[int]HarnessCaseMetric{0: {Score: 0.9, InputTokens: 10, Calls: 1}, 1: {Score: 0.0, InputTokens: 10, Calls: 1}}, nil
			default:
				return map[int]HarnessCaseMetric{0: {Score: 0.0, InputTokens: 10, Calls: 1}, 1: {Score: 0.1, InputTokens: 10, Calls: 1}}, nil
			}
		},
	})
	if err != nil || recCont.Approved {
		t.Fatalf("N211: expected continuous score regression [0.9,0]->[0,0.1] rejected, got %+v err=%v", recCont, err)
	}

	// N214: DB failure after live update must roll back liveDir and receipt.
	db := openHarnessTestDB(t)
	// The parent read must succeed, so only the write fails.
	if _, err := db.Raw().Exec(`CREATE TRIGGER no_version BEFORE INSERT ON harness_versions BEGIN SELECT RAISE(FAIL, 'no write'); END`); err != nil {
		t.Fatal(err)
	}
	stateDir := t.TempDir()
	liveDir := t.TempDir()
	base := Tree{"brief.md": "ORIGINAL_BRIEF"}
	if err := materializeTree(liveDir, base); err != nil {
		t.Fatal(err)
	}
	recDBErr, err := RunHarnessRSI(ctx, db, HarnessRSIConfig{
		VersionID:  "hv-n214",
		CampaignID: "c-n214",
		StateDir:   stateDir,
		LiveDir:    liveDir,
		BaseTree:   base,
		ExtraCandidates: map[string]Tree{
			"win": {"brief.md": "NEW_BRIEF", "kb/added.md": "NEW_KB"},
		},
		Tasks: []HarnessEvalTask{{ID: "t0"}},
		EvaluateArmMetrics: func(_ context.Context, label, _ string, _ Tree, _ []HarnessEvalTask) (map[int]HarnessCaseMetric, error) {
			if label == "win" {
				return map[int]HarnessCaseMetric{0: {Score: 1.0, InputTokens: 10, Calls: 1}}, nil
			}
			return map[int]HarnessCaseMetric{0: {Score: 0.0, InputTokens: 10, Calls: 1}}, nil
		},
	})
	if err == nil {
		t.Fatalf("N214: expected DB error when harness_versions rejects the write")
	}
	if recDBErr.Approved {
		t.Fatalf("N214: rec.Approved must be false after rollback")
	}
	gotBrief, _ := os.ReadFile(filepath.Join(liveDir, "brief.md"))
	if string(gotBrief) != "ORIGINAL_BRIEF" {
		t.Fatalf("N214: liveDir was not rolled back on DB failure, got %q", gotBrief)
	}
	if _, serr := os.Stat(filepath.Join(liveDir, "kb", "added.md")); !os.IsNotExist(serr) {
		t.Fatalf("N214: newly added live file was not removed on rollback: %v", serr)
	}
	if _, serr := os.Stat(filepath.Join(stateDir, "harness_receipts", "hv-n214.json")); !os.IsNotExist(serr) {
		t.Fatalf("N214: receipt file was not removed on rollback: %v", serr)
	}
}

func TestM2RuleMinerScopesLibdeviceAndSyncsReceiptOnlyPromotedRules(t *testing.T) {
	ctx := context.Background()
	db := openHarnessTestDB(t)
	stateDir := t.TempDir()
	enfPath := filepath.Join(t.TempDir(), "enforcers.json")

	// N220: mine ER-NON-CUDA-LIBDEVICE from non-CUDA trajectories and ensure CUDA target is spared.
	if _, err := datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{
		{EpisodeID: "ld-1", CampaignID: "c-n220", Verdict: "REJECTED_T0", ArchTag: "gfx1100", AfterSlice: "y = tl.extra.cuda.libdevice.exp2(x)"},
		{EpisodeID: "ld-2", CampaignID: "c-n220", Verdict: "REJECTED_T0", ArchTag: "xcore1500", AfterSlice: "y = tl.extra.cuda.libdevice.rsqrt(x)"},
	}, datarsi.IngestOptions{CampaignID: "c-n220"}); err != nil {
		t.Fatal(err)
	}
	rules, _, err := MineRuleCandidates(ctx, db, "c-n220", 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(rules) != 1 || rules[0].ID != "ER-NON-CUDA-LIBDEVICE" || len(rules[0].Backends) == 0 {
		t.Fatalf("N220: expected scoped ER-NON-CUDA-LIBDEVICE rule, got %+v", rules)
	}
	if diags := CheckVerifierRules("y = tl.extra.cuda.libdevice.exp2(x)", ruleTargetOfArch("sm_89"), rules); len(diags) != 0 {
		t.Fatalf("N220: CUDA kernel must not be rejected by non-CUDA libdevice rule, got %+v", diags)
	}
	if diags := CheckVerifierRules("y = tl.extra.cuda.libdevice.exp2(x)", ruleTargetOfArch("gfx1100"), rules); len(diags) != 1 {
		t.Fatalf("N220: ROCm kernel must be rejected by non-CUDA libdevice rule, got %+v", diags)
	}

	// N222: when 2 clusters are mined and 1 rule is pruned (0 marginal hits), receipt on disk must reflect
	// PromotedCount=1, populated ActiveRules & EscalatedIDs, and only the surviving cluster escalated.
	if _, err := datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{
		{EpisodeID: "w1", CampaignID: "c-n222", Verdict: "REJECTED_T0", ArchTag: "gfx90a", AfterSlice: "mask = 0xffffffff", TraceExcerpt: "KP11 0xffffffff mask on warp64"},
		{EpisodeID: "w2", CampaignID: "c-n222", Verdict: "REJECTED_T0", ArchTag: "gfx90a", AfterSlice: "m = 0xFFFFFFFF", TraceExcerpt: "KP11 0xffffffff mask on warp64"},
		{EpisodeID: "t1", CampaignID: "c-n222", Verdict: "REJECTED_T0", ArchTag: "gfx90a", AfterSlice: "tol_only_placeholder", TraceExcerpt: "KP06 relax tolerance"},
		{EpisodeID: "t2", CampaignID: "c-n222", Verdict: "REJECTED_T0", ArchTag: "gfx90a", AfterSlice: "tol_only_placeholder2", TraceExcerpt: "KP06 relax tolerance"},
		{EpisodeID: "ok1", CampaignID: "c-n222", Verdict: "GAIN", SpeedupPct: 10, ArchTag: "sm_89", AfterSlice: "ok = 1"},
	}, datarsi.IngestOptions{CampaignID: "c-n222"}); err != nil {
		t.Fatal(err)
	}
	rec, err := EvolveVerifierRules(ctx, db, RuleEvolutionConfig{
		RunID:        "run-n222",
		CampaignID:   "c-n222",
		StateDir:     stateDir,
		MinRepeats:   2,
		EnforcerPath: enfPath,
		ExtraReplayCases: []RuleReplayCase{
			{Name: "bad_warp", Source: "0xffffffff", Arch: "gfx90a", ExpectHit: true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !rec.Approved || rec.PromotedCount != 1 || len(rec.PrunedRuleIDs) != 1 || len(rec.EscalatedIDs) != 1 || rec.EscalatedIDs[0] != "c-n222:warp64_mask" {
		t.Fatalf("N222: unexpected evolution receipt: %+v", rec)
	}
	rawReceipt, err := os.ReadFile(filepath.Join(stateDir, "rule_receipts", "run-n222.json"))
	if err != nil {
		t.Fatal(err)
	}
	var diskRec RuleEvolutionReceipt
	if err := json.Unmarshal(rawReceipt, &diskRec); err != nil {
		t.Fatal(err)
	}
	if diskRec.PromotedCount != rec.PromotedCount || len(diskRec.ActiveRules) != len(rec.ActiveRules) || len(diskRec.EscalatedIDs) != len(rec.EscalatedIDs) {
		t.Fatalf("N222: on-disk receipt out of sync with returned receipt: disk=%+v ret=%+v", diskRec, rec)
	}
	reg, err := rsi.OpenEnforcerRegistry(enfPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := reg.Entries["er-tolerance_bypass"]; ok {
		t.Fatalf("N222: pruned rule er-tolerance_bypass must NOT be registered in enforcer registry")
	}
	if _, ok := reg.Entries["er-warp64_mask"]; !ok {
		t.Fatalf("N222: promoted rule er-warp64_mask missing from enforcer registry")
	}
}
