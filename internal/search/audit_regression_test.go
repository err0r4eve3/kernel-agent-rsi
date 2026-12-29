package search

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestBanditTargetCasesUsesMeasuredLaggingFallback(t *testing.T) {
	arch := NewArchive(StrategyMAPElites, 3, 2, 4)
	arch.Record(Candidate{
		ID:              "root",
		Family:          "baseline",
		Valid:           true,
		SpeedupPct:      0,
		CaseLatenciesUs: map[int]float64{1: 10, 3: 12, 8: 80, 10: 120},
	}, "root")
	b := NewBandit()
	rec := b.RecommendNext(arch, []int{1, 3, 8, 10}, nil, nil, nil, []string{"tiling"})
	if len(rec.TargetCases) != 2 || rec.TargetCases[0] != 10 || rec.TargetCases[1] != 8 {
		t.Fatalf("expected lagging cases [10 8], got %v (rationale=%s)", rec.TargetCases, rec.Rationale)
	}
	if strings.Contains(strings.ToLower(rec.Rationale), "high-headroom") {
		t.Fatalf("rationale must not claim high-headroom when headroomUs is empty: %s", rec.Rationale)
	}
}

func TestEvolvedVerifierRulesEnforcedAndPlaybookScopeMatched(t *testing.T) {
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "rsi.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	ctx := context.Background()
	_ = db.EnsureCampaign(ctx, "camp-r4", "camp-r4")

	rule := harness.VerifierRule{
		ID:          "ER-CUSTOM-BAN",
		Description: "reject banned_magic_token",
		Pattern:     `banned_magic_token`,
		Severity:    "error",
	}
	// Check tools.LintAndCheckPatch enforces evolved rule.
	lres := tools.LintAndCheckPatch(nil, tools.LintPatchRequest{
		ParentSource:    "def f():\n    return 1\n",
		FilePath:        "cand.py",
		CandidateSource: "def f():\n    return banned_magic_token\n",
		AllowWholeFile:  true,
		EvolvedRules:    []harness.VerifierRule{rule},
	})
	if lres.OK || lres.ErrorCount == 0 || lres.Errors[0].RuleID != "ER-CUSTOM-BAN" {
		t.Fatalf("expected evolved rule rejection in LintAndCheckPatch, got %+v", lres)
	}

	// Check funnel.RunScreen T0 enforces evolved rule.
	ctrl := filepath.Join(dir, "ctrl.json")
	cand := filepath.Join(dir, "cand.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 100.0, "jitter_pct": 0.2, "correct": true}`), 0o644)
	_ = os.WriteFile(cand, []byte(`{"note": "banned_magic_token", "latency_us": 50.0, "correct": true}`), 0o644)
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	srep, err := funnel.RunScreen(funnel.ScreenConfig{
		ControlPath:   ctrl,
		CandidatePath: cand,
		Cases:         []int{1},
		Verifier:      v,
		OutputDir:     filepath.Join(dir, "scr"),
		EvolvedRules:  []harness.VerifierRule{rule},
	})
	if err != nil {
		t.Fatal(err)
	}
	if srep.Passed || srep.StageReached != "T0" || !strings.Contains(srep.DiagnosticTrace, "ER-CUSTOM-BAN") {
		t.Fatalf("expected T0 rejection by evolved rule, got stage=%s passed=%v diag=%s", srep.StageReached, srep.Passed, srep.DiagnosticTrace)
	}

	// Check campaign-scoped curated playbook bullets are returned by longHorizonEngine.RecallForMode.
	_ = db.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{
		Action:  "add",
		Scope:   "camp-r4",
		Section: "lesson",
		Content: "CAMPAIGN_SCOPED_LESSON_SPLIT_KV",
	}})
	_ = db.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{
		Action:  "add",
		Scope:   "global",
		Section: "lesson",
		Content: "GLOBAL_LESSON_COALESCE",
	}})
	lh := newLongHorizonEngine(ctx, db, "camp-r4", "", 2)
	if !strings.Contains(lh.ActiveHint(), "CAMPAIGN_SCOPED_LESSON_SPLIT_KV") || !strings.Contains(lh.ActiveHint(), "GLOBAL_LESSON_COALESCE") {
		t.Fatalf("expected both campaign and global playbook bullets in ActiveHint, got:\n%s", lh.ActiveHint())
	}
	_ = datarsi.OnlineCurateConfig{}
}

func TestAutotuneAndDropoutHonorGeomeanObjective(t *testing.T) {
	// Case 1: control=100, cand=50 (2x faster, -50%)
	// Case 2: control=10, cand=30 (3x slower, +200%)
	// total_time: 110 -> 80 (+27.27% gain!)
	// geomean: sqrt(0.5 * 3.0) = sqrt(1.5) = 1.2247 -> -22.47% gain (slower!)
	sum := []funnel.T1CaseResult{
		{Case: 1, ControlUs: 100, CandidateUs: 50},
		{Case: 2, ControlUs: 10, CandidateUs: 30},
	}
	tot := funnel.WeightedT1GainPctWithMode(sum, nil, "total_time")
	geo := funnel.WeightedT1GainPctWithMode(sum, nil, "geomean")
	if tot <= 0 || geo >= 0 {
		t.Fatalf("expected total_time>0 and geomean<0, got total_time=%.2f geomean=%.2f", tot, geo)
	}
	wantGeo := 100 * (1 - math.Sqrt(1.5))
	if math.Abs(geo-wantGeo) > 0.01 {
		t.Fatalf("unexpected geomean gain: %.4f", geo)
	}

	// Verify both upper entrypoints (RunAutotune and optimizeRun.dropoutT1Gain) actually forward ObjectiveMode.
	dir := t.TempDir()
	bridge := filepath.Join(dir, "bridge.py")
	script := `#!/usr/bin/env python3
import json, sys
if sys.argv[1] == "case-info":
    print(json.dumps({"cases": [{"case": 1, "name": "c1"}, {"case": 2, "name": "c2"}]}))
    sys.exit(0)
src = ""
case_id = 1
for i, a in enumerate(sys.argv):
    if a == "--source" and i + 1 < len(sys.argv):
        src = open(sys.argv[i + 1]).read()
    if a == "--case" and i + 1 < len(sys.argv):
        case_id = int(sys.argv[i + 1])
is_cand = "CAND=1" in src
if case_id == 1:
    lat = 50.0 if is_cand else 100.0
else:
    lat = 30.0 if is_cand else 10.0
print(json.dumps({"correct": True, "samples_us": [lat, lat], "median_us": lat}))
`
	if err := os.WriteFile(bridge, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	ctrl := filepath.Join(dir, "ctrl.c")
	cand := filepath.Join(dir, "cand.c")
	tmpl := filepath.Join(dir, "tmpl.c")
	if err := os.WriteFile(ctrl, []byte("// CTRL\nint f(void) { return 0; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cand, []byte("// CAND=1\nint f(void) { return 1; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tmpl, []byte("// CAND={{VAL}}\nint f(void) { return {{VAL}}; }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	adp := &adapter.Runner{BridgeCmd: []string{"python3", bridge}}

	// 1. Autotune upper entrypoint (tuner.evalOne in T1-only screening mode).
	runTune := func(mode string) float64 {
		t.Helper()
		tr, err := RunAutotune(TuneConfig{
			TemplatePath:  tmpl,
			ControlPath:   ctrl,
			Cases:         []int{1, 2},
			ObjectiveMode: mode,
			Space: TuneSpace{
				Params:    map[string][]string{"VAL": {"1"}},
				Strategy:  "grid",
				MaxTrials: 1,
			},
			Adapter:      adp,
			Verifier:     vc,
			OutputDir:    filepath.Join(dir, "tune-"+mode),
			SkipT0:       true,
			TimingMode:   "warm",
			PairedProcs:  2,
			PairedSample: 2,
			FlushBytes:   1 << 20,
		})
		if err != nil {
			t.Fatalf("RunAutotune(%s) failed: %v", mode, err)
		}
		if len(tr.Trials) != 1 {
			t.Fatalf("RunAutotune(%s): expected 1 trial, got %+v", mode, tr.Trials)
		}
		return tr.Trials[0].SpeedupPct
	}
	tuneTot := runTune("total_time")
	tuneGeo := runTune("geomean")
	if tuneTot <= 20 || tuneGeo >= -15 {
		t.Fatalf("RunAutotune failed to honor ObjectiveMode: total_time=%.2f%% (want >20%%), geomean=%.2f%% (want <-15%%)", tuneTot, tuneGeo)
	}

	// 2. Dropout upper entrypoint (optimizeRun.dropoutT1Gain).
	runDrop := func(mode string) float64 {
		t.Helper()
		outDir := filepath.Join(dir, "drop-"+mode)
		r := &optimizeRun{
			outDir: outDir,
			cfg: OptimizeConfig{
				ControlPath:   ctrl,
				Cases:         []int{1, 2},
				ObjectiveMode: mode,
				Adapter:       adp,
				Verifier:      vc,
				OutputDir:     outDir,
				SkipT0:        true,
				TimingMode:    "warm",
				PairedProcs:   2,
				PairedSamples: 2,
				FlushBytes:    1 << 20,
			},
		}
		g, ok := r.dropoutT1Gain(context.Background(), "drop-"+mode, cand, "tiling")
		if !ok {
			t.Fatalf("dropoutT1Gain(%s) returned ok=false", mode)
		}
		return g
	}
	dropTot := runDrop("total_time")
	dropGeo := runDrop("geomean")
	if dropTot <= 20 || dropGeo >= -15 {
		t.Fatalf("dropoutT1Gain failed to honor ObjectiveMode: total_time=%.2f%% (want >20%%), geomean=%.2f%% (want <-15%%)", dropTot, dropGeo)
	}
}

func TestEagleAutotuneEnsembleBanditAndBottleneckAlignment(t *testing.T) {
	// 1. Eagle autotune strategy executes evo.NewEagleOptimizer end-to-end.
	cli := buildCLIForSearch(t)
	dir := t.TempDir()
	tmpl := filepath.Join(dir, "tmpl.json")
	ctrl := filepath.Join(dir, "ctrl.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 100.0, "jitter_pct": 0.2, "correct": true}`), 0o644)
	_ = os.WriteFile(tmpl, []byte(`{"latency_us": {{LAT}}, "jitter_pct": 0.2, "correct": true}`), 0o644)
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	tr, err := RunAutotune(TuneConfig{
		TemplatePath: tmpl,
		ControlPath:  ctrl,
		Cases:        []int{1},
		Space: TuneSpace{
			Params:    map[string][]string{"LAT": {"100.0", "60.0", "45.0"}},
			Strategy:  "eagle",
			MaxTrials: 3,
			Seed:      42,
		},
		Adapter:      &adapter.Runner{BridgeCmd: []string{cli, "adapter-synthetic"}},
		Verifier:     v,
		OutputDir:    filepath.Join(dir, "eagle"),
		SkipT0:       true,
		PairedProcs:  2,
		PairedSample: 2,
		FlushBytes:   1 << 20,
	})
	if err != nil {
		t.Fatalf("RunAutotune eagle failed: %v", err)
	}
	if tr.Strategy != "eagle" || tr.TrialsRun == 0 {
		t.Fatalf("expected eagle strategy with TrialsRun>0, got %+v", tr)
	}

	// 2. CheckBottleneckAlignment flags zero-resource-delta edit on LDS/register bottleneck.
	deltaZero := int64(0)
	r := &optimizeRun{
		cfg:    OptimizeConfig{Cases: []int{1}, ProfileSummary: "shared/lds occupancy limited"},
		arch:   NewArchive(StrategyHillClimb, 2, 1, 4),
		bandit: NewBandit(),
	}
	c := &candidateEval{
		snap: loopSnapshot{parentID: "root", parentSource: "def f():\n    x = 1\n    return x\n"},
		fam:  "lds",
		id:   "it00-r0",
		src:  "def f():\n    y = 1\n    return y\n",
		rep: funnel.ScreenReport{
			ResourceDiff: &verify.ResourceDiffReport{
				DeltaRegs:       &deltaZero,
				DeltaSmemBytes:  0,
				DeltaSpillBytes: 0,
				Summary:         "no change",
			},
		},
	}
	r.publishEvidence(context.Background(), c)
	if r.sum.Telemetry.TrivialNoopRejects == 0 || !strings.Contains(r.lastGuardrailLine, "BOTTLENECK_MISALIGNED_NOOP") {
		t.Fatalf("expected CheckBottleneckAlignment to flag misaligned noop, rejects=%d guardrail=%q",
			r.sum.Telemetry.TrivialNoopRejects, r.lastGuardrailLine)
	}

	// 3. EnsembleBandit wired in longHorizonEngine.
	lh := newLongHorizonEngine(context.Background(), nil, "c", "", 2)
	if lh.ensemble == nil {
		t.Fatalf("expected EnsembleBandit initialized on longHorizonEngine")
	}
}
