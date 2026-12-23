package search

import (
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/orchestrate"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestParentRelativeRewardAndValidity(t *testing.T) {
	// Reproduce r4 moe: parent sped up 53.7%, children 47.2%, 51.3%, 52.7% (all slower than parent).
	for _, childGain := range []float64{47.2, 51.3, 52.7} {
		delta := computeParentDeltaPct("it00-r0", 53.7, childGain)
		if delta >= 0 {
			t.Fatalf("expected negative parent delta for parent=53.7%% child=%.1f%%, got %.2f%%", childGain, delta)
		}
	}
	if d := computeParentDeltaPct("it00-r0", 53.7, 60.0); d <= 0 {
		t.Fatalf("expected positive parent delta for faster child, got %.2f%%", d)
	}

	r := &optimizeRun{
		cfg:        OptimizeConfig{Cases: []int{1}, ObjectiveMode: "total_time"},
		arch:       NewArchive(StrategyMCTS, 3, 1, 4),
		bandit:     NewBandit(),
		baselineUs: make(map[int]float64),
		outDir:     t.TempDir(),
		ctrlRaw:    []byte("root"),
	}
	r.arch.Record(Candidate{ID: "root", Family: "baseline", Valid: true, SpeedupPct: 0}, "root")
	r.arch.Record(Candidate{ID: "parent-1", ParentID: "root", Family: "fusion", Valid: true, SpeedupPct: 53.7}, "parent")

	parentBefore := r.arch.byID["parent-1"].TotalValue
	ctrlUs, candUs := 100.0, 52.8 // 47.2% speedup vs root, slower than parent 53.7%
	c := &candidateEval{
		snap:    loopSnapshot{iter: 1, parentID: "parent-1", parentSource: "parent"},
		fam:     "tiling",
		id:      "it01-r0",
		path:    filepath.Join(r.outDir, "it01-r0.py"),
		src:     "child-47.2",
		outcome: &evalOutcome{},
		rep: funnel.ScreenReport{
			Passed:       true,
			StageReached: "T2",
			Verdicts: []verify.VerdictResult{{
				Case:        1,
				Verdict:     "GAIN",
				ControlUs:   &ctrlUs,
				CandidateUs: &candUs,
			}},
		},
	}
	r.scoreCandidate(context.Background(), c)
	r.recordCandidate(context.Background(), c)

	if c.improvedParent {
		t.Fatalf("slower child (47.2%% vs parent 53.7%%) must NOT be marked improvedParent")
	}
	if c.verdict != "REGRESSION_VS_PARENT" {
		t.Fatalf("expected REGRESSION_VS_PARENT, got %q", c.verdict)
	}
	if r.arch.byID["it01-r0"].Valid {
		t.Fatalf("slower child must NOT be recorded Valid=true")
	}
	if r.arch.byID["it01-r0"].ParentDeltaPct >= 0 {
		t.Fatalf("expected negative ParentDeltaPct, got %.2f", r.arch.byID["it01-r0"].ParentDeltaPct)
	}
	if r.arch.byID["parent-1"].TotalValue > parentBefore {
		t.Fatalf("MCTS parent TotalValue inflated by slower child: before=%.2f after=%.2f", parentBefore, r.arch.byID["parent-1"].TotalValue)
	}
	st := r.bandit.Stats["tiling"]
	if st == nil || st.TotalReward >= 0 || st.ConsecutiveFails != 1 || st.Gains != 0 {
		t.Fatalf("expected bandit penalized with negative reward and fail count, got %+v", st)
	}
	ev := r.feedback.snapshot()
	if len(ev) == 0 || !strings.Contains(ev[len(ev)-1].text, "NOT ACCEPTED — slower than parent parent-1") {
		t.Fatalf("expected explicit NOT ACCEPTED slower-than-parent feedback, got %+v", ev)
	}
}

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

func TestToolLoopDeliversBrokenSourceRejectionAndPlanStep(t *testing.T) {
	var mu sync.Mutex
	var bodies []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(raw))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "stop",
				"message": map[string]any{
					"role":    "assistant",
					"content": `{"hypothesis":"fix","family":"tiling","edits":[{"search":"x = 1","replace":"x = 2"}]}`,
				},
			}},
			"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
		})
	}))
	defer srv.Close()

	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
		"fast_worker":     {Name: "fast_worker", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
		"repairer":        {Name: "repairer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true},
	})
	p := &orchestrateProposer{
		orch: orchestrate.Orchestrator{Loop: orchestrate.LoopConfig{Client: cl, MaxToolTurns: 1, PreferTools: true}},
		ext:  ".py",
	}
	_, err := p.Propose(context.Background(), ProposalRequest{
		ParentID:            "root",
		ParentSource:        "def f():\n    x = 1\n    return x\n",
		BrokenSource:        "def f():\n    x = 1 +\n    return x\n",
		RepairAttempt:       1,
		DiagnosticTrace:     "SyntaxError",
		PlanStepInstruction: "STEP_PLAN_VECTORIZE_ROW",
		LastOutcome:         "[NOT ACCEPTED — parent remains root] it00-r0 REGRESSION",
		GuardrailLine:       "avoid fusion (REGRESSION)",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(bodies) != 1 {
		t.Fatalf("expected 1 HTTP call, got %d", len(bodies))
	}
	body := bodies[0]
	for _, want := range []string{"STEP_PLAN_VECTORIZE_ROW", "NOT ACCEPTED", "x = 1 +", "SyntaxError"} {
		if !strings.Contains(body, want) {
			t.Errorf("tool-loop HTTP payload missing %q", want)
		}
	}
}

func TestToolLoopStopsAfterFiveConsecutiveEndpointFailures(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		http.Error(w, `{"error":"boom"}`, http.StatusInternalServerError)
	}))
	defer srv.Close()

	cli := buildCLIForSearch(t)
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "kernel.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 100.0, "jitter_pct": 0.2, "correct": true}`), 0o644)
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true, MaxRetries: 0},
		"fast_worker":     {Name: "fast_worker", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true, MaxRetries: 0},
		"repairer":        {Name: "repairer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true, MaxRetries: 0},
	})
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:       ctrl,
		Cases:             []int{1},
		Budget:            12,
		OutputDir:         dir,
		Adapter:           &adapter.Runner{BridgeCmd: []string{cli, "adapter-synthetic"}},
		Verifier:          v,
		UseToolMicroLoop:  true,
		OrchestrateClient: cl,
		MaxToolTurns:      2,
		SkipT0:            true,
	})
	if err == nil {
		t.Fatalf("expected non-nil error after 5 consecutive endpoint failures")
	}
	if !strings.Contains(err.Error(), "stopped after 5 consecutive LLM failures") {
		t.Fatalf("unexpected error: %v", err)
	}
	if sum.Telemetry.LLMCalls > 5 || sum.Telemetry.FailedLLMCalls < 5 {
		t.Fatalf("expected stop at 5 failed calls, got calls=%d failed=%d http=%d", sum.Telemetry.LLMCalls, sum.Telemetry.FailedLLMCalls, calls.Load())
	}
}

func TestToolLoopCountsActualInnerLLMCallsAndRepairBudget(t *testing.T) {
	var seq atomic.Int32
	var repairMaxTok atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		n := seq.Add(1)
		if n == 3 {
			if mt, ok := body["max_tokens"].(float64); ok {
				repairMaxTok.Store(int32(mt))
			}
		}
		w.Header().Set("Content-Type", "application/json")
		if n == 1 {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []any{map[string]any{
					"finish_reason": "tool_calls",
					"message": map[string]any{
						"role": "assistant",
						"tool_calls": []any{map[string]any{
							"id":   "c1",
							"type": "function",
							"function": map[string]any{
								"name":      "read_hashlines",
								"arguments": `{}`,
							},
						}},
					},
				}},
				"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 5},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []any{map[string]any{
				"finish_reason": "stop",
				"message": map[string]any{
					"role":    "assistant",
					"content": `{"hypothesis":"h","family":"tiling","edits":[{"search":"100.0","replace":"50.0"}]}`,
				},
			}},
			"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 5},
		})
	}))
	defer srv.Close()

	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {Name: "strong_proposer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true, MaxTokens: 4096},
		"fast_worker":     {Name: "fast_worker", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true, MaxTokens: 777},
		"repairer":        {Name: "repairer", BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true, MaxTokens: 777},
	})
	p := &orchestrateProposer{
		orch: orchestrate.Orchestrator{Loop: orchestrate.LoopConfig{Client: cl, MaxToolTurns: 3, PreferTools: true}},
		ext:  ".json",
	}
	r := &optimizeRun{sum: OptimizeSummary{}}
	prop, err := p.Propose(context.Background(), ProposalRequest{ParentSource: `{"latency_us": 100.0}`})
	if err != nil {
		t.Fatal(err)
	}
	r.recordLLMCallCounts(prop, err, true)
	if r.sum.Telemetry.LLMCalls != 2 || prop.LLMCallCount != 2 {
		t.Fatalf("expected 2 inner LLM calls counted, got telemetry=%d prop=%d", r.sum.Telemetry.LLMCalls, prop.LLMCallCount)
	}
	_, err = p.Propose(context.Background(), ProposalRequest{ParentSource: `{"latency_us": 100.0}`, RepairAttempt: 1, BrokenSource: `{"latency_us": 99.0}`, DiagnosticTrace: "err"})
	if err != nil {
		t.Fatal(err)
	}
	if repairMaxTok.Load() != 777 {
		t.Fatalf("expected repairer max_tokens=777, got %d", repairMaxTok.Load())
	}
}

func TestQuickEvalAndResidentWorkerHonorGPULock(t *testing.T) {
	ctx := context.Background()
	_, unlock, err := adapter.LockDevice(ctx, 9)
	if err != nil {
		t.Fatal(err)
	}
	rw := &adapter.ResidentWorker{DeviceIndex: 9, Cmd: []string{"/bin/true"}}
	short, cancel := context.WithTimeout(ctx, 120*time.Millisecond)
	defer cancel()
	if _, err := rw.MeasureMulti(adapter.MultiMeasureRequest{Ctx: short, DeviceIndex: 9, Cases: []int{1}}); err == nil {
		unlock()
		t.Fatalf("expected ResidentWorker.MeasureMulti to block on held GPU lock")
	}
	r := &optimizeRun{
		defaultDev: 9,
		cfg:        OptimizeConfig{T1Resident: rw, Cases: []int{1}},
	}
	short2, cancel2 := context.WithTimeout(ctx, 120*time.Millisecond)
	defer cancel2()
	if _, err := r.toolQuickEval(short2, "x", []int{1}); err == nil {
		unlock()
		t.Fatalf("expected toolQuickEval to block on held GPU lock")
	}
	unlock()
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
		Section: "win",
		Content: "CAMPAIGN_SCOPED_LESSON_SPLIT_KV",
	}})
	_ = db.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{{
		Action:  "add",
		Scope:   "global",
		Section: "win",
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
	if math.Abs(geo-100*(1-math.Sqrt(1.5))) > 0.01 {
		t.Fatalf("unexpected geomean gain: %.4f", geo)
	}
}

func TestProfilerBackendControlsToolProfileKernel(t *testing.T) {
	dir := t.TempDir()
	ctrl := filepath.Join(dir, "ctrl.py")
	_ = os.WriteFile(ctrl, []byte("x = 1\n"), 0o644)
	r := &optimizeRun{
		outDir: dir,
		ext:    ".py",
		cfg: OptimizeConfig{
			ControlPath:     ctrl,
			Cases:           []int{1},
			ProfilerBackend: "rocprofv3",
			ProfileCmd:      []string{"/bin/sh", "-c", "echo BACKEND={backend}", "sh"},
		},
	}
	resAny, err := r.toolProfileKernel(context.Background(), "x = 2\n", []int{1}, "")
	if err != nil {
		t.Fatal(err)
	}
	res := resAny.(map[string]any)
	if res["backend"] != "rocprofv3" || !strings.Contains(res["profile"].(string), "BACKEND=rocprofv3") {
		t.Fatalf("expected ProfilerBackend=rocprofv3 used, got %+v", res)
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
