package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// searchTestDir holds files shared by the tests of this package.
var searchTestDir string

func TestMain(m *testing.M) {
	infraRetryDelays = []time.Duration{10 * time.Millisecond, 50 * time.Millisecond}
	// Private GPU locks: other test packages and real runs on this machine must not delay these tests.
	dir, err := os.MkdirTemp("", "karsi-search-test-*")
	if err != nil {
		panic(err)
	}
	searchTestDir = dir
	os.Setenv("KARSI_GPU_LOCK_DIR", filepath.Join(dir, "locks"))
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

// lifecycleDevice gives every test its own fake GPU, so parallel tests do not queue for one device lock.
var lifecycleDevice atomic.Int32

// The synthetic kernel's latency is A+B+C microseconds, so every edit has a known effect.
const lifecycleCtrl = "#define A 40\n#define B 40\n#define C 20\nint k(){return A+B+C;}\n"

// lifecycleConfig returns a run on that kernel. A source that contains "lucky" loses its gain on the
// fresh inputs of the champion re-test.
func lifecycleConfig(t *testing.T) (OptimizeConfig, string) {
	t.Helper()
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.c")
	mustWrite(t, ctrl, lifecycleCtrl)
	bench := `v=$(awk '/#define (A|B|C) /{s+=$3} END{print s}' "$1"); if grep -q lucky "$1" && [ "$2" -gt 20268000 ]; then v=100; fi; printf '{"samples_us":[%s.0,%s.1,%s.2,%s.0],"pre_call_flushes":4}\n' $v $v $v $v`
	sb, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", bench, "sh", "{source}", "{seed}"},
	})
	sp := filepath.Join(tmp, "spec.json")
	mustWrite(t, sp, string(sb))
	return OptimizeConfig{
		ControlPath: ctrl, Cases: []int{1}, Strategy: StrategyHillClimb, Budget: 1,
		Adapter: &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", sp}}, Verifier: c,
		OutputDir: filepath.Join(tmp, "opt"), SkipT0: true, PairedProcs: 4, PairedSamples: 4,
		TimingMode: "warm", DisableEarlyStop: true, SkipChampionConfirm: true,
		DeviceIndices: []int{1000 + int(lifecycleDevice.Add(1))},
	}, tmp
}

func mustWrite(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

// runLimited fails the test instead of hanging when RunOptimize never returns.
func runLimited(t *testing.T, cfg OptimizeConfig) OptimizeSummary {
	t.Helper()
	type result struct {
		sum OptimizeSummary
		err error
	}
	ch := make(chan result, 1)
	go func() {
		s, err := RunOptimize(context.Background(), cfg)
		ch <- result{s, err}
	}()
	select {
	case res := <-ch:
		if res.err != nil {
			t.Fatalf("RunOptimize: %v", res.err)
		}
		return res.sum
	case <-time.After(60 * time.Second):
		t.Fatal("RunOptimize did not return within 60s")
		return OptimizeSummary{}
	}
}

// replaceProposer edits the parent it is shown.
func replaceProposer(family, old, new string) *MockProposer {
	return &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		return ProposalResponse{Family: family, CandidateSource: strings.Replace(req.ParentSource, old, new, 1)}
	}}
}

type scriptedPlanner struct {
	plans []ExecutionPlan
	n     int
}

func (p *scriptedPlanner) Plan(context.Context, ProposalRequest, int, string, []string) (ExecutionPlan, error) {
	plan := p.plans[min(p.n, len(p.plans)-1)]
	p.n++
	return plan, nil
}

func planned(cfg *OptimizeConfig, plans ...[]PlanStep) {
	pl := &scriptedPlanner{}
	for _, steps := range plans {
		pl.plans = append(pl.plans, ExecutionPlan{Steps: steps})
	}
	cfg.OrchestratorMode = "plan-execute"
	cfg.Planner = pl
}

func candidateByFamily(t *testing.T, s OptimizeSummary, family string) *Candidate {
	t.Helper()
	for _, c := range s.Candidates {
		if c.Family == family {
			return c
		}
	}
	t.Fatalf("no candidate of family %s in %+v", family, s.Candidates)
	return nil
}

func TestResumeKeepsLineageAndSources(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	cfg.StateFile = filepath.Join(tmp, "state.json")
	ids := map[string]bool{}
	var last OptimizeSummary
	for i, edit := range []string{"A 30", "A 20", "A 10"} {
		old := []string{"A 40", "A 30", "A 20"}[i]
		cfg.Proposer = replaceProposer(fmt.Sprintf("f%d", i), old, edit)
		last = runLimited(t, cfg)
	}
	if len(last.Candidates) != 4 {
		t.Fatalf("want root and one candidate per run, got %d", len(last.Candidates))
	}
	for _, c := range last.Candidates {
		if ids[c.ID] {
			t.Fatalf("candidate ID %s was used twice", c.ID)
		}
		ids[c.ID] = true
		raw, err := os.ReadFile(c.SourcePath)
		if err != nil || hashContent(string(raw)) != c.SourceHash {
			t.Fatalf("%s no longer holds the measured source of %s (err=%v)", c.SourcePath, c.ID, err)
		}
	}
	for i := 1; i < len(last.Candidates); i++ {
		if last.Candidates[i].ParentID != last.Candidates[i-1].ID {
			t.Fatalf("run %d must build on the best of the run before: %+v", i, last.Candidates[i])
		}
	}
}

// State files written before IDs were unique can hold a candidate that is its own parent.
func TestRecordSurvivesLegacyCycleAndRejectsDuplicateID(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "state.json")
	mustWrite(t, path, `{"strategy":"hillclimb","all":[
		{"id":"root","source_path":"x","valid":true},
		{"id":"a","parent_id":"b","source_path":"x","valid":true,"speedup_pct":1},
		{"id":"b","parent_id":"a","source_path":"x","valid":true,"speedup_pct":2},
		{"id":"self","parent_id":"self","source_path":"x","valid":true}]}`)
	arch, err := LoadArchive(path)
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i, parent := range []string{"a", "self"} {
			arch.Record(Candidate{ID: fmt.Sprintf("n%d", i), ParentID: parent, Valid: true}, parent)
		}
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Record does not terminate on a lineage cycle")
	}
	before := len(arch.All)
	if arch.Record(Candidate{ID: "a", ParentID: "b"}, "other") || len(arch.All) != before || arch.Seen("other") {
		t.Fatal("a duplicate ID must be rejected without side effects")
	}
}

func TestResumeRejectsUnusableState(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	cfg.StateFile = filepath.Join(tmp, "state.json")
	cfg.Proposer = replaceProposer("f", "A 40", "A 30")
	runLimited(t, cfg)
	state, _ := os.ReadFile(cfg.StateFile)

	mustWrite(t, cfg.ControlPath, strings.Replace(lifecycleCtrl, "C 20", "C 21", 1))
	if _, err := RunOptimize(context.Background(), cfg); err == nil || !strings.Contains(err.Error(), "another control source") {
		t.Fatalf("a changed control must be reported, got %v", err)
	}
	// Files without control_hash fall back to the hash of the root candidate.
	var doc map[string]any
	_ = json.Unmarshal(state, &doc)
	delete(doc, "control_hash")
	delete(doc, "run_seq")
	legacy, _ := json.Marshal(doc)
	mustWrite(t, cfg.StateFile, string(legacy))
	if _, err := RunOptimize(context.Background(), cfg); err == nil || !strings.Contains(err.Error(), "another control source") {
		t.Fatalf("a legacy state file must be checked too, got %v", err)
	}
	mustWrite(t, cfg.ControlPath, lifecycleCtrl)
	cfg.Proposer = replaceProposer("g", "A 30", "A 25")
	if s := runLimited(t, cfg); candidateByFamily(t, s, "g").ParentID != "it00-r0" {
		t.Fatalf("a legacy state file with the same control must resume: %+v", s.Candidates)
	}

	mustWrite(t, cfg.StateFile, "{broken")
	if _, err := RunOptimize(context.Background(), cfg); err == nil {
		t.Fatal("a corrupt state file must not start a new search")
	}
	if b, _ := os.ReadFile(cfg.StateFile); string(b) != "{broken" {
		t.Fatal("a corrupt state file must stay untouched")
	}
}

func TestResumeDropsCandidateWithChangedSource(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	cfg.StateFile = filepath.Join(tmp, "state.json")
	cfg.Proposer = replaceProposer("f", "A 40", "A 20")
	first := candidateByFamily(t, runLimited(t, cfg), "f")
	mustWrite(t, first.SourcePath, "#define A 1\n#define B 1\n#define C 1\n")

	cfg.Proposer = replaceProposer("g", "B 40", "B 35")
	s := runLimited(t, cfg)
	if g := candidateByFamily(t, s, "g"); g.ParentID != "root" || s.Best.ID != g.ID {
		t.Fatalf("a changed source file must not be a parent or the best: g=%+v best=%+v", g, s.Best)
	}
}

func TestStaleSessionIsNotReusedForAnotherControl(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	cfg.StateFile = filepath.Join(tmp, "state.json")
	on := true
	cfg.EnablePrefixSession = &on
	cfg.Proposer = replaceProposer("f", "A 40", "A 60")
	runLimited(t, cfg)
	// The user starts over with a new control but leaves the session file behind.
	_ = os.Remove(cfg.StateFile)
	_ = os.Remove(cfg.StateFile + ".bandit.json")
	mustWrite(t, cfg.ControlPath, "#define A 11\n#define B 12\n#define C 13\nint newKernel(){return 0;}\n")
	prompt := ""
	cfg.Proposer = &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		for _, m := range req.Messages {
			prompt += m.Content + "\n"
		}
		return ProposalResponse{Family: "f", CandidateSource: strings.Replace(req.ParentSource, "A 11", "A 10", 1)}
	}}
	runLimited(t, cfg)
	if strings.Contains(prompt, "return A+B+C") || !strings.Contains(prompt, "newKernel") {
		t.Fatalf("the prompt must show only the new control:\n%s", prompt)
	}
}

func TestPrefetchedProposalKeepsItsParent(t *testing.T) {
	t.Parallel()
	cfg, _ := lifecycleConfig(t)
	cfg.PrefetchDepth, cfg.Budget = 1, 2
	planned(&cfg, []PlanStep{{StepID: "s1", Family: "f1", Instruction: "one"}, {StepID: "s2", Family: "f2", Instruction: "two"}})
	seen := make(chan string, 1)
	cfg.Proposer = &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		if strings.Contains(req.PlanStepInstruction, "one") {
			return ProposalResponse{Family: "f1", CandidateSource: strings.Replace(req.ParentSource, "A 40", "A 35", 1)}
		}
		seen <- req.ParentID
		return ProposalResponse{Family: "f2", Edits: nil, ParamOverrides: map[string]string{"B": "37"}}
	}}
	s := runLimited(t, cfg)
	f2 := candidateByFamily(t, s, "f2")
	if want := <-seen; f2.ParentID != want {
		t.Fatalf("the LLM edited %s but the edit was applied to %s", want, f2.ParentID)
	}
	raw, _ := os.ReadFile(f2.SourcePath)
	if f2.ParentID == "root" && !strings.Contains(string(raw), "A 40") {
		t.Fatalf("the source must be root plus the edit:\n%s", raw)
	}
}

func TestPlanningDoesNotUseUpStaging(t *testing.T) {
	t.Parallel()
	for _, prefetch := range []int{0, 1} {
		cfg, _ := lifecycleConfig(t)
		cfg.Budget, cfg.PrefetchDepth = 2, prefetch
		first := []PlanStep{{StepID: "s1", Family: "f1", Instruction: "one", StagingTTL: 1}}
		second := PlanStep{StepID: "s2", Family: "f2", Instruction: "two"}
		if prefetch == 0 {
			planned(&cfg, first, []PlanStep{second}) // a planner call lies between the two steps
		} else {
			planned(&cfg, append(first, second))
		}
		cfg.Proposer = &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
			if strings.Contains(req.PlanStepInstruction, "one") {
				return ProposalResponse{Family: "f1", CandidateSource: strings.Replace(req.ParentSource, "A 40", "A 45", 1)}
			}
			return ProposalResponse{Family: "f2", CandidateSource: strings.Replace(req.ParentSource, "B 40", "B 10", 1)}
		}}
		s := runLimited(t, cfg)
		staged := candidateByFamily(t, s, "f1")
		if f2 := candidateByFamily(t, s, "f2"); f2.ParentID != staged.ID {
			t.Fatalf("prefetch=%d: the next step must build on the staged candidate, got parent %s", prefetch, f2.ParentID)
		}
	}
}

func TestPureSweepRunsWithoutLLM(t *testing.T) {
	t.Parallel()
	for _, skipT0 := range []bool{false, true} {
		for _, tc := range []struct {
			name   string
			values []string
			gain   bool
		}{{"winner", []string{"20", "30"}, true}, {"no winner", []string{"50", "60"}, false}} {
			cfg, _ := lifecycleConfig(t)
			cfg.SkipT0 = skipT0
			space := &TuneSpace{Params: map[string][]string{"A": tc.values}, Strategy: "grid"}
			planned(&cfg, []PlanStep{{StepID: "s1", Family: "sweep", ZeroLLM: true, Instruction: "sweep A", ParamSpace: space}})
			var calls atomic.Int32
			cfg.Proposer = &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
				calls.Add(1)
				return ProposalResponse{Family: "sweep", TuneSpace: space}
			}}
			s := runLimited(t, cfg)
			if calls.Load() != 0 || s.Telemetry.AutotuneTrials != 2 {
				t.Fatalf("%s skipT0=%v: want 2 trials and no LLM call, got %d trials and %d calls", tc.name, skipT0, s.Telemetry.AutotuneTrials, calls.Load())
			}
			if tc.gain {
				if best := candidateByFamily(t, s, "sweep"); s.Best.ID != best.ID || best.SpeedupPct < 15 {
					t.Fatalf("%s skipT0=%v: the sweep winner must be recorded, got %+v", tc.name, skipT0, best)
				}
			} else if len(s.Candidates) != 1 {
				t.Fatalf("%s skipT0=%v: an unchanged parent is not a candidate: %+v", tc.name, skipT0, s.Candidates)
			}
		}
	}
}

func TestSweepCannotTouchProtectedSetting(t *testing.T) {
	t.Parallel()
	cfg, _ := lifecycleConfig(t)
	cfg.SkipT0 = false
	cfg.ProtectedPatterns = []string{`\bA\b`}
	cfg.MaxRepairAttempts = 1
	cfg.Proposer = &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
		return ProposalResponse{Family: "sweep", TuneSpace: &TuneSpace{Params: map[string][]string{"A": {"20"}}, Strategy: "grid"}}
	}}
	if s := runLimited(t, cfg); s.Telemetry.AutotuneTrials != 0 || len(s.Candidates) != 1 {
		t.Fatalf("a sweep over a protected setting must not run: %+v", s.Telemetry)
	}
}

// luckyProposer returns ever slower kernels whose gain exists only on the loop's inputs.
func luckyProposer() *MockProposer {
	n := 0
	return &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
		n++
		return ProposalResponse{Family: fmt.Sprintf("f%d", n), CandidateSource: fmt.Sprintf("// lucky\n#define A %d\n#define B 40\n#define C 20\n", 20+n)}
	}}
}

func TestBestIsConfirmedOrRoot(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	cfg.Budget = 5 // more candidates than re-tests
	cfg.SkipChampionConfirm = false
	cfg.StateFile = filepath.Join(tmp, "state.json")
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	cfg.Store, cfg.CampaignID = db, "camp"
	cfg.Proposer = luckyProposer()
	s := runLimited(t, cfg)
	if s.Best.ID != "root" || s.Telemetry.ChampionConfirmRuns != maxConfirmAttempts {
		t.Fatalf("no candidate passed the re-test, so the best must be root: %+v runs=%d", s.Best, s.Telemetry.ChampionConfirmRuns)
	}
	arch, err := LoadArchive(cfg.StateFile)
	if err != nil {
		t.Fatal(err)
	}
	demoted := 0
	for _, c := range arch.All {
		if c.Confirmed != nil && !*c.Confirmed {
			demoted++
			if c.Valid || arch.PerCaseBest[1] == c {
				t.Fatalf("the state file must keep the demotion of %s", c.ID)
			}
		}
	}
	if demoted != maxConfirmAttempts {
		t.Fatalf("want %d demoted candidates in the state file, got %d", maxConfirmAttempts, demoted)
	}
	edges, err := db.QueryExperienceEdges(context.Background(), "", "", "gain", 64)
	if err != nil {
		t.Fatal(err)
	}
	if len(edges) != 0 || s.Telemetry.SlowFastPairsSaved != 0 || s.Telemetry.PlaybookBulletsApplied != 0 {
		t.Fatalf("an unconfirmed gain must not become experience: edges=%+v telemetry=%+v", edges, s.Telemetry)
	}
}

func TestConfirmedGainBecomesExperience(t *testing.T) {
	t.Parallel()
	cfg, _ := lifecycleConfig(t)
	cfg.SkipChampionConfirm = false
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	cfg.Store, cfg.CampaignID = db, "camp"
	cfg.Proposer = replaceProposer("f", "A 40", "A 20")
	s := runLimited(t, cfg)
	if s.Best.ID != "it00-r0" || s.Best.Confirmed == nil || !*s.Best.Confirmed {
		t.Fatalf("want a confirmed best, got %+v", s.Best)
	}
	edges, err := db.QueryExperienceEdges(context.Background(), "", "", "gain", 64)
	if err != nil || len(edges) != 1 || edges[0].EvidenceNodeID != "it00-r0" {
		t.Fatalf("want one gain edge, got %+v err=%v", edges, err)
	}
}

type failingProposer struct{ calls atomic.Int32 }

func (p *failingProposer) Propose(context.Context, ProposalRequest) (ProposalResponse, error) {
	p.calls.Add(1)
	return ProposalResponse{}, errors.New("401 unauthorized")
}

func TestDeadLLMStopsTheRun(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"sequential", "pipelined", "plan-execute"} {
		cfg, _ := lifecycleConfig(t)
		cfg.Budget, cfg.PrefetchDepth = 50, 1
		if mode == "plan-execute" {
			planned(&cfg, []PlanStep{{StepID: "s1", Instruction: "one"}})
		}
		cfg.OrchestratorMode = mode
		p := &failingProposer{}
		cfg.Proposer = p
		s, err := RunOptimize(context.Background(), cfg)
		if err == nil || !strings.Contains(err.Error(), "401 unauthorized") || p.calls.Load() > maxConsecutiveLLMFailures+2 {
			t.Fatalf("%s: want an early stop, got err=%v after %d calls", mode, err, p.calls.Load())
		}
		raw, rerr := os.ReadFile(filepath.Join(cfg.OutputDir, "optimize-summary.json"))
		if rerr != nil || !strings.Contains(string(raw), "stop_reason") || s.StopReason == "" {
			t.Fatalf("%s: a stopped run must still write its summary (err=%v)", mode, rerr)
		}
	}
}

// Weak models often send text that is not a proposal; that is not an outage.
func TestUnusableRepliesDoNotStopTheRun(t *testing.T) {
	t.Parallel()
	r := &optimizeRun{}
	for i := 0; i < 3*maxConsecutiveLLMFailures; i++ {
		if err := r.noteLLMResult(context.Background(), fmt.Errorf("%w: no JSON", ErrUnusableReply)); err != nil {
			t.Fatal(err)
		}
	}
	for script, want := range map[string]bool{"exit 65": true, "echo hello": true, "exit 1": false} {
		_, err := (&CmdProposer{Cmd: []string{"/bin/sh", "-c", script}}).Propose(context.Background(), ProposalRequest{})
		if err == nil || errors.Is(err, ErrUnusableReply) != want {
			t.Errorf("%s: want unusable=%v, got %v", script, want, err)
		}
	}
}

func TestCanceledRunStopsAndStaysResumable(t *testing.T) {
	t.Parallel()
	for _, mode := range []string{"sequential", "pipelined", "plan-execute"} {
		cfg, tmp := lifecycleConfig(t)
		cfg.Budget, cfg.PrefetchDepth = 50, 1
		cfg.StateFile = filepath.Join(tmp, "state.json")
		cfg.SkipChampionConfirm = false
		if mode == "plan-execute" {
			planned(&cfg, []PlanStep{{StepID: "s1", Instruction: "one"}})
		}
		cfg.OrchestratorMode = mode
		ctx, cancel := context.WithCancel(context.Background())
		var n atomic.Int32
		cfg.Proposer = &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
			i := n.Add(1)
			if i == 2 {
				cancel()
			}
			return ProposalResponse{Family: "x", CandidateSource: strings.Replace(lifecycleCtrl, "A 40", fmt.Sprintf("A %d", 40-i), 1)}
		}}
		s, err := RunOptimize(ctx, cfg)
		cancel()
		if !errors.Is(err, context.Canceled) || s.Telemetry.CandidatesEvaluated > 2 {
			t.Fatalf("%s: want an immediate stop, got err=%v after %d evaluations", mode, err, s.Telemetry.CandidatesEvaluated)
		}
		if s.Telemetry.ChampionConfirmRuns != 0 || s.Best == nil || s.Best.ID != "root" {
			t.Fatalf("%s: a canceled run must not claim a best candidate: %+v", mode, s.Best)
		}
		if _, err := LoadArchive(cfg.StateFile); err != nil {
			t.Fatalf("%s: %v", mode, err)
		}
	}
}

func TestEscapeParentPrefersFasterCandidate(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	lh := newLongHorizonEngine(ctx, nil, "c", "", 2)
	lh.baselineUs = map[int]float64{1: 100}
	arch := NewArchive(StrategyHillClimb, 3, 2, 4)
	var sum OptimizeSummary
	observe := func(c Candidate) {
		arch.Record(c, c.ID)
		lh.Observe(ctx, c, "a", c.ID, "", nil, &sum)
	}
	for i, lat := range []float64{40, 60, 95} {
		observe(Candidate{ID: fmt.Sprintf("lat%.0f", lat), ParentID: "root", Family: fmt.Sprintf("fam%d", i), SpeedupPct: 100 - lat, Valid: true, CaseLatenciesUs: map[int]float64{1: lat}})
	}
	for i := 0; i < 4; i++ {
		observe(Candidate{ID: fmt.Sprintf("bad%d", i), ParentID: "root", Family: "bad"})
	}
	if got := lh.SelectEscapeParent(arch); got == nil || got.ID != "lat40" {
		t.Fatalf("want the fastest candidate as the escape parent, got %+v", got)
	}
}

// A missing checker is not the candidate's fault: no repair, no recorded candidate, no bandit penalty.
func TestBrokenInfrastructureStopsTheRun(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	specPath := filepath.Join(tmp, "spec.json")
	var spec map[string]any
	raw, _ := os.ReadFile(specPath)
	_ = json.Unmarshal(raw, &spec)
	spec["check_cmd"] = []string{filepath.Join(tmp, "missing-checker"), "{source}"}
	raw, _ = json.Marshal(spec)
	mustWrite(t, specPath, string(raw))
	cfg.Budget = 5
	var calls atomic.Int32
	cfg.Proposer = &MockProposer{Fn: func(ProposalRequest) ProposalResponse {
		n := calls.Add(1)
		return ProposalResponse{Family: "f", CandidateSource: strings.Replace(lifecycleCtrl, "A 40", fmt.Sprintf("A %d", 40-n), 1)}
	}}
	s, err := RunOptimize(context.Background(), cfg)
	if !errors.Is(err, adapter.ErrInfra) || calls.Load() != 1 || len(s.Candidates) != 1 {
		t.Fatalf("want one LLM call and an infrastructure error, got err=%v calls=%d candidates=%d", err, calls.Load(), len(s.Candidates))
	}
}

// The adapter fails its first two calls, like a GPU that needs a moment to recover.
func TestShortInfrastructureFaultDoesNotEndTheSweep(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	flaky := `for n in 1 2; do if mkdir "$0/fault$n" 2>/dev/null; then exit 1; fi; done; exec "$@"`
	cfg.Adapter.BridgeCmd = append([]string{"/bin/sh", "-c", flaky, tmp}, cfg.Adapter.BridgeCmd...)
	rep, err := RunAutotune(TuneConfig{
		Ctx: context.Background(), TemplatePath: cfg.ControlPath, ControlPath: cfg.ControlPath, Cases: cfg.Cases, Adapter: cfg.Adapter,
		Verifier: cfg.Verifier, SkipT0: true, OutputDir: filepath.Join(tmp, "tune"),
		TimingMode: "warm", PairedProcs: 4, PairedSample: 4, Space: TuneSpace{Params: map[string][]string{"A": {"20"}}, Strategy: "grid"},
	})
	if err != nil || rep.BestGain < 15 {
		t.Fatalf("the sweep must survive a short fault: gain=%v err=%v", rep.BestGain, err)
	}
	if _, err := os.Stat(filepath.Join(tmp, "fault2")); err != nil {
		t.Fatal("the test did not inject both faults")
	}
}

func TestRetryInfraStopsOnCancelAndOtherErrors(t *testing.T) {
	t.Parallel()
	calls := 0
	plain := errors.New("candidate is wrong")
	if err := retryInfra(context.Background(), func() error { calls++; return plain }); err != plain || calls != 1 {
		t.Fatalf("only infrastructure errors are retried: calls=%d err=%v", calls, err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	calls = 0
	_ = retryInfra(ctx, func() error { calls++; cancel(); return adapter.ErrInfra })
	if calls != 1 {
		t.Fatalf("a canceled run must not try again: calls=%d", calls)
	}
	calls = 0
	_ = retryInfra(context.Background(), func() error { calls++; return fmt.Errorf("%w: %w", adapter.ErrInfra, adapter.ErrSetup) })
	if calls != 1 {
		t.Fatalf("waiting does not fix a setup fault: calls=%d", calls)
	}
}

func TestBusyHostIsWaitedFor(t *testing.T) {
	t.Parallel()
	cfg, _ := lifecycleConfig(t)
	cfg.Proposer = replaceProposer("f", "A 40", "A 20")
	r, err := newOptimizeRun(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	checks := 0 // the host is busy once before the candidate is written and once before it runs
	r.probeReg.Register(probe.NewFuncProbe("host", probe.KindHost, func(context.Context) probe.Report {
		if checks++; checks == 1 || checks == 3 {
			return probe.Report{Status: probe.StatusFail}
		}
		return probe.Report{Status: probe.StatusPass}
	}))
	r.preflightIDs = []string{"host"}
	if err := r.runLoop(context.Background()); err != nil {
		t.Fatal(err)
	}
	if best := r.arch.Best(); best.Family != "f" || checks != 4 {
		t.Fatalf("the candidate must be measured once the host is free: %+v checks=%d", best, checks)
	}
}

type deadPlanner struct{ calls int }

func (p *deadPlanner) Plan(context.Context, ProposalRequest, int, string, []string) (ExecutionPlan, error) {
	p.calls++
	return ExecutionPlan{}, errors.New("401 unauthorized")
}

func TestDeadPlannerLeavesTheExecutorRunning(t *testing.T) {
	t.Parallel()
	cfg, _ := lifecycleConfig(t)
	cfg.Budget = 24 // the fifth planner failure comes after 15 direct steps
	cfg.OrchestratorMode = "plan-execute"
	pl := &deadPlanner{}
	cfg.Planner = pl
	cfg.Proposer = &MockProposer{Fn: func(ProposalRequest) ProposalResponse { // repeats are skipped, which keeps the test short
		return ProposalResponse{Family: "f", CandidateSource: strings.Replace(lifecycleCtrl, "A 40", "A 20", 1)}
	}}
	if s := runLimited(t, cfg); s.IterationsRun != cfg.Budget || pl.calls < maxConsecutiveLLMFailures {
		t.Fatalf("want the whole budget used, got %d iterations after %d planner calls", s.IterationsRun, pl.calls)
	}
}

func TestResumeWithUnreadableSourceKeepsTheState(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	cfg.StateFile = filepath.Join(tmp, "state.json")
	cfg.Proposer = replaceProposer("f", "A 40", "A 20")
	first := candidateByFamily(t, runLimited(t, cfg), "f")
	before, _ := os.ReadFile(cfg.StateFile)
	hidden := first.SourcePath + ".away"
	if err := os.Rename(first.SourcePath, hidden); err != nil {
		t.Fatal(err)
	}
	cfg.Proposer = replaceProposer("g", "B 40", "B 35")
	if _, err := RunOptimize(context.Background(), cfg); err == nil || !strings.Contains(err.Error(), first.SourcePath) {
		t.Fatalf("want an error that names the file, got %v", err)
	}
	if after, _ := os.ReadFile(cfg.StateFile); string(after) != string(before) {
		t.Fatal("a refused resume must not change the state file")
	}
	if err := os.Rename(hidden, first.SourcePath); err != nil {
		t.Fatal(err)
	}
	if g := candidateByFamily(t, runLimited(t, cfg), "g"); g.ParentID != first.ID {
		t.Fatalf("the restored candidate must be the parent again, got %s", g.ParentID)
	}
}

func TestRelativeOutputDirIsRecordedAbsolute(t *testing.T) {
	cfg, tmp := lifecycleConfig(t)
	t.Chdir(tmp)
	cfg.OutputDir = "rel-out"
	cfg.Proposer = replaceProposer("f", "A 40", "A 20")
	if c := candidateByFamily(t, runLimited(t, cfg), "f"); !filepath.IsAbs(c.SourcePath) {
		t.Fatalf("source path %q breaks a resume from another directory", c.SourcePath)
	}
}

func TestProfilerHoldsTheDevice(t *testing.T) {
	t.Setenv("KARSI_GPU_LOCK_DIR", t.TempDir())
	_, unlock, err := adapter.LockDevice(context.Background(), 7)
	if err != nil {
		t.Fatal(err)
	}
	show := []string{"/bin/sh", "-c", "echo held=$KARSI_GPU_LOCK_HELD"}
	short, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	if out := runProfileCmd(short, show, "k.c", 1, "", 7); out != "" {
		t.Fatalf("the profiler ran while another run held the GPU: %q", out)
	}
	unlock()
	if out := runProfileCmd(context.Background(), show, "k.c", 1, "", 7); out != "held=7" {
		t.Fatalf("a nested adapter must see the held device, got %q", out)
	}
}

func TestParallelSweepStopsAtTheFirstFault(t *testing.T) {
	t.Parallel()
	cfg, tmp := lifecycleConfig(t)
	log := filepath.Join(tmp, "calls")
	cfg.Adapter.BridgeCmd = []string{"/bin/sh", "-c", `echo x >> "$0"; exit 1`, log}
	var values []string
	for i := 1; i <= 12; i++ {
		values = append(values, fmt.Sprint(i))
	}
	_, err := RunAutotune(TuneConfig{
		TemplatePath: cfg.ControlPath, ControlPath: cfg.ControlPath, Cases: cfg.Cases, Adapter: cfg.Adapter, Verifier: cfg.Verifier,
		SkipT0: true, MultiFidelity: true, OutputDir: filepath.Join(tmp, "tune"), TimingMode: "warm",
		DeviceIndices: []int{cfg.DeviceIndices[0], int(lifecycleDevice.Add(1)) + 1000},
		Space:         TuneSpace{Params: map[string][]string{"A": values}, Strategy: "grid"},
	})
	raw, _ := os.ReadFile(log)
	perTrial := len(infraRetryDelays) + 1
	if calls := strings.Count(string(raw), "x"); !errors.Is(err, adapter.ErrInfra) || calls == 0 || calls > 2*perTrial {
		t.Fatalf("each GPU may try one trial only: %d adapter calls, err=%v", calls, err)
	}
}

func TestUnreadableSpecialistIsReported(t *testing.T) {
	t.Parallel()
	a := NewArchive(StrategyHillClimb, 1, 1, 1)
	a.Record(Candidate{ID: "root", Valid: true, CaseLatenciesUs: map[int]float64{1: 100}}, "root")
	a.Record(Candidate{
		ID: "mixed", ParentID: "root", SourcePath: filepath.Join(t.TempDir(), "gone.c"),
		CaseLatenciesUs: map[int]float64{1: 50}, CaseVerdicts: map[int]string{1: "GAIN"},
	}, "mixed")
	if _, missing := a.dropStaleSources(func(string) {}); a.PerCaseBest[1].ID != "mixed" || len(missing) != 1 {
		t.Fatalf("the router would use this source, so it must be reported: missing=%v", missing)
	}
}
