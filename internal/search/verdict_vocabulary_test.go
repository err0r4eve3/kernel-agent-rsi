package search

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// A quick test and a full score name the same failure differently. Everything that reacts to a failure must
// react the same way to both.
func TestQuickAndScoreFailuresAreTreatedAlike(t *testing.T) {
	dir := t.TempDir()
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c", Dir: dir}, baseline: filepath.Join(dir, "base.c")}
	sub := func(purpose, result string, zeroGPU bool) store.Submission {
		return store.Submission{ID: "s1", ParentID: "root", SourceSHA256: "x", Purpose: purpose, State: store.SubmissionDone, ResultJSON: result, ZeroGPUT0: zeroGPU}
	}
	for _, tc := range []struct{ name, quick, score, hint string }{
		{"compile", `{"verdict":"FAIL_COMPILE","error_stage":"compile"}`, `{"verdict":"COMPILE_ERROR","stage":"T1"}`, "kb_search"},
		{"check", `{"verdict":"FAIL_CHECK"}`, `{"verdict":"INCORRECT","stage":"T1"}`, "failed correctness check"},
		{"corner", `{"verdict":"FAIL_CORNER_CHECK","error_stage":"corner_check"}`, `{"verdict":"INCORRECT_ORACLE","stage":"T2"}`, "failed correctness check"},
		{"static", `{"error_stage":"lint"}`, `{"verdict":"REJECTED_T0","stage":"T0"}`, "kb_search"},
	} {
		for _, s := range []store.Submission{sub("quick", tc.quick, tc.name == "static"), sub("score", tc.score, tc.name == "static")} {
			verdict, stage, diag := parseSubmissionDiag(s)
			if verdict == "" {
				t.Errorf("%s %s: no verdict", tc.name, s.Purpose)
			}
			if !isKernelRepairFailure(verdict, stage, diag) {
				t.Errorf("%s %s: does not count as a failed repair", tc.name, s.Purpose)
			}
			if !isRejectedSubmissionVerdict(verdict, stage) {
				t.Errorf("%s %s: counts as a valid timed submission", tc.name, s.Purpose)
			}
			if submissionPassedCorrectness(s) || !verify.IsDisqualified(verdict, stage) {
				t.Errorf("%s %s: counts as correct", tc.name, s.Purpose)
			}
			if _, eff, _ := decideSettlement(&sessionAttributionState{}, "c", s, verdict, stage); eff.Gained {
				t.Errorf("%s %s: settled as a gain", tc.name, s.Purpose)
			}
			if got := strings.Join(buildSubmissionHintsWithContext(o, s, CampaignBudget{}, nil, []store.Submission{s}, false), "\n"); !strings.Contains(got, tc.hint) {
				t.Errorf("%s %s: hints %q lack %q", tc.name, s.Purpose, got, tc.hint)
			}
		}
	}
}

// A score that stops before the correctness check proves nothing, so nothing may be measured against it.
func TestEarlyStopIsNoCorrectParent(t *testing.T) {
	for _, tc := range []struct{ errorStage, reached, want string }{
		{"isa_noop", "PREFLIGHT", "UNCHANGED_ISA"},
		{"resource_cliff", "PREFLIGHT", "RESOURCE_CLIFF"},
		{"stateful_integrity", "T1", "INCORRECT"},
		{"candidate_oom", "T1", "INCORRECT"},
		{"", "T1", "REJECTED_T1"},
	} {
		rep := funnel.ScreenReport{ErrorStage: tc.errorStage, StageReached: tc.reached}
		v := verdictForStage(rep)
		if v != tc.want || funnel.EpisodeVerdict(rep) != tc.want {
			t.Errorf("%s at %s: score says %s, memory says %s, want %s", tc.errorStage, tc.reached, v, funnel.EpisodeVerdict(rep), tc.want)
		}
		s := store.Submission{ID: "s1", Purpose: campaign.PurposeScore, State: store.SubmissionDone,
			ResultJSON: `{"verdict":"` + v + `","stage":"` + tc.reached + `"}`}
		if submissionPassedCorrectness(s) {
			t.Errorf("%s at %s counts as a correct parent", tc.errorStage, tc.reached)
		}
	}
}

func TestHintsNameOnlyFilesThatExist(t *testing.T) {
	dir := t.TempDir()
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c", Dir: dir}, baseline: filepath.Join(dir, "base.cu")}
	slow := store.Submission{ID: "s1", ParentID: "root", SourceSHA256: "x", Family: "loop_unroll", Purpose: "quick",
		State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT"}`}
	if got := strings.Join(buildSubmissionHintsWithContext(o, slow, CampaignBudget{}, nil, []store.Submission{slow}, true), "\n"); strings.Contains(got, "<candidate_ir>") || strings.Contains(got, "diag_ir(") {
		t.Errorf("no IR file exists, but the hint asks for diag_ir: %s", got)
	}
	ablated := slow
	ablated.ID, ablated.Purpose, ablated.ResultJSON = "s4", campaign.PurposeAblate, `{"verdict":"ABLATION_TIMED","max_gain_pct":12}`
	all := []store.Submission{slow, slow, slow, ablated}
	if got := strings.Join(buildSubmissionHintsWithContext(o, ablated, CampaignBudget{}, nil, all, true), "\n"); strings.Contains(got, `purpose="ablate"`) {
		t.Errorf("an ablation just ran, but the hint asks for one: %s", got)
	}
}

func TestAblationHintNeedsCorrectCandidates(t *testing.T) {
	sub := func(id, result string) store.Submission {
		return store.Submission{ID: id, Purpose: "quick", State: store.SubmissionDone, ResultJSON: result}
	}
	suggests := func(subs ...store.Submission) bool {
		return slices.ContainsFunc(rsi.DiagnoseCampaignSubmissionsWithPolicy(subs, nil, 3), func(r rsi.BehavioralRubric) bool {
			return r.ID == "ablate-stage-ceiling-before-rewrite"
		})
	}
	if suggests(sub("a", `{"verdict":"FAIL_COMPILE"}`), sub("b", `{"verdict":"FAIL_CHECK"}`), sub("c", `{"error_stage":"lint"}`)) {
		t.Error("failed drafts say nothing about the ceiling of a stage")
	}
	if !suggests(sub("a", `{"verdict":"PASS_SLOWER"}`), sub("b", `{"verdict":"PASS_SLOWER"}`)) {
		t.Error("two correct candidates without speedup must suggest an ablation")
	}
}

func TestInvalidOperatorContractIsReported(t *testing.T) {
	dir := t.TempDir()
	control := filepath.Join(dir, "demo_op.c")
	if err := os.WriteFile(control, []byte("int x;\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := OptimizeConfig{ControlPath: control, StateFile: filepath.Join(dir, "root", "c", "state.json")}
	if err := cfg.operatorContractProblem(); err != nil {
		t.Fatalf("no contract file is no problem: %v", err)
	}
	path := filepath.Join(dir, "contract.json")
	if err := os.WriteFile(path, []byte(`{"schema_version":"1","op_name":"demo_op","sub_cases":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := cfg.operatorContractProblem(); err == nil || !strings.Contains(err.Error(), path) {
		t.Fatalf("an unusable contract must be named, got %v", err)
	}
	if got := strings.Join(buildT0Redlines(cfg), "\n"); !strings.Contains(got, "NOT enforced") {
		t.Errorf("the agent is not told: %s", got)
	}
	if _, err := harness.SaveOperatorContract(path, harness.OperatorContract{Schema: harness.OperatorContractSchemaV1, Task: "demo_op",
		Preconditions: []harness.PreconditionSpec{{ID: "P1", Category: "purity", Statement: "s", StaticPattern: "BUG", StaticMustNotMatch: true}}}); err != nil {
		t.Fatal(err)
	}
	if err := cfg.operatorContractProblem(); err != nil || cfg.resolveOperatorContract() == nil {
		t.Errorf("a valid contract: %v", err)
	}
}
