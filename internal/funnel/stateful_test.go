package funnel

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestStatefulIntegrityFailClosedInT1AndT2(t *testing.T) {
	t.Parallel()
	f := false
	tr := true
	resBad := adapter.MeasureResult{
		Correct:             true, // adapter buggy: forgot to flip Correct=false
		HistoryCanaryPassed: &f,
		RestoredReplayExact: &tr,
	}
	diag := checkStatefulIntegrity(resBad)
	if !strings.Contains(diag, "history_canary_passed=false") {
		t.Fatalf("expected history canary failure diagnosis, got %q", diag)
	}

	// Verify T1 rejects candidate with ErrorStage == "stateful_integrity" and EpisodeVerdict == "INCORRECT".
	sr := &screenRun{cfg: ScreenConfig{}}
	sr.rep.StageReached = "T1"
	sr.t1CheckCandidate(7, resBad)
	if !sr.t1Rejected || sr.rep.ErrorStage != StatefulIntegrityStage {
		t.Fatalf("expected T1 fail-closed rejection with stage %q, got rejected=%v stage=%q", StatefulIntegrityStage, sr.t1Rejected, sr.rep.ErrorStage)
	}
	if gotEpV := EpisodeVerdict(sr.rep); gotEpV != "INCORRECT" {
		t.Fatalf("expected EpisodeVerdict=INCORRECT for T1 stateful_integrity failure, got %q", gotEpV)
	}

	// Verify T2 pairedCase.row marks correct=false when stateful integrity fails on a timed run.
	sig := "sig-abc"
	med := 10.0
	goodRun := adapter.MeasureResult{
		SourceSHA256:        "sha",
		NativeSignature:     &sig,
		Correct:             true,
		MedianUs:            &med,
		HistoryCanaryPassed: &tr,
		RestoredReplayExact: &tr,
		ColdProtocol:        map[string]any{"schema": "kernel-agent-rsi-cold/v1", "flush_bytes": 0, "samples": 1, "pre_call_flushes": 0, "aggregation": "median"},
		EnvironmentProtocol: map[string]any{"schema": "kernel-agent-rsi-env/v1", "backend": "noop", "before_percent": 0, "after_percent": 0},
	}
	badReplayRun := goodRun
	badReplayRun.ContinuousStepsChecked = 4
	badReplayRun.ContinuousStepsPassed = &f
	badReplayRun.StatefulError = "step 3 KV state diverged"

	pc := pairedCase{
		caseID: 1,
		pre:    [2]adapter.MeasureResult{goodRun, goodRun},
		runs:   [2][]adapter.MeasureResult{{goodRun}, {badReplayRun}},
	}
	row := pc.row(&ScreenConfig{Mode: "correctness", TimingMode: "warm"}, []int{0})
	if row["correct"] != false {
		t.Fatalf("expected T2 row correct=false on stateful integrity failure, got %v", row["correct"])
	}
	reason, _ := row["correctness_reason"].(string)
	if !strings.Contains(reason, StatefulIntegrityStage) || !strings.Contains(reason, "step 3 KV state diverged") {
		t.Fatalf("unexpected T2 correctness_reason: %q", reason)
	}

	// Confirm Rust verdict engine maps correct=false row to INCORRECT.
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer vc.Close()
	vrep, err := vc.Verdict([]map[string]any{row}, verify.VerdictOptions{MinPairs: 1})
	if err != nil {
		t.Fatalf("Verdict: %v", err)
	}
	if len(vrep.Verdicts) != 1 || vrep.Verdicts[0].Verdict != "INCORRECT" {
		t.Fatalf("expected INCORRECT verdict from Rust core, got %+v", vrep.Verdicts)
	}

	// Verify applyAggregate propagates ErrorStage == "stateful_integrity" on T2 INCORRECT verdicts.
	srT2 := &screenRun{}
	srT2.rep.StageReached = "T2"
	srT2.rep.Verdicts = vrep.Verdicts
	srT2.applyAggregate(AggregateVerdicts(vrep.Verdicts, nil))
	if srT2.rep.ErrorStage != StatefulIntegrityStage {
		t.Fatalf("expected T2 applyAggregate to set ErrorStage=%q, got %q", StatefulIntegrityStage, srT2.rep.ErrorStage)
	}
}

func TestOutputContractFailClosedInT1AndEpisodeVerdict(t *testing.T) {
	t.Parallel()
	f := false
	for _, tc := range []struct {
		name  string
		res   adapter.MeasureResult
		stage string
	}{
		{"storage_overlap", adapter.MeasureResult{Correct: true, StorageAliasFree: &f}, "storage_overlap"},
		{"output_layout", adapter.MeasureResult{Correct: true, OutputLayoutPassed: &f}, "output_layout"},
		{"candidate_oom", adapter.MeasureResult{Correct: false, OOMKind: "candidate_oom", ErrorStage: "candidate_oom", CheckStderr: "candidate_oom: out of memory"}, "candidate_oom"},
	} {
		sr := &screenRun{cfg: ScreenConfig{}}
		sr.rep.StageReached = "T1"
		sr.t1CheckCandidate(3, tc.res)
		if !sr.t1Rejected || sr.rep.ErrorStage != tc.stage {
			t.Fatalf("%s: expected rejected with stage=%q, got rejected=%v stage=%q", tc.name, tc.stage, sr.t1Rejected, sr.rep.ErrorStage)
		}
		if got := EpisodeVerdict(sr.rep); got != "INCORRECT" {
			t.Fatalf("%s: expected EpisodeVerdict=INCORRECT, got %q", tc.name, got)
		}
	}
}
