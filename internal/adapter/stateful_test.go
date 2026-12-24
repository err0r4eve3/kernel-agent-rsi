package adapter

import (
	"testing"
)

func TestAdapterForwardsStatefulIntegrityFieldsAndFailClosedErrorStage(t *testing.T) {
	f := false
	tr := true
	bo := benchOutput{
		SamplesUs:              []float64{12.0, 12.1},
		HistoryCanaryPassed:    &tr,
		RestoredReplayExact:    &tr,
		ContinuousStepsChecked: 4,
		ContinuousStepsPassed:  &f,
		StatefulError:          "continuous_steps[step=2,out=0]: unsynchronized state drift exceeded atol=0.01",
	}
	med := 12.05
	res := MeasureResult{
		Correct:  true,
		MedianUs: &med,
	}
	applyMeasureExtras(&res, &bo)
	if res.Correct {
		t.Fatal("expected applyMeasureExtras to fail-closed Correct=false on ContinuousStepsPassed=false")
	}
	if res.ErrorStage != "stateful_integrity" {
		t.Fatalf("expected ErrorStage=stateful_integrity, got %q", res.ErrorStage)
	}
	if res.ContinuousStepsChecked != 4 || res.ContinuousStepsPassed == nil || *res.ContinuousStepsPassed {
		t.Fatalf("expected ContinuousSteps fields forwarded, got checked=%d passed=%v", res.ContinuousStepsChecked, res.ContinuousStepsPassed)
	}
	if classifyCheckErrorStage("check failed: history_canary: candidate mutated read-only input") != "stateful_integrity" {
		t.Fatal("expected classifyCheckErrorStage to map history_canary to stateful_integrity")
	}
	if classifyCheckErrorStage("check failed: out[0]: max_abs_err=0.5") != "check" {
		t.Fatal("expected ordinary mismatch to stay error_stage=check")
	}
}

func TestMergeBenchStatefulStickyFalseAcrossColdFlushedRounds(t *testing.T) {
	f := false
	tr := true
	var acc benchOutput

	// Round 1 fails history canary & continuous steps.
	mergeBenchStateful(&acc, benchOutput{
		HistoryCanaryPassed:    &f,
		RestoredReplayExact:    &tr,
		ContinuousStepsChecked: 2,
		ContinuousStepsPassed:  &f,
		StatefulError:          "history_canary: page 3 corrupted on round 1",
	})
	// Round 2 passes everything; round-1 failures must remain sticky-false!
	mergeBenchStateful(&acc, benchOutput{
		HistoryCanaryPassed:    &tr,
		RestoredReplayExact:    &tr,
		ContinuousStepsChecked: 4,
		ContinuousStepsPassed:  &tr,
	})
	if acc.HistoryCanaryPassed == nil || *acc.HistoryCanaryPassed {
		t.Fatalf("expected HistoryCanaryPassed sticky-false across flushed rounds, got %v", acc.HistoryCanaryPassed)
	}
	if acc.ContinuousStepsPassed == nil || *acc.ContinuousStepsPassed {
		t.Fatalf("expected ContinuousStepsPassed sticky-false across flushed rounds, got %v", acc.ContinuousStepsPassed)
	}
	if acc.ContinuousStepsChecked != 2 {
		t.Fatalf("expected failure step count 2 preserved, got %d", acc.ContinuousStepsChecked)
	}
	if acc.StatefulError != "history_canary: page 3 corrupted on round 1" {
		t.Fatalf("expected first StatefulError preserved, got %q", acc.StatefulError)
	}

	// Round 3 fails RestoredReplayExact after earlier true; must transition to false.
	mergeBenchStateful(&acc, benchOutput{
		RestoredReplayExact: &f,
	})
	if acc.RestoredReplayExact == nil || *acc.RestoredReplayExact {
		t.Fatalf("expected RestoredReplayExact to latch false on round 3, got %v", acc.RestoredReplayExact)
	}
}

