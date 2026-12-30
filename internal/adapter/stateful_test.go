package adapter

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"testing"
)

func TestAdapterForwardsStatefulIntegrityFieldsAndFailClosedErrorStage(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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

func TestOutputContractAndOOMAttributionClassification(t *testing.T) {
	t.Parallel()
	f := false
	med := 9.5
	resAlias := MeasureResult{Correct: true, MedianUs: &med}
	applyMeasureExtras(&resAlias, &benchOutput{SamplesUs: []float64{9.5}, StorageAliasFree: &f})
	if resAlias.Correct || resAlias.ErrorStage != "storage_overlap" {
		t.Fatalf("expected storage_overlap rejection, got correct=%v stage=%q", resAlias.Correct, resAlias.ErrorStage)
	}

	resLayout := MeasureResult{Correct: true, MedianUs: &med}
	applyMeasureExtras(&resLayout, &benchOutput{SamplesUs: []float64{9.5}, OutputLayoutPassed: &f})
	if resLayout.Correct || resLayout.ErrorStage != "output_layout" {
		t.Fatalf("expected output_layout rejection, got correct=%v stage=%q", resLayout.Correct, resLayout.ErrorStage)
	}

	resInOOM := MeasureResult{Correct: true, MedianUs: &med}
	applyMeasureExtras(&resInOOM, &benchOutput{SamplesUs: []float64{9.5}, OOMKind: "inputs_oom"})
	if resInOOM.ErrorStage != infraStage {
		t.Fatalf("expected inputs_oom mapped to infra stage, got %q", resInOOM.ErrorStage)
	}
	if err := replyFault(resInOOM.ErrorStage, resInOOM.CheckStderr); err == nil {
		t.Fatal("expected replyFault on inputs_oom infra stage to return ErrInfra")
	}

	if got := classifyCheckErrorStage("check failed: inputs_oom: HIP out of memory"); got != infraStage {
		t.Fatalf("expected inputs_oom classified as infra, got %q", got)
	}
	if got := classifyCheckErrorStage("check failed: candidate_oom: CUDA out of memory"); got != "candidate_oom" {
		t.Fatalf("expected candidate_oom classified as candidate_oom, got %q", got)
	}
	if got := classifyCheckErrorStage("check failed: storage_overlap: out0 overlaps input"); got != "storage_overlap" {
		t.Fatalf("expected storage_overlap stage, got %q", got)
	}
	if got := classifyCheckErrorStage("check failed: output_layout: output 0 requires column_major"); got != "output_layout" {
		t.Fatalf("expected output_layout stage, got %q", got)
	}
	if got := classifyCheckErrorStage("check failed: dtype_mismatch: precision downgrade"); got != "dtype_mismatch" {
		t.Fatalf("expected dtype_mismatch stage, got %q", got)
	}
}

func TestCmdAdapterBenchAndCompileOOMAttribution(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	tmp := t.TempDir()
	srcPath := tmp + "/cand.py"
	if err := os.WriteFile(srcPath, []byte("def run(): pass\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. bench_cmd emitting inputs_oom must surface as ErrInfra rather than blaming candidate.
	specInputsOOM := tmp + "/spec-inputs-oom.json"
	if err := os.WriteFile(specInputsOOM, []byte(`{
  "structured_errors": true,
  "bench_cmd": ["sh", "-c", "echo 'inputs_oom: HIP out of memory allocating 48GB input' >&2; exit 1"]
}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var out1 bytes.Buffer
	err := runCmdAdapterSingle(ctx, specInputsOOM, "measure", []string{"--source", srcPath, "--case", "1", "--samples", "1"}, &out1)
	if !errors.Is(err, ErrInfra) {
		t.Fatalf("expected bench_cmd inputs_oom to return ErrInfra, got err=%v out=%s", err, out1.String())
	}

	// 2. bench_cmd emitting candidate_oom under structured_errors=true must emit MeasureResult{ErrorStage: "candidate_oom"}.
	specCandOOM := tmp + "/spec-cand-oom.json"
	if err := os.WriteFile(specCandOOM, []byte(`{
  "structured_errors": true,
  "bench_cmd": ["sh", "-c", "echo 'candidate_oom: CUDA out of memory in candidate workspace' >&2; exit 1"]
}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var out2 bytes.Buffer
	if err := runCmdAdapterSingle(ctx, specCandOOM, "measure", []string{"--source", srcPath, "--case", "1", "--samples", "1"}, &out2); err != nil {
		t.Fatalf("expected structured candidate_oom JSON instead of Go error, got %v", err)
	}
	var res2 MeasureResult
	if err := json.Unmarshal(out2.Bytes(), &res2); err != nil {
		t.Fatalf("unmarshal candidate_oom MeasureResult: %v (%s)", err, out2.String())
	}
	if res2.Correct || res2.ErrorStage != "candidate_oom" || res2.OOMKind != "candidate_oom" {
		t.Fatalf("expected Correct=false ErrorStage=candidate_oom OOMKind=candidate_oom, got %+v", res2)
	}

	// 3. compile_cmd emitting inputs_oom must also surface as ErrInfra.
	specCompileInfra := tmp + "/spec-compile-oom.json"
	if err := os.WriteFile(specCompileInfra, []byte(`{
  "structured_errors": true,
  "compile_cmd": ["sh", "-c", "echo 'inputs_oom: host/device OOM before compile' >&2; exit 1"],
  "bench_cmd": ["sh", "-c", "echo '{\"samples_us\":[1.0]}'"]
}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var out3 bytes.Buffer
	err3 := runCmdAdapterSingle(ctx, specCompileInfra, "measure", []string{"--source", srcPath, "--case", "1", "--samples", "1"}, &out3)
	if !errors.Is(err3, ErrInfra) {
		t.Fatalf("expected compile_cmd inputs_oom to return ErrInfra, got err=%v out=%s", err3, out3.String())
	}
}
