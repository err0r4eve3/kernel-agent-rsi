package adapter

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
)

var errCandidateBenchOOM = errors.New("candidate benchmark OOM")

// measure runs the optional host guard and the isolated benchmark step with a GPU
// utilization bracket, then emits the full payload.
func (r *singleRun) measure() error {
	if err := r.guardHost("bench"); err != nil {
		return err
	}
	mon, envProto, err := r.startEnvironmentProtocol()
	if err != nil {
		return err
	}
	hg := CheckHostGuard(r.guardCfg)
	envProto["host_guard_ok"] = hg.Passed
	if hg.FreeMemMB != nil {
		envProto["host_free_mem_mb"] = *hg.FreeMemMB
	}
	if hg.RunnableProcs != nil {
		envProto["host_runnable_procs"] = *hg.RunnableProcs
	}

	if len(r.spec.FlushCmd) > 0 && *r.timingMode == "cold" {
		err = r.benchFlushed()
	} else {
		err = r.benchDirect()
	}
	if err != nil {
		if errors.Is(err, errCandidateBenchOOM) && r.spec.StructuredErrors {
			RecordEnvironmentTelemetry(envProto, mon, "after")
			res := r.result()
			res.Correct = false
			res.OOMKind = "candidate_oom"
			res.ErrorStage = "candidate_oom"
			res.EnvironmentProtocol = envProto
			return json.NewEncoder(r.stdout).Encode(res)
		}
		return err
	}

	RecordEnvironmentTelemetry(envProto, mon, "after")

	var coldProto map[string]any
	if *r.timingMode == "cold" {
		coldProto = r.coldProtocol(len(r.samplesUs), r.flushes)
	}
	if r.replayFailed {
		r.correct = false
		r.errorStage = "post_bench_replay"
		r.checkStderr = formatReplayError(r.replayError)
	}

	res := r.result()
	res.SamplesUs = r.samplesUs
	res.MedianUs = medianFloat64(r.samplesUs)
	applyMeasureExtras(&res, &r.lastBench)
	res.ColdProtocol = coldProto
	res.GraphReplay = r.usedGraphReplay
	res.GraphReplayReps = r.usedGraphReps
	res.EnvironmentProtocol = envProto
	return json.NewEncoder(r.stdout).Encode(res)
}

// runBench runs one bench subprocess and adopts its native signature if none is known yet.
func (r *singleRun) runBench(tmpl []string, vars map[string]string) (benchOutput, error) {
	bOut, bErr, err := r.runStep(tmpl, vars)
	if err != nil {
		diag := stepDiag(bErr, bOut, err)
		bStage := classifyCheckErrorStage(diag)
		if bStage == infraStage {
			return benchOutput{}, infraf("bench_cmd OOM: %s", diag)
		}
		if bStage == "candidate_oom" && !r.fatal(err) {
			r.checkStderr = diag
			return benchOutput{}, fmt.Errorf("%w: %s", errCandidateBenchOOM, diag)
		}
		return benchOutput{}, fmt.Errorf("bench_cmd failed: %w (stderr=%s)", err, tailDiag(bErr))
	}
	if r.truncated {
		return benchOutput{}, fmt.Errorf("bench_cmd stdout exceeds the capture limit")
	}
	parsed, perr := parseBenchOutput(bOut)
	if perr != nil {
		return benchOutput{}, perr
	}
	if r.nativeSig == nil && parsed.NativeSignature != nil {
		r.nativeSig = parsed.NativeSignature
	}
	if parsed.ReplayFailed {
		r.replayFailed = true
		if r.replayError == "" {
			r.replayError = parsed.ReplayError
		}
	}
	r.lastBench.SamplesUs = parsed.SamplesUs
	mergeBenchStateful(&r.lastBench, parsed)
	return parsed, nil
}

// benchFlushed alternates flush_cmd and a one-sample bench_cmd for cold timing.
func (r *singleRun) benchFlushed() error {
	r.lastBench = benchOutput{}
	for i := 0; i < *r.samples; i++ {
		_, fErr, err := r.runStep(r.spec.FlushCmd, r.vars)
		if err != nil {
			return r.flushError(err, fErr)
		}
		r.flushes++

		bVars := cloneVars(r.vars)
		bVars["samples"] = "1"
		parsed, err := r.runBench(r.spec.BenchCmd, bVars)
		if err != nil {
			return err
		}
		r.samplesUs = append(r.samplesUs, parsed.SamplesUs[0])
	}
	return nil
}

// benchDirect runs a single bench (or graph replay) subprocess for all samples.
func (r *singleRun) benchDirect() error {
	bVars := cloneVars(r.vars)
	benchTemplate := r.spec.BenchCmd
	if ShouldUseGraphReplay(r.spec, *r.timingMode, *r.caseID) {
		r.usedGraphReplay = true
		r.usedGraphReps = graphReplayReps(r.spec)
		bVars["graph_reps"] = strconv.Itoa(r.usedGraphReps)
		benchTemplate = r.spec.BenchGraphCmd
	}
	parsed, err := r.runBench(benchTemplate, bVars)
	if err != nil {
		return err
	}
	r.samplesUs = parsed.SamplesUs
	// Never fabricate cold pre_call_flushes when no flush_cmd ran:
	// accept only an explicit proof count reported by bench_cmd JSON stdout.
	if *r.timingMode == "cold" && parsed.PreCallFlushes != nil {
		r.flushes = *parsed.PreCallFlushes
	}
	return nil
}
