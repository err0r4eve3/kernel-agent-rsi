package adapter

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// multiBench is the timing data of one multi-case invocation.
type multiBench struct {
	cases     map[int]benchOutput
	flushes   map[int]int
	graphReps int // 0 unless graph replay ran
}

// measure runs the isolated multi-case benchmark (ONE fresh subprocess for all cases in
// this ABBA slot) and emits per-case payloads.
func (r *multiRun) measure() error {
	if err := r.guardHost("bench"); err != nil {
		return err
	}
	mon, envProto, err := r.startEnvironmentProtocol()
	if err != nil {
		return err
	}
	b := &multiBench{cases: map[int]benchOutput{}, flushes: map[int]int{}}
	if len(r.spec.FlushCmd) > 0 && *r.timingMode == "cold" {
		err = r.benchFlushed(b)
	} else {
		err = r.benchDirect(b)
	}
	if err != nil {
		if errors.Is(err, errCandidateBenchOOM) && r.spec.StructuredErrors {
			RecordEnvironmentTelemetry(envProto, mon, "after")
			results := map[string]MeasureResult{}
			for _, cid := range r.cases {
				res := r.result(cid)
				res.Correct = false
				res.OOMKind = "candidate_oom"
				res.ErrorStage = "candidate_oom"
				if res.CheckStderr == "" {
					res.CheckStderr = err.Error()
				}
				res.EnvironmentProtocol = envProto
				results[strconv.Itoa(cid)] = res
			}
			return json.NewEncoder(r.stdout).Encode(map[string]any{"results": results})
		}
		return err
	}
	RecordEnvironmentTelemetry(envProto, mon, "after")

	results := map[string]MeasureResult{}
	for _, cid := range r.cases {
		bo := b.cases[cid]
		samples := bo.SamplesUs
		res := r.result(cid)
		if bo.ReplayFailed {
			res.Correct = false
			res.ErrorStage = "post_bench_replay"
			res.CheckStderr = formatReplayError(bo.ReplayError)
		}
		res.SamplesUs = samples
		res.MedianUs = medianFloat64(samples)
		applyMeasureExtras(&res, &bo)
		if *r.timingMode == "cold" {
			res.ColdProtocol = r.coldProtocol(len(samples), b.flushes[cid])
		}
		res.EnvironmentProtocol = envProto
		res.GraphReplay = b.graphReps > 0
		res.GraphReplayReps = b.graphReps
		results[strconv.Itoa(cid)] = res
	}
	return json.NewEncoder(r.stdout).Encode(map[string]any{"results": results})
}

// benchFlushed alternates flush_cmd and a one-sample bench round for cold timing.
func (r *multiRun) benchFlushed(b *multiBench) error {
	if len(r.spec.BenchMultiCmd) == 0 {
		// Per-case fallback: flush immediately before EACH case's single-sample measurement.
		for i := 1; i <= *r.samples; i++ {
			for _, cid := range r.cases {
				vars := r.caseVars(cid)
				if _, fErr, err := r.runStep(r.spec.FlushCmd, vars); err != nil {
					return r.flushError(err, fErr)
				}
				vars["samples"] = "1"
				bOut, err := r.runBenchStep("bench_cmd", r.spec.BenchCmd, vars)
				if err != nil {
					return err
				}
				bo, err := parseBenchOutput(bOut)
				if err != nil {
					return err
				}
				if len(bo.SamplesUs) == 0 {
					return fmt.Errorf("bench_cmd missing samples_us for case %d", cid)
				}
				have := b.cases[cid]
				have.SamplesUs = append(have.SamplesUs, bo.SamplesUs[0])
				mergeBenchStateful(&have, bo)
				b.cases[cid] = have
				b.flushes[cid] = i
			}
		}
		return nil
	}
	vars := r.caseVars(r.cases[0])
	vars["cases"] = *r.casesStr
	for i := 1; i <= *r.samples; i++ {
		if _, fErr, err := r.runStep(r.spec.FlushCmd, vars); err != nil {
			return r.flushError(err, fErr)
		}
		round, err := r.benchRound(r.spec.BenchMultiCmd, "1")
		if err != nil {
			return err
		}
		for cid, bo := range round {
			have := b.cases[cid]
			have.SamplesUs = append(have.SamplesUs, bo.SamplesUs[0])
			mergeBenchStateful(&have, bo)
			b.cases[cid] = have
			if len(r.cases) == 1 {
				// External flush_cmd directly preceded this single-case batch call.
				b.flushes[cid] = i
			} else if bo.PreCallFlushes != nil {
				// Multi-case batched command must emit per-case pre-call flush proof.
				b.flushes[cid] += *bo.PreCallFlushes
			}
		}
	}
	return nil
}

func (r *multiRun) benchDirect(b *multiBench) error {
	tmpl := r.spec.BenchMultiCmd
	if ShouldUseGraphReplayMulti(r.spec, *r.timingMode, r.cases) {
		b.graphReps = graphReplayReps(r.spec)
		r.baseVars["graph_reps"] = strconv.Itoa(b.graphReps)
		tmpl = r.spec.BenchGraphMultiCmd
	}
	round, err := r.benchRound(tmpl, strconv.Itoa(*r.samples))
	if err != nil {
		return err
	}
	b.cases = round
	// Only an explicit proof count reported by the harness counts as a pre-call flush.
	for cid, bo := range round {
		if *r.timingMode == "cold" && bo.PreCallFlushes != nil {
			b.flushes[cid] = *bo.PreCallFlushes
		}
	}
	return nil
}

// benchRound times every case once: one batched subprocess, or bench_cmd per case when
// the spec has no batched command.
func (r *multiRun) benchRound(tmpl []string, samples string) (map[int]benchOutput, error) {
	if len(tmpl) == 0 {
		return r.benchPerCase(samples)
	}
	vars := cloneVars(r.baseVars)
	vars["samples"] = samples
	bOut, err := r.runBenchStep("bench_multi_cmd", tmpl, vars)
	if err != nil {
		return nil, err
	}
	var parsed struct {
		Cases map[string]benchOutput `json:"cases"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(bOut))), &parsed); err != nil {
		return nil, fmt.Errorf("parse bench_multi_cmd JSON: %w (raw=%s)", err, tailDiag(bOut))
	}
	out := map[int]benchOutput{}
	for _, cid := range r.cases {
		bo, ok := parsed.Cases[strconv.Itoa(cid)]
		if !ok || len(bo.SamplesUs) == 0 {
			return nil, fmt.Errorf("bench_multi_cmd missing samples_us for case %d", cid)
		}
		out[cid] = bo
	}
	return out, nil
}

func (r *multiRun) benchPerCase(samples string) (map[int]benchOutput, error) {
	out := map[int]benchOutput{}
	for _, cid := range r.cases {
		vars := r.caseVars(cid)
		vars["samples"] = samples
		bOut, err := r.runBenchStep("bench_cmd", r.spec.BenchCmd, vars)
		if err != nil {
			return nil, err
		}
		if out[cid], err = parseBenchOutput(bOut); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (r *multiRun) runBenchStep(name string, tmpl []string, vars map[string]string) ([]byte, error) {
	bOut, bErr, err := r.runStep(tmpl, vars)
	if err != nil {
		diag := stepDiag(bErr, bOut, err)
		bStage := classifyCheckErrorStage(diag)
		if bStage == infraStage {
			return nil, infraf("%s OOM: %s", name, diag)
		}
		if bStage == "candidate_oom" && !r.fatal(err) {
			return nil, fmt.Errorf("%w: %s", errCandidateBenchOOM, diag)
		}
		return nil, fmt.Errorf("%s failed: %w (stderr=%s)", name, err, tailDiag(bErr))
	}
	if r.truncated {
		return nil, fmt.Errorf("%s stdout exceeds the capture limit", name)
	}
	return bOut, nil
}
