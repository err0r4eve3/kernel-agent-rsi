package adapter

import "fmt"

// CanPrecompile reports whether the adapter has a compile step that can run without a measurement.
func (r *Runner) CanPrecompile() bool {
	if r == nil {
		return false
	}
	_, _, spec, ok := r.bridgeSpec()
	return ok && len(spec.CompileCmd) > 0
}

// CompileResults runs only the CPU compile step for req.Cases, reusing shared artifacts so
// case-independent binaries compile in a single subprocess outside the GPU device lock.
func (r *Runner) CompileResults(req MultiMeasureRequest) (map[int]MeasureResult, int, error) {
	if r.SupportsMultiCase && len(req.Cases) > 1 {
		all, err := r.runMultiJSON("compile-multi", req, deviceArgs(req.DeviceIndex))
		if err != nil {
			return nil, 1, err
		}
		return all, 1, nil
	}
	out := make(map[int]MeasureResult, len(req.Cases))
	calls := 0
	for i, id := range req.Cases {
		calls++
		res, err := r.runJSON("compile", MeasureRequest{
			Ctx: req.Ctx, SourcePath: req.SourcePath, Case: id, Mode: req.Mode, Seed: req.Seed + id,
			CacheRoot: req.CacheRoot,
		}, deviceArgs(req.DeviceIndex))
		if err != nil {
			return out, calls, err
		}
		out[id] = res
		if (res.CompileOK != nil && !*res.CompileOK) || res.ErrorStage == "candidate_oom" {
			break
		}
		if res.SharedArtifact {
			for _, other := range req.Cases[i+1:] {
				out[other] = res
			}
			break
		}
	}
	return out, calls, nil
}

// Precompile fills req.CacheRoot with the binaries of one source. It runs only the compile step, so
// later calls with the same source and cache root skip that step.
func (r *Runner) Precompile(req MultiMeasureRequest) error {
	all, _, err := r.CompileResults(req)
	if err != nil {
		return err
	}
	for _, id := range req.Cases {
		res, ok := all[id]
		if !ok {
			if len(req.Cases) > 0 {
				res = all[req.Cases[0]]
			}
		}
		if err := compileFault(res); err != nil || res.SharedArtifact {
			return err
		}
	}
	return nil
}

func compileFault(res MeasureResult) error {
	if res.CompileOK == nil || !*res.CompileOK || res.ErrorStage == "candidate_oom" { // no binary in the cache
		return fmt.Errorf("compile step failed: %s", res.CompileStderr)
	}
	return nil
}
