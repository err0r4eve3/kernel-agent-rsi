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

// Precompile fills req.CacheRoot with the binaries of one source. It runs only the compile step, so
// later calls with the same source and cache root skip that step.
func (r *Runner) Precompile(req MultiMeasureRequest) error {
	if r.SupportsMultiCase && len(req.Cases) > 1 {
		all, err := r.runMultiJSON("compile-multi", req, deviceArgs(req.DeviceIndex))
		if err != nil {
			return err
		}
		return compileFault(all[req.Cases[0]])
	}
	for _, id := range req.Cases {
		res, err := r.runJSON("compile", MeasureRequest{
			Ctx: req.Ctx, SourcePath: req.SourcePath, Case: id, Mode: req.Mode, Seed: req.Seed + id,
			CacheRoot: req.CacheRoot, Timeout: req.Timeout,
		}, deviceArgs(req.DeviceIndex))
		if err != nil {
			return err
		}
		if err := compileFault(res); err != nil || res.SharedArtifact {
			return err
		}
	}
	return nil
}

func compileFault(res MeasureResult) error {
	if res.CompileOK == nil || !*res.CompileOK {
		return fmt.Errorf("compile step failed: %s", res.CompileStderr)
	}
	return nil
}
