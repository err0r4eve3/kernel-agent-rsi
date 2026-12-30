package adapter

import "strings"

func (s CmdAdapterSpec) downstreamCommands() [][]string {
	return [][]string{
		s.CheckCmd,
		s.CheckMultiCmd,
		s.BenchCmd,
		s.BenchMultiCmd,
		s.BenchGraphCmd,
		s.BenchGraphMultiCmd,
		s.SanitizerCmd,
	}
}

// ConsumesCompiledArtifact reports whether compile_cmd produces an ahead-of-time {artifact}
// consumed by check, bench, or sanitizer commands. Python/Triton JIT harnesses whose compile_cmd
// executes candidate kernels on the GPU without passing {artifact} to check/bench return false.
func (s CmdAdapterSpec) ConsumesCompiledArtifact() bool {
	if len(s.CompileCmd) == 0 {
		return false
	}
	for _, cmd := range s.downstreamCommands() {
		for _, tok := range cmd {
			if strings.Contains(tok, "{artifact}") {
				return true
			}
		}
	}
	return false
}

// CanPrecompileUnlocked reports whether compile_cmd is an ahead-of-time CPU build whose {artifact}
// is consumed by check/bench, making it safe to execute outside the exclusive GPU device lock.
func (r *Runner) CanPrecompileUnlocked() bool {
	if r == nil {
		return false
	}
	_, _, spec, ok := r.bridgeSpec()
	return ok && spec.ConsumesCompiledArtifact()
}
