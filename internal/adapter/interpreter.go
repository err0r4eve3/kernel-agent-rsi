package adapter

import (
	"path/filepath"
	"strings"
)

// Python returns the Python interpreter that runs the judge, or "" when the judge is not a Python program.
// Every other probe of a candidate must use it: the system python3 often lacks torch.
func (r *Runner) Python() string {
	if r == nil {
		return ""
	}
	path, _, spec, ok := r.bridgeSpec()
	if !ok {
		return ""
	}
	for _, cmd := range [][]string{spec.CheckMultiCmd, spec.CheckCmd, spec.BenchCmd} {
		if len(cmd) > 0 && strings.HasPrefix(filepath.Base(cmd[0]), "python") {
			python := strings.ReplaceAll(cmd[0], "{spec_dir}", filepath.Dir(mustAbs(path)))
			if strings.ContainsRune(python, filepath.Separator) {
				python = mustAbs(python) // a probe runs in another directory than the judge
			}
			return python
		}
	}
	return ""
}
