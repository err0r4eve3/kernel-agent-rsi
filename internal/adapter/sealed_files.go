package adapter

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// SealedFiles lists the absolute paths that decide how a spec judges a candidate: the spec itself, its
// harness_files, and every existing file its commands name. A campaign pins their hashes at its start.
func SealedFiles(specPath string) ([]string, error) {
	abs, err := filepath.Abs(specPath)
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(abs)
	if err != nil {
		return nil, fmt.Errorf("read adapter spec: %w", err)
	}
	var spec CmdAdapterSpec
	if err := json.Unmarshal(raw, &spec); err != nil {
		return nil, fmt.Errorf("parse adapter spec %s: %w", abs, err)
	}
	dir := filepath.Dir(abs)
	resolve := func(p string) string {
		p = strings.ReplaceAll(p, "{spec_dir}", dir)
		if !filepath.IsAbs(p) {
			p = filepath.Join(dir, p)
		}
		return filepath.Clean(p)
	}
	files := []string{abs}
	for _, h := range spec.HarnessFiles {
		p := resolve(h)
		if st, err := os.Stat(p); err != nil || !st.Mode().IsRegular() {
			return nil, fmt.Errorf("harness file %s is not a readable file", p)
		}
		files = append(files, p)
	}
	for _, cmd := range [][]string{
		spec.CompileCmd, spec.ReferenceCmd, spec.CheckCmd, spec.CheckMultiCmd, spec.SanitizerCmd, spec.BenchCmd, spec.BenchMultiCmd,
		spec.BenchGraphCmd, spec.BenchGraphMultiCmd, spec.FlushCmd, spec.SandboxWrapper, spec.CandidatePreflightCmd,
		spec.InspectCmd,
	} {
		for _, arg := range cmd {
			// Only path-like arguments count: a bare word such as "check" is an option value.
			if !strings.Contains(arg, "/") {
				continue
			}
			p := resolve(arg)
			if strings.Contains(p, "{") {
				continue
			}
			if st, err := os.Stat(p); err == nil && st.Mode().IsRegular() {
				files = append(files, p)
			}
		}
	}
	slices.Sort(files)
	return slices.Compact(files), nil
}
