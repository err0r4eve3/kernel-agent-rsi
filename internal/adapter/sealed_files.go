package adapter

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// SealedFiles lists the absolute paths that decide how a spec judges a candidate: the spec itself, its
// harness_files, every existing file its commands name, and the local Python files those scripts import. A campaign pins their hashes at its start.
// missing lists files that the commands name but that do not exist yet, so nothing can pin them.
func SealedFiles(specPath string) (files, missing []string, err error) {
	abs, err := filepath.Abs(specPath)
	if err != nil {
		return nil, nil, err
	}
	raw, err := os.ReadFile(abs)
	if err != nil {
		return nil, nil, fmt.Errorf("read adapter spec: %w", err)
	}
	var spec CmdAdapterSpec
	if err := json.Unmarshal(raw, &spec); err != nil {
		return nil, nil, fmt.Errorf("parse adapter spec %s: %w", abs, err)
	}
	dir := filepath.Dir(abs)
	files, missing = commandFilesRaw(dir,
		spec.CompileCmd, spec.ReferenceCmd, spec.ReferenceMultiCmd, spec.CheckCmd, spec.CheckMultiCmd, spec.SanitizerCmd, spec.BenchCmd, spec.BenchMultiCmd,
		spec.BenchGraphCmd, spec.BenchGraphMultiCmd, spec.FlushCmd, spec.SandboxWrapper, spec.CandidatePreflightCmd,
		spec.InspectCmd, spec.ProfileCmd)
	files = append(files, abs)
	for _, h := range spec.HarnessFiles {
		p := resolveIn(dir, h)
		if st, err := os.Stat(p); err != nil || !st.Mode().IsRegular() {
			return nil, nil, fmt.Errorf("harness file %s is not a readable file", p)
		}
		files = append(files, p)
	}
	files = withPythonImports(files)
	slices.Sort(files)
	return slices.Compact(files), missing, nil
}

// isSealableScriptExt reports whether ext names an adapter script or source file that must never slip unsealed.
func isSealableScriptExt(ext string) bool {
	switch strings.ToLower(ext) {
	case ".py", ".sh":
		return true
	}
	return verify.IsCompiledSourceExt(ext)
}

func findAncestorRoot(start string) string {
	cur := start
	for i := 0; i < 6 && cur != "" && cur != "/" && cur != "."; i++ {
		for _, marker := range []string{"go.mod", "MANIFEST.json", ".git"} {
			if _, err := os.Stat(filepath.Join(cur, marker)); err == nil {
				return cur
			}
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}
	return ""
}

// CommandFiles lists the regular files that commands name, resolved against dir. A file may also be part of
// an argument, as in "sh -c" lines and --option=path. Local Python imports of a named script are included.
// missing holds the absolute paths that do not exist.
func CommandFiles(dir string, cmds ...[]string) (files, missing []string) {
	files, missing = commandFilesRaw(dir, cmds...)
	return withPythonImports(files), missing
}

func commandFilesRaw(dir string, cmds ...[]string) (files, missing []string) {
	repoRoot := findAncestorRoot(dir)
	add := func(word string) {
		// A bare word such as "check" is an option value, but "check.py" may be a script.
		if !strings.Contains(word, "/") && filepath.Ext(word) == "" {
			return
		}
		if strings.Contains(word, "://") {
			return
		}
		explicit := (strings.HasPrefix(word, "/") && !strings.HasPrefix(word, "//")) ||
			strings.HasPrefix(word, "{spec_dir}/") ||
			(strings.Contains(word, "/") && isSealableScriptExt(filepath.Ext(word)))
		p := resolveIn(dir, word)
		if strings.Contains(p, "{") {
			return
		}
		p, err := filepath.Abs(p)
		if err != nil {
			return
		}
		st, err := os.Stat(p)
		if errors.Is(err, os.ErrNotExist) && !filepath.IsAbs(word) && !strings.HasPrefix(word, "{spec_dir}/") && repoRoot != "" {
			alt := filepath.Join(repoRoot, filepath.Clean(word))
			if ast, aerr := os.Stat(alt); aerr == nil && ast.Mode().IsRegular() {
				files = append(files, alt)
				return
			}
		}
		switch {
		case err == nil && st.Mode().IsRegular():
			files = append(files, p)
		case errors.Is(err, os.ErrNotExist) && explicit:
			missing = append(missing, p)
		}
	}
	for _, cmd := range cmds {
		for _, arg := range cmd {
			words := strings.FieldsFunc(arg, func(r rune) bool { return strings.ContainsRune(" \t\r\n'\"`;|&()<>=,:$", r) })
			if len(words) == 1 && words[0] == arg {
				add(arg)
				continue
			}
			if st, err := os.Stat(resolveIn(dir, arg)); err == nil && st.Mode().IsRegular() {
				add(arg) // a path with a space or another separator in it
				continue
			}
			for _, w := range words {
				add(w)
			}
		}
	}
	slices.Sort(missing)
	return files, slices.Compact(missing)
}

func resolveIn(dir, p string) string {
	p = strings.ReplaceAll(p, "{spec_dir}", dir)
	if !filepath.IsAbs(p) {
		p = filepath.Join(dir, p)
	}
	return filepath.Clean(p)
}
