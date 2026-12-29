package profiler

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
)

func newKernelSourceResolver(searchRoots []string, targetArch string) func(prof *RawProfile, i int) codeslice.KernelSourceResolution {
	roots := normalizeSearchRoots(searchRoots)
	var cached *codeslice.Graph
	if len(roots) > 0 {
		cached = codeslice.BuildSearchGraph(roots)
	}
	return func(prof *RawProfile, i int) codeslice.KernelSourceResolution {
		var hint kernelTraceHint
		if i < len(prof.traceHints) {
			hint = prof.traceHints[i]
		}
		return codeslice.ResolveKernelSource(codeslice.ResolveRequest{
			KernelName:  prof.Kernels[i].Name,
			OpName:      hint.opName,
			KernelFile:  hint.kernelFile,
			CallStack:   hint.callStack,
			SearchRoots: roots,
			TargetArch:  targetArch,
		}, cached)
	}
}

// EnrichProfileKernelSources resolves patchability verdicts, demangled canonical names,
// and editable source locations for all kernels in prof using a single shared Graph.
func EnrichProfileKernelSources(prof *RawProfile, searchRoots []string, targetArch string) {
	if prof == nil || len(prof.Kernels) == 0 {
		return
	}
	resolve := newKernelSourceResolver(searchRoots, targetArch)
	for i := range prof.Kernels {
		k := &prof.Kernels[i]
		res := resolve(prof, i)
		if res.CanonicalSymbol != "" {
			k.CanonicalName = res.CanonicalSymbol
		}
		patchable := res.Patchable
		k.Patchable = &patchable
		if res.NonPatchableKind != "" {
			k.NonPatchableKind = res.NonPatchableKind
		}
		if res.SourceFile != "" {
			k.SourceFile = res.SourceFile
		}
		if res.SourceLine > 0 {
			line := res.SourceLine
			k.SourceLine = &line
		}
		if res.Method != "" {
			k.ResolutionMethod = res.Method
		}
	}
}

func normalizeSearchRoots(roots []string) []string {
	var out []string
	seen := make(map[string]bool)
	for _, raw := range roots {
		r := strings.TrimSpace(raw)
		if r == "" {
			continue
		}
		fi, err := os.Stat(r)
		if err != nil {
			continue
		}
		dir := r
		if !fi.IsDir() {
			dir = filepath.Dir(r)
		}
		abs, err := filepath.Abs(dir)
		if err != nil {
			continue
		}
		abs = filepath.Clean(abs)
		if !seen[abs] {
			seen[abs] = true
			out = append(out, abs)
		}
	}
	return out
}

func collectDefaultSearchRoots(cfg RunConfig) []string {
	var roots []string
	roots = append(roots, cfg.searchRoots...)
	if strings.TrimSpace(cfg.WorkDir) != "" {
		roots = append(roots, cfg.WorkDir)
	}
	if strings.TrimSpace(cfg.ParseFile) != "" {
		roots = append(roots, cfg.ParseFile)
	}
	for _, arg := range cfg.Command {
		a := strings.TrimSpace(arg)
		if a == "" || strings.HasPrefix(a, "-") {
			continue
		}
		switch strings.ToLower(filepath.Ext(a)) {
		case ".py", ".cu", ".cuh", ".hip", ".maca", ".c", ".cc", ".cpp", ".h", ".hpp":
			if _, err := os.Stat(a); err == nil {
				roots = append(roots, a)
			}
		}
	}
	if wd, err := os.Getwd(); err == nil && wd != "" {
		roots = append(roots, wd)
	}
	return roots
}
