package codeslice

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// ResolveRequest describes one GPU kernel observed in a profiler trace.
type ResolveRequest struct {
	KernelName  string   `json:"kernel_name"`
	OpName      string   `json:"op_name,omitempty"`
	KernelFile  string   `json:"kernel_file,omitempty"`
	CallStack   []string `json:"call_stack,omitempty"`
	SearchRoots []string `json:"search_roots,omitempty"`
	TargetArch  string   `json:"target_arch,omitempty"`
}

// KernelSourceResolution captures the patchability verdict and mapped source location.
type KernelSourceResolution struct {
	KernelName       string `json:"kernel_name"`
	CanonicalSymbol  string `json:"canonical_symbol,omitempty"`
	Patchable        bool   `json:"patchable"`
	NonPatchableKind string `json:"non_patchable_kind,omitempty"`
	Reason           string `json:"reason,omitempty"`
	SourceFile       string `json:"source_file,omitempty"`
	SourceLine       int    `json:"source_line,omitempty"`
	SourceSymbol     string `json:"source_symbol,omitempty"`
	Method           string `json:"method"`
}

var (
	launcherPathRe    = regexp.MustCompile(`^(?P<path>.+?\.py)(?:\((?P<pline>\d+)\)|[:#]L?(?P<cline>\d+))(?::?\s*(?P<func>[A-Za-z_]\w*))?\s*$`)
	tensileTileRe     = regexp.MustCompile(`MT\d+x\d+x\d+`)
	tensileISARe      = regexp.MustCompile(`_ISA(\d+)_`)
	tensileSolutionRe = regexp.MustCompile(`^Cijk_(A[a-z]+)_(B[a-z]+)_([A-Za-z0-9]+)`)
)

// BuildSearchGraph indexes safe source roots into a merged Graph suitable for
// batch kernel-symbol lookup without scanning filesystem roots or home roots.
func BuildSearchGraph(roots []string) *Graph {
	if len(roots) == 0 {
		return nil
	}
	home, _ := os.UserHomeDir()
	home = filepath.Clean(home)
	sources := make(map[string]string)
	seenRoot := make(map[string]bool)

	for _, rawRoot := range roots {
		r := strings.TrimSpace(rawRoot)
		if r == "" {
			continue
		}
		abs, err := filepath.Abs(r)
		if err != nil {
			continue
		}
		abs = filepath.Clean(abs)
		if seenRoot[abs] || isOverbroadRoot(abs, home) {
			continue
		}
		seenRoot[abs] = true
		g, err := Build(abs)
		if err != nil || g == nil {
			continue
		}
		for _, rel := range g.Files {
			if len(sources) >= maxIndexedFiles {
				break
			}
			full := rel
			if !filepath.IsAbs(rel) {
				full = filepath.Clean(filepath.Join(g.Root, filepath.FromSlash(rel)))
			}
			if _, exists := sources[full]; !exists {
				sources[full] = g.fileSources[rel]
			}
		}
		if len(sources) >= maxIndexedFiles {
			break
		}
	}
	if len(sources) == 0 {
		return nil
	}
	merged, err := BuildFromSources("", sources)
	if err != nil {
		return nil
	}
	return merged
}

func isOverbroadRoot(abs, home string) bool {
	if abs == "/" || abs == "." || abs == "" {
		return true
	}
	if filepath.Dir(abs) == abs {
		return true
	}
	if home != "" && abs == home {
		return true
	}
	return false
}

// ResolveKernelSource runs the patchability gate, optional library artifact lookup,
// Triton/Gluon launcher resolution, and workspace symbol indexing.
func ResolveKernelSource(req ResolveRequest, cached *Graph) KernelSourceResolution {
	baseName, _, canonical := CanonicalKernelSymbol(req.KernelName)
	out := KernelSourceResolution{
		KernelName:      req.KernelName,
		CanonicalSymbol: canonical,
		Patchable:       true,
		Method:          "unresolved",
	}

	g := cached
	if g == nil && len(req.SearchRoots) > 0 {
		g = BuildSearchGraph(req.SearchRoots)
	}

	verdict := ClassifyPatchability(req.KernelName, req.OpName, req.KernelFile, req.CallStack)
	if !verdict.Patchable {
		// Allow workspace-resident editable CK source definitions to override the heuristic gate.
		if verdict.Kind == "rocm_ck_template" && g != nil && baseName != "" {
			if sym, ok := lookupSymbolInGraph(g, baseName, req.TargetArch); ok {
				out.Patchable = true
				out.SourceFile = sym.File
				out.SourceLine = sym.StartLine
				out.SourceSymbol = sym.Name
				out.Method = "symbol_index"
				return out
			}
		}
		out.Patchable = false
		out.NonPatchableKind = verdict.Kind
		out.Reason = verdict.Reason
		out.Method = "gate_non_patchable"
		if verdict.Kind == "tensile_precompiled" {
			if datPath := resolveTensileArtifact(req.KernelName, req.TargetArch); datPath != "" {
				out.SourceFile = datPath
				out.Method = "library_artifact"
			}
		}
		return out
	}

	if res, ok := resolveFromLauncherHints(req, baseName); ok {
		if !res.Patchable {
			res.KernelName = req.KernelName
			res.CanonicalSymbol = canonical
			return res
		}
		res.KernelName = req.KernelName
		res.CanonicalSymbol = canonical
		return res
	}

	if g != nil && baseName != "" {
		if sym, ok := lookupSymbolInGraph(g, baseName, req.TargetArch); ok {
			out.SourceFile = sym.File
			out.SourceLine = sym.StartLine
			out.SourceSymbol = sym.Name
			out.Method = "symbol_index"
			return out
		}
		if file, line, symName, ok := lookupEmbeddedKernel(g, baseName); ok {
			out.SourceFile = file
			out.SourceLine = line
			out.SourceSymbol = symName
			out.Method = "embedded_symbol_index"
			return out
		}
		if sym, ok := lookupTritonSymbolInGraph(g, baseName, req.TargetArch); ok {
			out.SourceFile = sym.File
			out.SourceLine = sym.StartLine
			out.SourceSymbol = sym.Name
			out.Method = "triton_symbol_index"
			return out
		}
	}
	return out
}

func resolveFromLauncherHints(req ResolveRequest, baseName string) (KernelSourceResolution, bool) {
	candidates := make([]string, 0, 1+len(req.CallStack))
	if strings.TrimSpace(req.KernelFile) != "" {
		candidates = append(candidates, req.KernelFile)
	}
	for _, frame := range req.CallStack {
		low := strings.ToLower(frame)
		if !strings.Contains(low, ".py") {
			continue
		}
		if strings.Contains(low, "site-packages/torch/") || strings.Contains(low, "site-packages/triton/") {
			continue
		}
		candidates = append(candidates, frame)
	}
	for _, cand := range candidates {
		pyPath, lineHint, fnHint := parseLauncherForm(cand)
		if pyPath == "" || !strings.HasSuffix(strings.ToLower(pyPath), ".py") {
			continue
		}
		if !isEditableSourcePath(pyPath) {
			if hasInductorMarker(pyPath) {
				return KernelSourceResolution{
					Patchable:        false,
					NonPatchableKind: "triton_inductor_generated",
					Reason:           "compiler-generated cache Python kernel",
					SourceFile:       pyPath,
					Method:           "gate_non_patchable",
				}, true
			}
			continue
		}
		resolved := resolveExistingPath(pyPath, req.SearchRoots)
		if resolved == "" {
			continue
		}
		lineNo, symName := pinPythonKernelLine(resolved, fnHint, baseName)
		if lineNo <= 0 && lineHint > 0 {
			lineNo = lineHint
		}
		if symName == "" {
			symName = fnHint
		}
		return KernelSourceResolution{
			Patchable:    true,
			SourceFile:   resolved,
			SourceLine:   lineNo,
			SourceSymbol: symName,
			Method:       "triton_launcher",
		}, true
	}
	return KernelSourceResolution{}, false
}

func parseLauncherForm(raw string) (pyPath string, line int, fn string) {
	text := strings.TrimSpace(raw)
	if text == "" {
		return "", 0, ""
	}
	m := launcherPathRe.FindStringSubmatch(text)
	if m == nil {
		return text, 0, ""
	}
	pyPath = strings.TrimSpace(m[1])
	lineStr := m[2]
	if lineStr == "" {
		lineStr = m[3]
	}
	if lineStr != "" {
		if n, err := strconv.Atoi(lineStr); err == nil && n > 0 {
			line = n
		}
	}
	fn = strings.TrimSpace(m[4])
	return pyPath, line, fn
}

func resolveExistingPath(p string, searchRoots []string) string {
	if fi, err := os.Stat(p); err == nil && !fi.IsDir() {
		if abs, aerr := filepath.Abs(p); aerr == nil {
			return abs
		}
		return filepath.Clean(p)
	}
	if filepath.IsAbs(p) {
		return ""
	}
	for _, root := range searchRoots {
		joined := filepath.Join(root, p)
		if fi, err := os.Stat(joined); err == nil && !fi.IsDir() {
			if abs, aerr := filepath.Abs(joined); aerr == nil {
				return abs
			}
			return filepath.Clean(joined)
		}
	}
	return ""
}

func pinPythonKernelLine(pyPath, fnHint, baseName string) (int, string) {
	g, err := Build(pyPath)
	if err != nil || g == nil {
		return 0, ""
	}
	var kernels []Symbol
	var funcs []Symbol
	for _, s := range g.Symbols {
		if s.Protected || !s.Editable {
			continue
		}
		if s.Kind == "kernel" {
			kernels = append(kernels, s)
		} else if s.Kind == "func" {
			funcs = append(funcs, s)
		}
	}
	if fnHint != "" {
		for _, s := range kernels {
			if s.Name == fnHint {
				return s.StartLine, s.Name
			}
		}
		for _, s := range funcs {
			if s.Name == fnHint {
				return s.StartLine, s.Name
			}
		}
	}
	core := normalizeTritonCore(baseName)
	if core != "" {
		for _, s := range kernels {
			if strings.Trim(strings.ToLower(s.Name), "_") == core {
				return s.StartLine, s.Name
			}
		}
		for _, s := range kernels {
			low := strings.Trim(strings.ToLower(s.Name), "_")
			if strings.Contains(low, core) || strings.Contains(core, low) {
				return s.StartLine, s.Name
			}
		}
	}
	if len(kernels) == 1 {
		return kernels[0].StartLine, kernels[0].Name
	}
	return 0, ""
}

func lookupSymbolInGraph(g *Graph, baseName, targetArch string) (Symbol, bool) {
	idxs := g.byName[baseName]
	if len(idxs) == 0 {
		return Symbol{}, false
	}
	archLow := strings.ToLower(strings.TrimSpace(targetArch))
	var cands []Symbol
	for _, idx := range idxs {
		s := g.Symbols[idx]
		if s.Protected || !s.Editable || !isEditableSourcePath(s.File) {
			continue
		}
		cands = append(cands, s)
	}
	if len(cands) == 0 {
		return Symbol{}, false
	}
	sort.SliceStable(cands, func(i, j int) bool {
		ki, kj := symbolKindRank(cands[i].Kind), symbolKindRank(cands[j].Kind)
		if ki != kj {
			return ki < kj
		}
		ai := archLow != "" && strings.Contains(strings.ToLower(cands[i].File), archLow)
		aj := archLow != "" && strings.Contains(strings.ToLower(cands[j].File), archLow)
		if ai != aj {
			return ai
		}
		return len(cands[i].File) < len(cands[j].File)
	})
	return cands[0], true
}

func symbolKindRank(kind string) int {
	switch kind {
	case "kernel":
		return 0
	case "device_fn":
		return 1
	case "func":
		return 2
	default:
		return 3
	}
}

func lookupEmbeddedKernel(g *Graph, baseName string) (file string, line int, symName string, ok bool) {
	identRe := regexp.MustCompile(`\b` + regexp.QuoteMeta(baseName) + `\b`)
	for _, s := range g.Symbols {
		if s.Kind != "embedded_src" || s.Protected || !s.Editable {
			continue
		}
		lines := g.fileLines[s.File]
		if len(lines) == 0 {
			continue
		}
		end := min(len(lines), s.EndLine)
		for idx := max(0, s.StartLine-1); idx < end; idx++ {
			if !identRe.MatchString(lines[idx]) {
				continue
			}
			// Require a __global__ qualifier on this or the preceding 2 lines.
			ctxStart := max(max(0, s.StartLine-1), idx-2)
			window := strings.Join(lines[ctxStart:idx+1], " ")
			if strings.Contains(window, "__global__") {
				return s.File, idx + 1, baseName, true
			}
		}
	}
	return "", 0, "", false
}

func lookupTritonSymbolInGraph(g *Graph, baseName, targetArch string) (Symbol, bool) {
	core := normalizeTritonCore(baseName)
	if len(core) < 3 {
		return Symbol{}, false
	}
	archLow := strings.ToLower(strings.TrimSpace(targetArch))
	var exact []Symbol
	var sub []Symbol
	for _, s := range g.Symbols {
		if s.Kind != "kernel" || s.Protected || !s.Editable || !strings.HasSuffix(strings.ToLower(s.File), ".py") {
			continue
		}
		if !isEditableSourcePath(s.File) {
			continue
		}
		low := strings.Trim(strings.ToLower(s.Name), "_")
		if low == core {
			exact = append(exact, s)
		} else if len(low) >= 3 && (strings.Contains(low, core) || strings.Contains(core, low)) {
			sub = append(sub, s)
		}
	}
	cands := exact
	if len(cands) == 0 {
		cands = sub
	}
	if len(cands) == 0 {
		return Symbol{}, false
	}
	sort.SliceStable(cands, func(i, j int) bool {
		ai := archLow != "" && strings.Contains(strings.ToLower(cands[i].File), archLow)
		aj := archLow != "" && strings.Contains(strings.ToLower(cands[j].File), archLow)
		if ai != aj {
			return ai
		}
		return len(cands[i].File) < len(cands[j].File)
	})
	return cands[0], true
}

func resolveTensileArtifact(kernelName, targetArch string) string {
	tile := tensileTileRe.Find([]byte(kernelName))
	if len(tile) == 0 {
		return ""
	}
	dirs := discoverVendorLibDirs()
	if len(dirs) == 0 {
		return ""
	}
	archLow := strings.ToLower(strings.TrimSpace(targetArch))
	if archLow == "" {
		if m := tensileISARe.FindStringSubmatch(kernelName); m != nil {
			archLow = "gfx" + m[1]
		}
	}
	sol := tensileSolutionRe.FindStringSubmatch(kernelName)
	var layout []string
	dtypeTag := ""
	if sol != nil {
		layout = []string{strings.ToLower(sol[1]), strings.ToLower(sol[2])}
		if len(sol[3]) >= 2 {
			dtypeTag = "type_" + strings.ToLower(sol[3][:2])
		}
	}
	var cands []string
	for _, d := range dirs {
		matches, _ := filepath.Glob(filepath.Join(d, "*.dat"))
		for _, dat := range matches {
			low := strings.ToLower(filepath.Base(dat))
			if archLow != "" && !strings.Contains(low, archLow) && !strings.Contains(low, "fallback") {
				continue
			}
			okLayout := true
			for _, tok := range layout {
				if !strings.Contains(low, tok) {
					okLayout = false
					break
				}
			}
			if okLayout {
				cands = append(cands, dat)
			}
		}
	}
	sort.SliceStable(cands, func(i, j int) bool {
		di := dtypeTag != "" && strings.Contains(strings.ToLower(filepath.Base(cands[i])), dtypeTag)
		dj := dtypeTag != "" && strings.Contains(strings.ToLower(filepath.Base(cands[j])), dtypeTag)
		if di != dj {
			return di
		}
		return len(cands[i]) < len(cands[j])
	})
	for _, dat := range cands {
		b, err := os.ReadFile(dat)
		if err != nil {
			continue
		}
		if bytes.Contains(b, tile) {
			return dat
		}
	}
	return ""
}

func discoverVendorLibDirs() []string {
	var rawDirs []string
	if env := strings.TrimSpace(os.Getenv("TRACELENS_ROCM_LIBRARY_DIRS")); env != "" {
		for _, part := range strings.FieldsFunc(env, func(r rune) bool {
			return r == ',' || r == os.PathListSeparator
		}) {
			if p := strings.TrimSpace(part); p != "" {
				rawDirs = append(rawDirs, p)
			}
		}
	} else {
		var bases []string
		for _, key := range []string{"ROCM_PATH", "ROCM_HOME"} {
			if v := strings.TrimSpace(os.Getenv(key)); v != "" {
				bases = append(bases, v)
			}
		}
		if globs, err := filepath.Glob("/opt/rocm*"); err == nil {
			bases = append(bases, globs...)
		}
		bases = append(bases, "/opt/maca")
		subs := []string{
			"lib/hipblaslt/library",
			"lib/rocblas/library",
			"lib/mcblas/library",
			"lib/mcblaslt/library",
		}
		for _, base := range bases {
			for _, sub := range subs {
				rawDirs = append(rawDirs, filepath.Join(base, sub))
			}
		}
	}
	var out []string
	seen := make(map[string]bool)
	for _, d := range rawDirs {
		if fi, err := os.Stat(d); err != nil || !fi.IsDir() {
			continue
		}
		real, err := filepath.EvalSymlinks(d)
		if err != nil {
			real = filepath.Clean(d)
		}
		if !seen[real] {
			seen[real] = true
			out = append(out, real)
		}
	}
	return out
}
