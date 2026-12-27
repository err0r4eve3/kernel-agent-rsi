package codeslice

import (
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

var (
	// Matches C/CUDA/HIP calls: ident(, ident<...>(, ident<<<...>>>(, and ns::ident(.
	cCallRe = regexp.MustCompile(`(?:[A-Za-z_][A-Za-z0-9_]*::)*([A-Za-z_][A-Za-z0-9_]*)\s*(?:<<<[^;\n]*>>>|<[^;<>\n]*>)?\s*\(`)
	// Matches Python calls: ident( and Triton launches: ident[grid](.
	pyCallRe = regexp.MustCompile(`\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]\n]*\])?\s*\(`)
)

var pyCallSkip = map[string]bool{
	"def": true, "class": true, "if": true, "elif": true, "for": true,
	"while": true, "return": true, "yield": true, "assert": true, "print": true,
	"len": true, "range": true, "int": true, "float": true, "str": true,
	"bool": true, "list": true, "dict": true, "set": true, "tuple": true,
	"min": true, "max": true, "sum": true, "abs": true, "isinstance": true,
}

func (g *Graph) symbolSource(s Symbol) string {
	lines := g.fileLines[s.File]
	if len(lines) == 0 || s.StartLine < 1 {
		return ""
	}
	start := s.StartLine - 1
	end := s.EndLine
	if end > len(lines) {
		end = len(lines)
	}
	if start >= end {
		return ""
	}
	return strings.Join(lines[start:end], "\n")
}

func (g *Graph) resolveCalls() {
	callers := make([][]string, len(g.Symbols))

	for i := range g.Symbols {
		sym := &g.Symbols[i]
		if sym.Kind == "macro" || sym.Kind == "embedded_src" {
			continue
		}
		rawBody := g.symbolSource(*sym)
		if rawBody == "" {
			continue
		}
		ext := strings.ToLower(filepath.Ext(sym.File))
		var candNames []string
		if ext == ".py" {
			candNames = extractPythonCalls(rawBody)
		} else {
			candNames = extractCLikeCalls(rawBody)
		}

		// Included files for priority resolution.
		incFiles := make(map[string]bool)
		for _, edge := range g.includesByFile[sym.File] {
			if edge.ResolvedFile != "" {
				incFiles[edge.ResolvedFile] = true
			}
		}

		seenTargets := make(map[string]bool)
		var resolved []string
		for _, cname := range candNames {
			if cname == sym.Name {
				continue // skip self-recursion
			}
			idxs := g.byName[cname]
			if len(idxs) == 0 {
				continue
			}
			targets := pickCallTargets(sym.File, incFiles, idxs, g.Symbols)
			for _, tidx := range targets {
				tid := g.Symbols[tidx].ID
				if tid == sym.ID || seenTargets[tid] {
					continue
				}
				seenTargets[tid] = true
				resolved = append(resolved, tid)
				callers[tidx] = append(callers[tidx], sym.ID)
			}
		}
		sort.Strings(resolved)
		sym.Calls = resolved
	}

	for i := range g.Symbols {
		g.Symbols[i].CalledBy = dedupSort(callers[i])
	}
}

func extractCLikeCalls(src string) []string {
	cleaned := stripCLikeCommentsAndStrings(src)
	matches := cCallRe.FindAllStringSubmatch(cleaned, -1)
	seen := make(map[string]bool, len(matches))
	var out []string
	for _, m := range matches {
		name := m[1]
		if cControlKeywords[name] || seen[name] {
			continue
		}
		seen[name] = true
		out = append(out, name)
	}
	return out
}

func extractPythonCalls(src string) []string {
	// Strip comments line by line so identifiers in comments aren't counted.
	lines := strings.Split(src, "\n")
	var buf strings.Builder
	activeTriple := ""
	for _, line := range lines {
		if activeTriple != "" {
			activeTriple = updateTripleQuoteState(line, activeTriple)
			buf.WriteByte('\n')
			continue
		}
		code := line
		if idx := strings.IndexByte(code, '#'); idx >= 0 {
			code = code[:idx]
		}
		buf.WriteString(code)
		buf.WriteByte('\n')
		activeTriple = updateTripleQuoteState(line, activeTriple)
	}
	matches := pyCallRe.FindAllStringSubmatch(buf.String(), -1)
	seen := make(map[string]bool, len(matches))
	var out []string
	for _, m := range matches {
		name := m[1]
		if pyCallSkip[name] || seen[name] {
			continue
		}
		seen[name] = true
		out = append(out, name)
	}
	return out
}

func pickCallTargets(fromFile string, incFiles map[string]bool, idxs []int, syms []Symbol) []int {
	// 1. Same file match.
	var sameFile []int
	for _, idx := range idxs {
		if syms[idx].File == fromFile {
			sameFile = append(sameFile, idx)
		}
	}
	if len(sameFile) > 0 {
		return sameFile
	}
	// 2. Directly included / imported file match.
	var fromInc []int
	for _, idx := range idxs {
		if incFiles[syms[idx].File] {
			fromInc = append(fromInc, idx)
		}
	}
	if len(fromInc) > 0 {
		return fromInc
	}
	// 3. Unique match across graph, or 4. all matches sorted deterministically.
	out := make([]int, len(idxs))
	copy(out, idxs)
	return out
}

func dedupSort(xs []string) []string {
	if len(xs) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(xs))
	out := make([]string, 0, len(xs))
	for _, x := range xs {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	sort.Strings(out)
	return out
}

// Outline builds a compact repository outline with symbol locations, includes, and protected spans.
func (g *Graph) Outline() OutlineReport {
	symsByFile := make(map[string][]SymbolSummary, len(g.Files))
	for _, s := range g.Symbols {
		symsByFile[s.File] = append(symsByFile[s.File], s.Summary())
	}

	rep := OutlineReport{
		Root:            g.Root,
		FileCount:       len(g.Files),
		SymbolCount:     len(g.Symbols),
		ProtectedRanges: append([]LineRange(nil), g.protectedRanges...),
	}
	var md strings.Builder
	fmt.Fprintf(&md, "# Code Outline (%d files, %d symbols)\n", len(g.Files), len(g.Symbols))

	for _, f := range g.Files {
		nLines := len(g.fileLines[f])
		rep.TotalLines += nLines
		var incTargets []string
		for _, edge := range g.includesByFile[f] {
			if edge.ResolvedFile != "" {
				incTargets = append(incTargets, edge.ResolvedFile)
			} else {
				incTargets = append(incTargets, edge.Target)
			}
		}
		incTargets = dedupSort(incTargets)
		fo := FileOutline{
			File:     f,
			Lines:    nLines,
			Includes: incTargets,
			Symbols:  symsByFile[f],
		}
		rep.Files = append(rep.Files, fo)

		fmt.Fprintf(&md, "\n## %s (%d lines)\n", f, nLines)
		if len(incTargets) > 0 {
			fmt.Fprintf(&md, "- includes: %s\n", strings.Join(incTargets, ", "))
		}
		for _, s := range fo.Symbols {
			tag := ""
			if s.Protected {
				tag = " [PROTECTED]"
			}
			fmt.Fprintf(&md, "- `%s` (%s) L%d-%d%s — calls:%d called_by:%d\n",
				s.Name, s.Kind, s.StartLine, s.EndLine, tag, s.CallsCount, s.CalledByCount)
		}
	}
	if len(rep.ProtectedRanges) > 0 {
		md.WriteString("\n## Protected Ranges\n")
		for _, r := range rep.ProtectedRanges {
			fmt.Fprintf(&md, "- %s:L%d-%d\n", r.File, r.StartLine, r.EndLine)
		}
	}
	rep.Markdown = md.String()
	return rep
}
