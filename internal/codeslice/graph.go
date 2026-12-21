package codeslice

import (
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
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

// Slice extracts targeted symbol source code, call paths, and blast-radius callers
// under a strict byte budget (default 3600 bytes).
func (g *Graph) Slice(opts SliceOptions) SliceReport {
	maxBytes := opts.MaxBytes
	if maxBytes <= 0 {
		maxBytes = DefaultSliceMaxBytes
	}
	depth := opts.Depth
	if depth <= 0 {
		depth = DefaultSliceDepth
	}
	if depth > MaxSliceDepth {
		depth = MaxSliceDepth
	}
	maxAnchors := opts.MaxAnchors
	if maxAnchors <= 0 {
		maxAnchors = DefaultMaxAnchors
	}

	rep := SliceReport{
		Root:     g.Root,
		MaxBytes: maxBytes,
	}

	anchorIdxs := g.matchAnchors(opts.Symbol, opts.Query, maxAnchors)
	if len(anchorIdxs) == 0 {
		target := opts.Symbol
		if target == "" {
			target = opts.Query
		}
		rep.Markdown = clampUTF8(fmt.Sprintf("# Code Slice\n\nNo matching symbols found for %q.\n", target), maxBytes)
		rep.Bytes = len(rep.Markdown)
		return rep
	}

	anchorSet := make(map[int]bool, len(anchorIdxs))
	for _, idx := range anchorIdxs {
		anchorSet[idx] = true
		rep.Matched = append(rep.Matched, g.Symbols[idx].Summary())
	}

	calleeIdxs, calleePaths := []int(nil), []string(nil)
	if !opts.ExcludeCallees {
		calleeIdxs, calleePaths = g.bfsSymbols(anchorIdxs, anchorSet, depth, true)
		for _, idx := range calleeIdxs {
			rep.Callees = append(rep.Callees, g.Symbols[idx].Summary())
		}
	}
	callerIdxs, callerPaths := []int(nil), []string(nil)
	if !opts.ExcludeCallers {
		callerIdxs, callerPaths = g.bfsSymbols(anchorIdxs, anchorSet, depth, false)
		for _, idx := range callerIdxs {
			rep.BlastRadius = append(rep.BlastRadius, g.Symbols[idx].Summary())
		}
	}

	// Build readable call paths.
	var paths []string
	for _, p := range callerPaths {
		paths = append(paths, p)
	}
	for _, p := range calleePaths {
		paths = append(paths, p)
	}
	rep.CallPaths = dedupSort(paths)

	// Priority 1: header + matched + call paths + blast radius signatures + callee signatures.
	var meta strings.Builder
	fmt.Fprintf(&meta, "# Code Slice (%d matched)\n", len(rep.Matched))
	meta.WriteString("\n## Matched\n")
	for _, s := range rep.Matched {
		fmt.Fprintf(&meta, "- `%s` (%s) L%d-%d%s — `%s`\n", s.ID, s.Kind, s.StartLine, s.EndLine, protTag(s.Protected), s.Signature)
	}
	if len(rep.CallPaths) > 0 {
		meta.WriteString("\n## Call Paths\n")
		for _, p := range rep.CallPaths {
			fmt.Fprintf(&meta, "- %s\n", p)
		}
	}
	if len(rep.BlastRadius) > 0 {
		meta.WriteString("\n## Blast Radius (callers)\n")
		for _, s := range rep.BlastRadius {
			fmt.Fprintf(&meta, "- `%s` (%s) L%d-%d%s — `%s`\n", s.ID, s.Kind, s.StartLine, s.EndLine, protTag(s.Protected), s.Signature)
		}
	}
	if len(rep.Callees) > 0 {
		meta.WriteString("\n## Callees (helpers)\n")
		for _, s := range rep.Callees {
			fmt.Fprintf(&meta, "- `%s` (%s) L%d-%d%s — `%s`\n", s.ID, s.Kind, s.StartLine, s.EndLine, protTag(s.Protected), s.Signature)
		}
	}

	var out strings.Builder
	out.WriteString(meta.String())
	if out.Len() > maxBytes {
		rep.Truncated = true
		rep.Markdown = clampUTF8(out.String(), maxBytes)
		rep.Bytes = len(rep.Markdown)
		return rep
	}

	// Priority 2: anchor bodies, then direct callees (helpers), then direct callers.
	type snippetReq struct {
		idx  int
		role string
	}
	var queue []snippetReq
	added := make(map[int]bool)
	push := func(idx int, role string) {
		if !added[idx] {
			added[idx] = true
			queue = append(queue, snippetReq{idx: idx, role: role})
		}
	}
	for _, idx := range anchorIdxs {
		push(idx, "anchor")
	}
	for _, idx := range calleeIdxs {
		push(idx, "callee")
	}
	for _, idx := range callerIdxs {
		push(idx, "caller")
	}

	for _, req := range queue {
		rem := maxBytes - out.Len()
		if rem < 120 {
			rep.Truncated = true
			break
		}
		sym := g.Symbols[req.idx]
		code := g.symbolSource(sym)
		header := fmt.Sprintf("\n### [%s] %s:L%d-%d (%s)%s\n```\n",
			req.role, sym.File, sym.StartLine, sym.EndLine, sym.Kind, protTag(sym.Protected))
		footer := "\n```\n"
		budgetForCode := rem - len(header) - len(footer)
		if budgetForCode < 40 {
			rep.Truncated = true
			break
		}
		trunc := false
		if len(code) > budgetForCode {
			trunc = true
			rep.Truncated = true
			code = truncateCodeLines(code, budgetForCode)
		}
		out.WriteString(header)
		out.WriteString(code)
		out.WriteString(footer)
		rep.Snippets = append(rep.Snippets, CodeSnippet{
			SymbolID:  sym.ID,
			Name:      sym.Name,
			Kind:      sym.Kind,
			File:      sym.File,
			StartLine: sym.StartLine,
			EndLine:   sym.EndLine,
			Role:      req.role,
			Protected: sym.Protected,
			Truncated: trunc,
			Code:      code,
		})
	}

	md := out.String()
	if len(md) > maxBytes {
		rep.Truncated = true
		md = clampUTF8(md, maxBytes)
	}
	rep.Markdown = md
	rep.Bytes = len(md)
	return rep
}

func (g *Graph) matchAnchors(symbol, query string, maxAnchors int) []int {
	if s := strings.TrimSpace(symbol); s != "" {
		// 1. Exact ID.
		if idx, ok := g.byID[s]; ok {
			return []int{idx}
		}
		// 2. Exact Name.
		if idxs := g.byName[s]; len(idxs) > 0 {
			out := make([]int, len(idxs))
			copy(out, idxs)
			return out
		}
		// 3. Case-insensitive Name.
		ls := strings.ToLower(s)
		var ci []int
		for i, sym := range g.Symbols {
			if strings.ToLower(sym.Name) == ls {
				ci = append(ci, i)
			}
		}
		if len(ci) > 0 {
			return ci
		}
		// 4. Substring on ID or Name.
		var sub []int
		for i, sym := range g.Symbols {
			if strings.Contains(strings.ToLower(sym.Name), ls) || strings.Contains(strings.ToLower(sym.ID), ls) {
				sub = append(sub, i)
				if len(sub) >= maxAnchors {
					break
				}
			}
		}
		return sub
	}

	q := strings.TrimSpace(query)
	if q == "" {
		return nil
	}
	terms := sliceQueryTerms(q)
	if len(terms) == 0 {
		return nil
	}
	type scored struct {
		idx   int
		score int
	}
	var cands []scored
	for i, sym := range g.Symbols {
		lname := strings.ToLower(sym.Name)
		lsig := strings.ToLower(sym.Signature)
		lfile := strings.ToLower(sym.File)
		lbody := strings.ToLower(g.symbolSource(sym))
		sc := 0
		for _, t := range terms {
			if strings.Contains(lname, t) {
				sc += 5
			}
			if strings.Contains(lsig, t) {
				sc += 2
			}
			if strings.Contains(lfile, t) {
				sc += 2
			}
			if strings.Contains(lbody, t) {
				sc++
			}
		}
		if sc > 0 {
			cands = append(cands, scored{idx: i, score: sc})
		}
	}
	sort.SliceStable(cands, func(i, j int) bool {
		if cands[i].score != cands[j].score {
			return cands[i].score > cands[j].score
		}
		return g.Symbols[cands[i].idx].ID < g.Symbols[cands[j].idx].ID
	})
	if len(cands) > maxAnchors {
		cands = cands[:maxAnchors]
	}
	out := make([]int, 0, len(cands))
	for _, c := range cands {
		out = append(out, c.idx)
	}
	return out
}

func sliceQueryTerms(q string) []string {
	var out []string
	seen := make(map[string]bool)
	add := func(t string) {
		if t != "" && !seen[t] {
			seen[t] = true
			out = append(out, t)
		}
	}
	var word []rune
	var cjk []rune
	flushWord := func() {
		if len(word) >= 2 {
			add(string(word))
		}
		word = word[:0]
	}
	flushCJK := func() {
		if len(cjk) == 1 {
			add(string(cjk))
		} else if len(cjk) > 1 {
			for i := 0; i+1 < len(cjk); i++ {
				add(string(cjk[i : i+2]))
			}
		}
		cjk = cjk[:0]
	}
	for _, r := range strings.ToLower(q) {
		switch {
		case isHan(r):
			flushWord()
			cjk = append(cjk, r)
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_':
			flushCJK()
			word = append(word, r)
		default:
			flushWord()
			flushCJK()
		}
	}
	flushWord()
	flushCJK()
	return out
}

func (g *Graph) bfsSymbols(anchors []int, anchorSet map[int]bool, maxDepth int, forward bool) ([]int, []string) {
	type node struct {
		idx   int
		depth int
		chain []string
	}
	visited := make(map[int]bool)
	var queue []node
	for _, a := range anchors {
		visited[a] = true
		queue = append(queue, node{idx: a, depth: 0, chain: []string{g.Symbols[a].ID}})
	}
	var found []int
	var paths []string
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if cur.depth >= maxDepth {
			continue
		}
		var neighbors []string
		if forward {
			neighbors = g.Symbols[cur.idx].Calls
		} else {
			neighbors = g.Symbols[cur.idx].CalledBy
		}
		for _, nid := range neighbors {
			nidx, ok := g.byID[nid]
			if !ok || visited[nidx] {
				continue
			}
			visited[nidx] = true
			if !anchorSet[nidx] {
				found = append(found, nidx)
			}
			nextChain := append([]string(nil), cur.chain...)
			if forward {
				nextChain = append(nextChain, nid)
			} else {
				nextChain = append([]string{nid}, nextChain...)
			}
			paths = append(paths, strings.Join(nextChain, " -> "))
			queue = append(queue, node{idx: nidx, depth: cur.depth + 1, chain: nextChain})
		}
	}
	sort.SliceStable(found, func(i, j int) bool {
		return g.Symbols[found[i]].ID < g.Symbols[found[j]].ID
	})
	return found, paths
}

func protTag(p bool) string {
	if p {
		return " [PROTECTED]"
	}
	return ""
}

func truncateCodeLines(code string, maxBytes int) string {
	const marker = "\n// ... truncated ..."
	if len(code) <= maxBytes {
		return code
	}
	limit := maxBytes - len(marker)
	if limit <= 0 {
		return clampUTF8(marker, maxBytes)
	}
	lines := strings.Split(code, "\n")
	var out strings.Builder
	for i, ln := range lines {
		addLen := len(ln)
		if i > 0 {
			addLen++
		}
		if out.Len()+addLen > limit {
			break
		}
		if i > 0 {
			out.WriteByte('\n')
		}
		out.WriteString(ln)
	}
	if out.Len() == 0 {
		return clampUTF8(code, limit) + marker
	}
	out.WriteString(marker)
	return out.String()
}

func clampUTF8(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(s) <= maxBytes {
		return s
	}
	end := maxBytes
	for end > 0 && !utf8.RuneStart(s[end]) {
		end--
	}
	return s[:end]
}
