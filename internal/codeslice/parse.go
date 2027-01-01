package codeslice

import (
	"cmp"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	maxIndexedFiles = 500
	maxFileBytes    = 2 * 1024 * 1024
)

var skipDirs = map[string]bool{
	".git": true, "node_modules": true, "target": true, "build": true,
	"dist": true, "__pycache__": true, ".venv": true, "venv": true,
	"scratch": true, ".karsi": true, ".karsi-memory": true, ".karsi-queue": true, ".claude": true,
}

var (
	cIncludeRe = regexp.MustCompile(`^\s*#\s*include\s*"([^"]+)"`)
	cDefineRe  = regexp.MustCompile(`^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(\([^)]*\))?(.*)$`)
	cTypeRe    = regexp.MustCompile(`^\s*(?:template\s*<[^>]*>\s*)?(?:struct|class|union)\s+(?:alignas\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)`)
	cIdentRe   = regexp.MustCompile(`[A-Za-z_][A-Za-z0-9_]*`)

	pyDefClassRe = regexp.MustCompile(`^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b`)
	pyImportRe   = regexp.MustCompile(`^\s*import\s+([A-Za-z_][A-Za-z0-9_.,\s]*)`)
	pyFromImpRe  = regexp.MustCompile(`^\s*from\s+(\.*[A-Za-z_][A-Za-z0-9_.]*|\.+)\s+import\s+`)
	pyAssignRe   = regexp.MustCompile(`^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:[rRbBuUfF]{0,2})("""|'''|"|')`)
)

var cControlKeywords = map[string]bool{
	"if": true, "for": true, "while": true, "switch": true, "catch": true,
	"else": true, "do": true, "return": true, "sizeof": true, "decltype": true,
	"alignas": true, "alignof": true, "namespace": true, "struct": true,
	"class": true, "union": true, "enum": true, "typedef": true, "using": true,
	"delete": true, "new": true, "throw": true, "try": true, "case": true,
	"__attribute__": true, "static_assert": true,
}

// Build indexes a single source file or directory tree into a Graph.
func Build(target string) (*Graph, error) {
	abs, err := filepath.Abs(target)
	if err != nil {
		return nil, err
	}
	fi, err := os.Stat(abs)
	if err != nil {
		return nil, err
	}
	sources := make(map[string]string)
	root := abs
	if !fi.IsDir() {
		if fi.Size() > maxFileBytes {
			return nil, fmt.Errorf("file %q exceeds %d bytes limit", target, maxFileBytes)
		}
		b, err := os.ReadFile(abs)
		if err != nil {
			return nil, err
		}
		root = filepath.Dir(abs)
		sources[filepath.ToSlash(filepath.Base(abs))] = string(b)
		return BuildFromSources(root, sources)
	}

	err = walkKernelSources(abs, func() bool { return len(sources) >= maxIndexedFiles }, func(p string) {
		rel, err := filepath.Rel(abs, p)
		if err != nil {
			return
		}
		if b, err := os.ReadFile(p); err == nil {
			sources[filepath.ToSlash(rel)] = string(b)
		}
	})
	if err != nil {
		return nil, err
	}
	return BuildFromSources(abs, sources)
}

// BuildFromSources constructs a Graph directly from an in-memory map of relPath -> source.
func BuildFromSources(root string, sources map[string]string) (*Graph, error) {
	files := make([]string, 0, len(sources))
	for f := range sources {
		files = append(files, filepath.ToSlash(f))
	}
	sort.Strings(files)

	g := &Graph{
		Root:           root,
		Files:          files,
		byName:         make(map[string][]int),
		fileLines:      make(map[string][]string, len(files)),
		fileSources:    make(map[string]string, len(files)),
		includesByFile: make(map[string][]IncludeEdge),
	}

	fileSet := make(map[string]bool, len(files))
	for _, f := range files {
		fileSet[f] = true
		norm := strings.ReplaceAll(sources[f], "\r\n", "\n")
		g.fileSources[f] = norm
		g.fileLines[f] = strings.Split(norm, "\n")
	}

	for _, f := range files {
		src := g.fileSources[f]
		lines := g.fileLines[f]

		prot, edit := scanMarkerRanges(f, lines)
		g.protectedRanges = append(g.protectedRanges, prot...)

		ext := strings.ToLower(filepath.Ext(f))
		var syms []Symbol
		var incs []IncludeEdge
		if ext == ".py" {
			syms, incs = parsePython(f, lines, fileSet)
		} else {
			syms, incs = parseCLike(f, src, lines, fileSet)
		}

		// Assign deterministic IDs and protected/editable flags.
		seenInFile := make(map[string]int)
		for i := range syms {
			s := &syms[i]
			seenInFile[s.Name]++
			if seenInFile[s.Name] > 1 {
				s.ID = fmt.Sprintf("%s:%s#L%d", f, s.Name, s.StartLine)
			} else {
				s.ID = fmt.Sprintf("%s:%s", f, s.Name)
			}
			s.Protected = overlapsAny(s.StartLine, s.EndLine, prot)
			if len(edit) > 0 {
				s.Editable = !s.Protected && overlapsAny(s.StartLine, s.EndLine, edit)
			} else {
				s.Editable = !s.Protected
			}
			idx := len(g.Symbols)
			g.Symbols = append(g.Symbols, *s)
			g.byName[s.Name] = append(g.byName[s.Name], idx)
		}
		// Keep first as file:Name so stable IDs remain readable; later duplicates carry #L<line>.
		g.Includes = append(g.Includes, incs...)
		g.includesByFile[f] = incs
	}

	g.resolveCalls()
	return g, nil
}

func scanMarkerRanges(file string, lines []string) (prot []LineRange, edit []LineRange) {
	protStart := 0
	editStart := 0
	for i, line := range lines {
		ln := i + 1
		if strings.Contains(line, "KARSI-PROTECTED-BEGIN") {
			if protStart == 0 {
				protStart = ln
			}
		} else if strings.Contains(line, "KARSI-PROTECTED-END") && protStart > 0 {
			prot = append(prot, LineRange{File: file, StartLine: protStart, EndLine: ln})
			protStart = 0
		}
		if strings.Contains(line, "KARSI-EDITABLE-BEGIN") {
			if editStart == 0 {
				editStart = ln
			}
		} else if strings.Contains(line, "KARSI-EDITABLE-END") && editStart > 0 {
			edit = append(edit, LineRange{File: file, StartLine: editStart, EndLine: ln})
			editStart = 0
		}
	}
	if protStart > 0 {
		prot = append(prot, LineRange{File: file, StartLine: protStart, EndLine: len(lines)})
	}
	if editStart > 0 {
		edit = append(edit, LineRange{File: file, StartLine: editStart, EndLine: len(lines)})
	}
	return prot, edit
}

func overlapsAny(start, end int, ranges []LineRange) bool {
	for _, r := range ranges {
		if start <= r.EndLine && end >= r.StartLine {
			return true
		}
	}
	return false
}

// stripCLikeCommentsAndStrings replaces comments and string/char literals with spaces
// while preserving exact newline positions so line numbers match the original source.
func stripCLikeCommentsAndStrings(src string) string {
	b := []byte(src)
	out := make([]byte, len(b))
	i := 0
	n := len(b)
	for i < n {
		// Line comment.
		if b[i] == '/' && i+1 < n && b[i+1] == '/' {
			for i < n && b[i] != '\n' {
				out[i] = ' '
				i++
			}
			continue
		}
		// Block comment.
		if b[i] == '/' && i+1 < n && b[i+1] == '*' {
			out[i] = ' '
			out[i+1] = ' '
			i += 2
			for i < n {
				if b[i] == '*' && i+1 < n && b[i+1] == '/' {
					out[i] = ' '
					out[i+1] = ' '
					i += 2
					break
				}
				if b[i] == '\n' {
					out[i] = '\n'
				} else {
					out[i] = ' '
				}
				i++
			}
			continue
		}
		// C++ raw string literal: R"delim(...)delim"
		if b[i] == 'R' && i+1 < n && b[i+1] == '"' {
			delimEnd := -1
			for j := i + 2; j < n && j < i+20; j++ {
				if b[j] == '(' {
					delimEnd = j
					break
				}
				if b[j] == '\n' || b[j] == ' ' || b[j] == ')' {
					break
				}
			}
			if delimEnd >= 0 {
				closeSeq := ")" + string(b[i+2:delimEnd]) + "\""
				for k := i; k <= delimEnd; k++ {
					out[k] = ' '
				}
				i = delimEnd + 1
				for i < n {
					if strings.HasPrefix(string(b[i:]), closeSeq) {
						for k := 0; k < len(closeSeq); k++ {
							out[i+k] = ' '
						}
						i += len(closeSeq)
						break
					}
					if b[i] == '\n' {
						out[i] = '\n'
					} else {
						out[i] = ' '
					}
					i++
				}
				continue
			}
		}
		// Number: a ' in it separates digits (1'024) and opens no literal.
		if b[i] >= '0' && b[i] <= '9' && (i == 0 || !isWordByte(b[i-1])) {
			for i < n && (isWordByte(b[i]) || b[i] == '\'' && i+1 < n && isWordByte(b[i+1])) {
				out[i] = b[i]
				i++
			}
			continue
		}
		// String or char literal. It ends with its line, so the apostrophe of a word (#error don't) hides no code below.
		if b[i] == '"' || b[i] == '\'' {
			q := b[i]
			out[i] = ' '
			i++
			for i < n {
				if b[i] == '\\' && i+1 < n {
					out[i] = ' '
					if b[i+1] == '\n' {
						out[i+1] = '\n'
					} else {
						out[i+1] = ' '
					}
					i += 2
					continue
				}
				if b[i] == '\n' {
					break
				}
				out[i] = ' '
				i++
				if b[i-1] == q {
					break
				}
			}
			continue
		}
		out[i] = b[i]
		i++
	}
	return string(out)
}

func isWordByte(c byte) bool {
	return c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z'
}

// blankDirectives leaves only the keyword of each preprocessor directive, because the braces of a macro body open no
// block of the file.
func blankDirectives(cleanLines []string) {
	for i := 0; i < len(cleanLines); i++ {
		kw := directiveOf(cleanLines[i])
		if kw == "" {
			continue
		}
		for strings.HasSuffix(strings.TrimRight(cleanLines[i], " \t\r"), "\\") && i+1 < len(cleanLines) {
			cleanLines[i] = ""
			i++
		}
		cleanLines[i] = "#" + kw
	}
}

var cDirectiveRe = regexp.MustCompile(`^\s*#\s*([a-z]*)`)

// directiveOf returns the keyword of a preprocessor line, and "#" for one that has none.
func directiveOf(line string) string {
	m := cDirectiveRe.FindStringSubmatch(line)
	if m == nil {
		return ""
	}
	return cmp.Or(m[1], "#")
}

// branchDepths holds the brace depth at each open #if. Only one branch of an #if is compiled, so each of them starts
// at that depth and their braces do not add up.
type branchDepths []int

// after returns the depth after the directive kw.
func (b *branchDepths) after(kw string, depth int) int {
	open := len(*b)
	switch {
	case strings.HasPrefix(kw, "if"):
		*b = append(*b, depth)
	case open > 0 && strings.HasPrefix(kw, "el"):
		return (*b)[open-1]
	case open > 0 && kw == "endif":
		*b = (*b)[:open-1]
	}
	return depth
}

// endOfBranches returns the line of the #endif that closes the #if around line i.
func endOfBranches(cleanLines []string, i int) int {
	for open := 1; open > 0 && i+1 < len(cleanLines); {
		i++
		switch kw := directiveOf(cleanLines[i]); {
		case strings.HasPrefix(kw, "if"):
			open++
		case kw == "endif":
			open--
		}
	}
	return i
}

func resolveCLikeInclude(fromFile, target string, fileSet map[string]bool) string {
	dir := path.Dir(fromFile)
	cand := path.Clean(path.Join(dir, target))
	if fileSet[cand] {
		return cand
	}
	cleanTarget := path.Clean(target)
	if fileSet[cleanTarget] {
		return cleanTarget
	}
	for f := range fileSet {
		if strings.HasSuffix(f, "/"+cleanTarget) || f == cleanTarget {
			return f
		}
	}
	return ""
}

func compactSig(s string) string {
	flat := strings.Join(strings.Fields(s), " ")
	if len(flat) > 180 {
		return verify.ClipHead(flat, 177) + "..."
	}
	return flat
}

func parseCLike(file, src string, lines []string, fileSet map[string]bool) ([]Symbol, []IncludeEdge) {
	cleaned := stripCLikeCommentsAndStrings(src)
	cleanLines := strings.Split(cleaned, "\n")
	blankDirectives(cleanLines)

	var syms []Symbol
	var incs []IncludeEdge

	// Extract #include edges and #define macros from original lines.
	for i, line := range lines {
		ln := i + 1
		if m := cIncludeRe.FindStringSubmatch(line); m != nil {
			target := m[1]
			incs = append(incs, IncludeEdge{
				FromFile:     file,
				Target:       target,
				ResolvedFile: resolveCLikeInclude(file, target, fileSet),
				Line:         ln,
			})
			continue
		}
		if m := cDefineRe.FindStringSubmatch(line); m != nil {
			name := m[1]
			params := m[2]
			val := strings.TrimSpace(m[3])
			if val == "" && params == "" {
				// Skip pure header-guard macros like #define FOO_INCLUDED.
				continue
			}
			endLn := ln
			for endLn < len(lines) && strings.HasSuffix(strings.TrimRight(lines[endLn-1], " \t"), "\\") {
				endLn++
			}
			syms = append(syms, Symbol{
				Name:      name,
				Kind:      "macro",
				File:      file,
				StartLine: ln,
				EndLine:   endLn,
				Signature: compactSig(strings.TrimSpace(line)),
			})
		}
	}

	// Track brace depth and namespace nesting so we only scan top-level / namespace-level definitions.
	braceDepth := 0
	nsDepths := make(map[int]bool)
	var branches branchDepths

	isTopScope := func(depth int) bool {
		if depth == 0 {
			return true
		}
		for d := 1; d <= depth; d++ {
			if !nsDepths[d] {
				return false
			}
		}
		return true
	}

	for i := 0; i < len(cleanLines); i++ {
		trimmed := strings.TrimSpace(cleanLines[i])
		if kw := directiveOf(trimmed); kw != "" || trimmed == "" {
			d := branches.after(kw, braceDepth)
			for ; braceDepth > d; braceDepth-- {
				delete(nsDepths, braceDepth)
			}
			braceDepth = d
			continue
		}

		if isTopScope(braceDepth) {
			// Enter namespace blocks without skipping their contents.
			if strings.HasPrefix(trimmed, "namespace ") || trimmed == "namespace{" || trimmed == "namespace" {
				if strings.Contains(trimmed, "{") {
					braceDepth++
					nsDepths[braceDepth] = true
					// Update remaining braces on same line (rare).
					opens := strings.Count(trimmed, "{")
					closes := strings.Count(trimmed, "}")
					for k := 1; k < opens; k++ {
						braceDepth++
						nsDepths[braceDepth] = true
					}
					for k := 0; k < closes; k++ {
						delete(nsDepths, braceDepth)
						if braceDepth > 0 {
							braceDepth--
						}
					}
					continue
				}
			}

			// Detect struct/class/union definitions with brace body.
			if m := cTypeRe.FindStringSubmatch(trimmed); m != nil && !strings.Contains(trimmed, ";") && strings.Contains(trimmed, "{") {
				endLine, ok := findMatchingBraceLine(cleanLines, i)
				if ok {
					sig := compactSig(strings.TrimSpace(lines[i]))
					syms = append(syms, Symbol{
						Name:      m[1],
						Kind:      "class",
						File:      file,
						StartLine: i + 1,
						EndLine:   endLine + 1,
						Signature: sig,
					})
					i = endLine
					continue
				}
			}

			// Detect function/kernel definitions (supporting leading template<...> and multiline signatures).
			if name, sigStart, openBraceLine, sigText, kind, ok := tryParseCLikeFunc(lines, cleanLines, i); ok {
				endLine, bok := findMatchingBraceLine(cleanLines, openBraceLine)
				if bok {
					// Include contiguous template<...> line immediately above if not already covered.
					if sigStart > 0 && strings.HasPrefix(strings.TrimSpace(cleanLines[sigStart-1]), "template") && !strings.Contains(cleanLines[sigStart-1], ";") {
						sigStart--
					}
					syms = append(syms, Symbol{
						Name:      name,
						Kind:      kind,
						File:      file,
						StartLine: sigStart + 1,
						EndLine:   endLine + 1,
						Signature: compactSig(sigText),
					})
					i = endLine
					continue
				}
			}
		}

		for _, ch := range cleanLines[i] {
			if ch == '{' {
				braceDepth++
			} else if ch == '}' {
				delete(nsDepths, braceDepth)
				if braceDepth > 0 {
					braceDepth--
				}
			}
		}
	}

	sortByLine(syms)
	return syms, incs
}

func sortByLine(syms []Symbol) {
	slices.SortStableFunc(syms, func(a, b Symbol) int {
		return cmp.Or(cmp.Compare(a.StartLine, b.StartLine), cmp.Compare(a.Name, b.Name))
	})
}

func findMatchingBraceLine(cleanLines []string, startLine int) (int, bool) {
	depth := 0
	seenOpen := false
	var branches branchDepths
	for i := startLine; i < len(cleanLines); i++ {
		if kw := directiveOf(cleanLines[i]); kw != "" {
			if strings.HasPrefix(kw, "el") && len(branches) == 0 {
				i = endOfBranches(cleanLines, i) // the block began in this #if, so the other branches are no part of it
			}
			depth = branches.after(kw, depth)
			continue
		}
		for _, ch := range cleanLines[i] {
			if ch == '{' {
				depth++
				seenOpen = true
			} else if ch == '}' {
				depth--
				if seenOpen && depth == 0 {
					return i, true
				}
			}
		}
	}
	return 0, false
}

func tryParseCLikeFunc(origLines, cleanLines []string, lineIdx int) (name string, startLine int, openLine int, sig string, kind string, ok bool) {
	trimmed := strings.TrimSpace(cleanLines[lineIdx])
	if trimmed == "" || strings.HasPrefix(trimmed, "}") || strings.HasPrefix(trimmed, "typedef ") || strings.HasPrefix(trimmed, "using ") {
		return "", 0, 0, "", "", false
	}
	// Quick reject for lines that cannot start a function header.
	if strings.HasPrefix(trimmed, "return ") || strings.HasPrefix(trimmed, "extern \"C\" {") {
		return "", 0, 0, "", "", false
	}
	if strings.Contains(trimmed, "=") && !strings.Contains(trimmed, "(") {
		return "", 0, 0, "", "", false
	}

	// Accumulate up to 12 lines to reach the opening '{' of a function definition.
	maxLook := lineIdx + 12
	if maxLook > len(cleanLines) {
		maxLook = len(cleanLines)
	}
	var cleanBuf strings.Builder
	var origBuf strings.Builder
	openIdx := -1
	parenDepth := 0
	seenParen := false
	for j := lineIdx; j < maxLook; j++ {
		cl := cleanLines[j]
		if strings.HasPrefix(strings.TrimSpace(origLines[j]), "#") {
			break
		}
		if j > lineIdx {
			cleanBuf.WriteByte(' ')
			origBuf.WriteByte(' ')
		}
		for _, ch := range cl {
			switch ch {
			case '(':
				parenDepth++
				seenParen = true
			case ')':
				if parenDepth > 0 {
					parenDepth--
				}
			case ';':
				if parenDepth == 0 {
					return "", 0, 0, "", "", false
				}
			case '{':
				if parenDepth == 0 && seenParen {
					openIdx = j
				}
			}
			cleanBuf.WriteRune(ch)
			if openIdx >= 0 {
				break
			}
		}
		origLine := strings.TrimSpace(origLines[j])
		if openIdx >= 0 {
			if pos := strings.IndexByte(origLine, '{'); pos >= 0 {
				origLine = strings.TrimSpace(origLine[:pos])
			}
		}
		origBuf.WriteString(origLine)
		if openIdx >= 0 {
			break
		}
	}
	if openIdx < 0 {
		return "", 0, 0, "", "", false
	}

	header := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(cleanBuf.String()), "{"))
	// Avoid misclassifying lambdas or assignments like `auto fn = [](...){}`.
	if strings.Contains(header, "=") && !strings.Contains(header[:strings.IndexByte(header, '(')], "operator") {
		return "", 0, 0, "", "", false
	}
	// Avoid namespace/struct/class/enum headers.
	if m := cTypeRe.FindStringSubmatch(header); m != nil && !strings.Contains(header[:strings.IndexByte(header, '(')], " ") {
		return "", 0, 0, "", "", false
	}
	openParen := findFuncNameParen(header)
	if openParen <= 0 {
		return "", 0, 0, "", "", false
	}
	beforeParen := strings.TrimSpace(header[:openParen])
	if beforeParen == "" {
		return "", 0, 0, "", "", false
	}
	// Extract the last identifier (after optional ::).
	matches := cIdentRe.FindAllString(beforeParen, -1)
	if len(matches) == 0 {
		return "", 0, 0, "", "", false
	}
	fnName := matches[len(matches)-1]
	if cControlKeywords[fnName] {
		return "", 0, 0, "", "", false
	}
	// Must have at least a return type or qualifier before the function name.
	if len(matches) < 2 {
		return "", 0, 0, "", "", false
	}
	if strings.Contains(header, "struct "+fnName) || strings.Contains(header, "class "+fnName) {
		return "", 0, 0, "", "", false
	}

	origSig := strings.TrimSpace(origBuf.String())
	k := "func"
	switch {
	case strings.Contains(origSig, "__global__"):
		k = "kernel"
	case strings.Contains(origSig, "__device__") || strings.Contains(origSig, "MCTLASS_DEVICE"):
		k = "device_fn"
	}
	return fnName, lineIdx, openIdx, origSig, k, true
}

// findFuncNameParen finds the '(' starting the parameter list (ignoring trailing noexcept(...)/alignas(...) or template args).
func findFuncNameParen(header string) int {
	// Walk backwards from the end matching the parameter list ')'.
	i := len(header) - 1
	for i >= 0 && (header[i] == ' ' || header[i] == '\t') {
		i--
	}
	// Strip trailing qualifiers (const, noexcept, override, final, __restrict__).
	for {
		trimmed := strings.TrimSpace(header[:i+1])
		stripped := false
		for _, q := range []string{"const", "noexcept", "override", "final", "volatile"} {
			if strings.HasSuffix(trimmed, q) {
				prevIdx := len(trimmed) - len(q) - 1
				if prevIdx < 0 || !isIdentChar(trimmed[prevIdx]) {
					i = prevIdx
					for i >= 0 && (header[i] == ' ' || header[i] == '\t') {
						i--
					}
					stripped = true
					break
				}
			}
		}
		if !stripped {
			break
		}
	}
	if i < 0 || header[i] != ')' {
		return -1
	}
	depth := 0
	for j := i; j >= 0; j-- {
		if header[j] == ')' {
			depth++
		} else if header[j] == '(' {
			depth--
			if depth == 0 {
				return j
			}
		}
	}
	return -1
}

func isIdentChar(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_'
}

func resolvePythonImport(fromFile, mod string, fileSet map[string]bool) string {
	dir := path.Dir(fromFile)
	dots := 0
	for strings.HasPrefix(mod, ".") {
		dots++
		mod = mod[1:]
	}
	base := dir
	for i := 1; i < dots; i++ {
		base = path.Dir(base)
	}
	rel := strings.ReplaceAll(mod, ".", "/")
	candidates := []string{}
	if rel != "" {
		if dots > 0 {
			candidates = append(candidates,
				path.Clean(path.Join(base, rel+".py")),
				path.Clean(path.Join(base, rel, "__init__.py")),
			)
		} else {
			candidates = append(candidates,
				path.Clean(rel+".py"),
				path.Clean(path.Join(rel, "__init__.py")),
				path.Clean(path.Join(dir, rel+".py")),
			)
		}
	}
	for _, c := range candidates {
		if fileSet[c] {
			return c
		}
	}
	return ""
}

func parsePython(file string, lines []string, fileSet map[string]bool) ([]Symbol, []IncludeEdge) {
	var syms []Symbol
	var incs []IncludeEdge

	// Precompute lines that begin inside a triple-quoted string so we never confuse
	// embedded C++/docstrings with Python def/class or indentation boundaries.
	inTriple := make([]bool, len(lines))
	activeQuote := ""
	for i, line := range lines {
		inTriple[i] = activeQuote != ""
		activeQuote = updateTripleQuoteState(line, activeQuote)
	}

	// Extract imports and large embedded C/CUDA source strings.
	for i := 0; i < len(lines); i++ {
		if inTriple[i] {
			continue
		}
		line := lines[i]
		ln := i + 1
		if m := pyFromImpRe.FindStringSubmatch(line); m != nil {
			target := m[1]
			incs = append(incs, IncludeEdge{
				FromFile:     file,
				Target:       target,
				ResolvedFile: resolvePythonImport(file, target, fileSet),
				Line:         ln,
			})
			continue
		}
		if m := pyImportRe.FindStringSubmatch(line); m != nil {
			for _, part := range strings.Split(m[1], ",") {
				target := strings.Fields(strings.TrimSpace(part))
				if len(target) == 0 {
					continue
				}
				incs = append(incs, IncludeEdge{
					FromFile:     file,
					Target:       target[0],
					ResolvedFile: resolvePythonImport(file, target[0], fileSet),
					Line:         ln,
				})
			}
			continue
		}
		if m := pyAssignRe.FindStringSubmatch(line); m != nil {
			name := m[1]
			q := m[2]
			endIdx := i
			if q == `"""` || q == `'''` {
				// Find matching closing triple quote.
				pos := strings.Index(line, q) + len(q)
				if !strings.Contains(line[pos:], q) {
					for j := i + 1; j < len(lines); j++ {
						if strings.Contains(lines[j], q) {
							endIdx = j
							break
						}
					}
				}
			}
			if endIdx-i >= 14 {
				block := strings.Join(lines[i:endIdx+1], "\n")
				if strings.Contains(block, "__global__") || strings.Contains(block, "__device__") || strings.Contains(block, "#include") {
					syms = append(syms, Symbol{
						Name:      name,
						Kind:      "embedded_src",
						File:      file,
						StartLine: i + 1,
						EndLine:   endIdx + 1,
						Signature: compactSig(strings.TrimSpace(line)),
					})
					i = endIdx
				}
			}
		}
	}

	// Extract decorators, defs, and classes.
	var decLines []string
	decStartLine := 0
	decParenDepth := 0
	decIndent := -1

	for i := 0; i < len(lines); i++ {
		if inTriple[i] {
			continue
		}
		line := lines[i]
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		indent := leadingIndent(line)

		if decParenDepth > 0 {
			decLines = append(decLines, trimmed)
			decParenDepth += pyParenDelta(line)
			if decParenDepth < 0 {
				decParenDepth = 0
			}
			continue
		}

		if strings.HasPrefix(trimmed, "@") {
			if len(decLines) == 0 || indent != decIndent {
				decLines = nil
				decStartLine = i + 1
				decIndent = indent
			}
			decLines = append(decLines, trimmed)
			decParenDepth = pyParenDelta(line)
			if decParenDepth < 0 {
				decParenDepth = 0
			}
			continue
		}

		if m := pyDefClassRe.FindStringSubmatch(line); m != nil {
			kindWord := m[2]
			name := m[3]
			startLn := i + 1
			var decs []string
			if len(decLines) > 0 && decIndent == indent {
				decs = append([]string(nil), decLines...)
				startLn = decStartLine
			}
			decLines = nil
			decIndent = -1

			endIdx := findPythonBlockEnd(lines, inTriple, i, indent)
			sig := compactSig(trimmed)
			if endSigIdx := findPythonHeaderEnd(lines, i); endSigIdx > i && endSigIdx <= i+6 {
				parts := make([]string, 0, endSigIdx-i+1)
				for k := i; k <= endSigIdx; k++ {
					parts = append(parts, strings.TrimSpace(lines[k]))
				}
				sig = compactSig(strings.Join(parts, " "))
			}

			kind := "func"
			if kindWord == "class" {
				kind = "class"
			} else if isKernelDecorator(decs) {
				kind = "kernel"
			}
			syms = append(syms, Symbol{
				Name:       name,
				Kind:       kind,
				File:       file,
				StartLine:  startLn,
				EndLine:    endIdx + 1,
				Signature:  sig,
				Decorators: decs,
			})
			continue
		}

		// Non-decorator, non-def line resets pending decorators.
		decLines = nil
		decIndent = -1
	}

	sortByLine(syms)
	return syms, incs
}

func isKernelDecorator(decs []string) bool {
	joined := strings.ToLower(strings.Join(decs, " "))
	for _, tok := range []string{
		"triton.jit", "gluon.jit", "triton.autotune", "triton.heuristics",
		"tilelang.jit", "t.prim_func", "cuda.jit", "helion.kernel",
	} {
		if strings.Contains(joined, tok) {
			return true
		}
	}
	for _, d := range decs {
		t := strings.ToLower(strings.TrimSpace(d))
		if t == "@jit" || strings.HasPrefix(t, "@jit(") {
			return true
		}
	}
	return false
}

func leadingIndent(line string) int {
	n := 0
	for _, r := range line {
		if r == ' ' {
			n++
		} else if r == '\t' {
			n += 4
		} else {
			break
		}
	}
	return n
}

func pyParenDelta(line string) int {
	delta := 0
	inStr := byte(0)
	for i := 0; i < len(line); i++ {
		ch := line[i]
		if inStr != 0 {
			if ch == '\\' {
				i++
				continue
			}
			if ch == inStr {
				inStr = 0
			}
			continue
		}
		if ch == '#' {
			break
		}
		if ch == '\'' || ch == '"' {
			inStr = ch
			continue
		}
		if ch == '(' || ch == '[' {
			delta++
		} else if ch == ')' || ch == ']' {
			delta--
		}
	}
	return delta
}

func updateTripleQuoteState(line, active string) string {
	i := 0
	n := len(line)
	for i < n {
		if active != "" {
			if line[i] == '\\' && i+1 < n {
				i += 2
				continue
			}
			if strings.HasPrefix(line[i:], active) {
				i += 3
				active = ""
				continue
			}
			i++
			continue
		}
		if line[i] == '#' {
			break
		}
		if strings.HasPrefix(line[i:], `"""`) {
			active = `"""`
			i += 3
			continue
		}
		if strings.HasPrefix(line[i:], `'''`) {
			active = `'''`
			i += 3
			continue
		}
		if line[i] == '"' || line[i] == '\'' {
			q := line[i]
			i++
			for i < n {
				if line[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if line[i] == q {
					i++
					break
				}
				i++
			}
			continue
		}
		i++
	}
	return active
}

func findPythonHeaderEnd(lines []string, startIdx int) int {
	depth := 0
	for i := startIdx; i < len(lines) && i < startIdx+8; i++ {
		depth += pyParenDelta(lines[i])
		trimmed := strings.TrimSpace(lines[i])
		if idx := strings.IndexByte(trimmed, '#'); idx >= 0 {
			trimmed = strings.TrimSpace(trimmed[:idx])
		}
		if depth <= 0 && strings.HasSuffix(trimmed, ":") {
			return i
		}
	}
	return startIdx
}

func findPythonBlockEnd(lines []string, inTriple []bool, startIdx, baseIndent int) int {
	endIdx := startIdx
	headerEnd := findPythonHeaderEnd(lines, startIdx)
	if headerEnd > endIdx {
		endIdx = headerEnd
	}
	for j := headerEnd + 1; j < len(lines); j++ {
		if inTriple[j] {
			endIdx = j
			continue
		}
		trimmed := strings.TrimSpace(lines[j])
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		ind := leadingIndent(lines[j])
		if ind <= baseIndent {
			break
		}
		endIdx = j
	}
	return endIdx
}
