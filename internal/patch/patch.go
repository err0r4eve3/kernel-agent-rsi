package patch

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// EditOp describes one surgical exact-or-trimmed replacement against a parent source file.
type EditOp struct {
	Search      string `json:"search"`
	Replace     string `json:"replace"`
	ExpectCount int    `json:"expect_count,omitempty"` // defaults to 1; fails closed if mismatch
}

// TextEditProposal is a structured tool-free plain-text edit proposal with optional header metadata
// (CASE / METHOD / HYPOTHESIS) followed by one or more SEARCH/REPLACE blocks.
type TextEditProposal struct {
	TargetCase string   `json:"case,omitempty"`
	Method     string   `json:"method,omitempty"`
	Hypothesis string   `json:"hypothesis,omitempty"`
	Edits      []EditOp `json:"edits"`
}

var thinkBlockRe = regexp.MustCompile(`(?s)<think>.*?</think>`)

// StripThinkBlocks removes reasoning traces wrapped in <think>...</think>.
func StripThinkBlocks(s string) string {
	return strings.TrimSpace(thinkBlockRe.ReplaceAllString(s, ""))
}

func stripOuterFence(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	if len(lines) >= 2 && strings.HasPrefix(strings.TrimSpace(lines[0]), "```") && strings.TrimSpace(lines[len(lines)-1]) == "```" {
		return strings.TrimSpace(strings.Join(lines[1:len(lines)-1], "\n"))
	}
	return strings.TrimSpace(s)
}

func isSearchMarker(trim string) bool {
	return strings.HasPrefix(trim, "<<<<<<<") && strings.Contains(strings.ToUpper(trim), "SEARCH")
}

func isReplaceEndMarker(trim string) bool {
	return strings.HasPrefix(trim, ">>>>>>>") && strings.Contains(strings.ToUpper(trim), "REPLACE")
}

// ParseTextEditProposal parses optional CASE/METHOD/HYPOTHESIS header lines followed by
// git-conflict-style SEARCH/REPLACE blocks emitted when tool-call JSON fails.
// It rejects nested delimiters, unterminated blocks, empty searches, and no-op replacements.
func ParseTextEditProposal(text string) (TextEditProposal, error) {
	clean := stripOuterFence(StripThinkBlocks(strings.ReplaceAll(text, "\r\n", "\n")))
	if clean == "" {
		return TextEditProposal{}, fmt.Errorf("empty text edit proposal")
	}
	lines := strings.Split(clean, "\n")
	var prop TextEditProposal
	i := 0
	for i < len(lines) {
		trim := strings.TrimSpace(lines[i])
		if trim == "" {
			i++
			continue
		}
		if isSearchMarker(trim) {
			break
		}
		switch {
		case strings.HasPrefix(trim, "CASE "):
			prop.TargetCase = strings.TrimSpace(strings.TrimPrefix(trim, "CASE "))
			i++
		case strings.HasPrefix(trim, "METHOD "):
			prop.Method = strings.TrimSpace(strings.TrimPrefix(trim, "METHOD "))
			i++
		case strings.HasPrefix(trim, "HYPOTHESIS "):
			prop.Hypothesis = strings.TrimSpace(strings.TrimPrefix(trim, "HYPOTHESIS "))
			i++
		default:
			i++
		}
	}
	inSearch := false
	inReplace := false
	var searchBuf, replaceBuf []string
	for ; i < len(lines); i++ {
		raw := lines[i]
		trim := strings.TrimSpace(raw)
		if !inSearch && !inReplace {
			if trim == "" {
				continue
			}
			if isSearchMarker(trim) {
				inSearch = true
				searchBuf = searchBuf[:0]
				replaceBuf = replaceBuf[:0]
				continue
			}
			return TextEditProposal{}, fmt.Errorf("unexpected content outside SEARCH/REPLACE block: %q", trim)
		}
		if inSearch {
			if trim == "=======" {
				inSearch = false
				inReplace = true
				continue
			}
			if isSearchMarker(trim) || isReplaceEndMarker(trim) {
				return TextEditProposal{}, fmt.Errorf("nested or malformed SEARCH/REPLACE delimiter: %q", trim)
			}
			searchBuf = append(searchBuf, raw)
			continue
		}
		if isReplaceEndMarker(trim) {
			inReplace = false
			s := strings.Join(searchBuf, "\n")
			r := strings.Join(replaceBuf, "\n")
			if s == "" {
				return TextEditProposal{}, fmt.Errorf("empty SEARCH block encountered")
			}
			if s == r {
				return TextEditProposal{}, fmt.Errorf("no-op SEARCH/REPLACE block (search equals replace)")
			}
			prop.Edits = append(prop.Edits, EditOp{Search: s, Replace: r, ExpectCount: 1})
			continue
		}
		if isSearchMarker(trim) || trim == "=======" {
			return TextEditProposal{}, fmt.Errorf("nested or malformed SEARCH/REPLACE delimiter: %q", trim)
		}
		replaceBuf = append(replaceBuf, raw)
	}
	if inSearch || inReplace {
		return TextEditProposal{}, fmt.Errorf("unterminated SEARCH/REPLACE block")
	}
	if len(prop.Edits) == 0 {
		return TextEditProposal{}, fmt.Errorf("no SEARCH/REPLACE blocks found")
	}
	return prop, nil
}

// ParseSearchReplaceBlocks parses git-conflict-style SEARCH/REPLACE blocks emitted by LLMs.
// Ignores surrounding prose and <think>...</think> blocks.
func ParseSearchReplaceBlocks(text string) ([]EditOp, error) {
	clean := StripThinkBlocks(text)
	lines := strings.Split(clean, "\n")
	var ops []EditOp
	inSearch := false
	inReplace := false
	var searchBuf, replaceBuf []string
	for _, raw := range lines {
		trim := strings.TrimSpace(raw)
		if !inSearch && !inReplace && isSearchMarker(trim) {
			inSearch = true
			searchBuf = searchBuf[:0]
			replaceBuf = replaceBuf[:0]
			continue
		}
		if inSearch && trim == "=======" {
			inSearch = false
			inReplace = true
			continue
		}
		if inReplace && isReplaceEndMarker(trim) {
			inReplace = false
			s := strings.Join(searchBuf, "\n")
			r := strings.Join(replaceBuf, "\n")
			if s == "" {
				return nil, fmt.Errorf("empty SEARCH block encountered")
			}
			ops = append(ops, EditOp{Search: s, Replace: r, ExpectCount: 1})
			continue
		}
		if inSearch {
			searchBuf = append(searchBuf, raw)
		} else if inReplace {
			replaceBuf = append(replaceBuf, raw)
		}
	}
	if inSearch || inReplace {
		return nil, fmt.Errorf("unterminated SEARCH/REPLACE block")
	}
	if len(ops) == 0 {
		return nil, fmt.Errorf("no SEARCH/REPLACE blocks found")
	}
	return ops, nil
}

// ApplyEdits applies surgical edits sequentially, failing closed on missing or ambiguous targets.
func ApplyEdits(source string, edits []EditOp) (string, error) {
	cur := source
	for i, op := range edits {
		if op.Search == "" {
			return "", fmt.Errorf("edit[%d]: empty search text", i)
		}
		want := op.ExpectCount
		if want <= 0 {
			want = 1
		}
		count := strings.Count(cur, op.Search)
		if count == want {
			cur = strings.Replace(cur, op.Search, op.Replace, want)
			continue
		}
		if count > 0 {
			return "", fmt.Errorf("edit[%d]: ambiguous match (found %d, expected %d)", i, count, want)
		}
		// Fallback: unique whitespace-trimmed or collapsed-whitespace line-block match (only when want == 1).
		if want == 1 {
			next, matched := replaceTrimmedBlock(cur, op.Search, op.Replace)
			if matched == 1 {
				cur = next
				continue
			}
			if matched > 1 {
				return "", fmt.Errorf("edit[%d]: ambiguous trimmed-block match (%d hits)", i, matched)
			}
			next, matched = replaceCollapsedWSBlock(cur, op.Search, op.Replace)
			if matched == 1 {
				cur = next
				continue
			}
			if matched > 1 {
				return "", fmt.Errorf("edit[%d]: ambiguous collapsed-ws match (%d hits)", i, matched)
			}
		}
		return "", fmt.Errorf("edit[%d]: search target not found", i)
	}
	return cur, nil
}

func replaceCollapsedWSBlock(source, search, replace string) (string, int) {
	srcLines := strings.Split(source, "\n")
	patLines := strings.Split(search, "\n")
	if len(patLines) == 0 || len(patLines) > len(srcLines) {
		return source, 0
	}
	norm := func(s string) string {
		return strings.Join(strings.Fields(s), " ")
	}
	normPat := make([]string, len(patLines))
	for i, l := range patLines {
		normPat[i] = norm(l)
	}
	hitIdx := -1
	hits := 0
	for i := 0; i <= len(srcLines)-len(patLines); i++ {
		ok := true
		for j := 0; j < len(patLines); j++ {
			if norm(srcLines[i+j]) != normPat[j] {
				ok = false
				break
			}
		}
		if ok {
			hits++
			hitIdx = i
			if hits > 1 {
				return source, hits
			}
		}
	}
	if hits != 1 {
		return source, hits
	}
	repLines := strings.Split(replace, "\n")
	out := make([]string, 0, len(srcLines)-len(patLines)+len(repLines))
	out = append(out, srcLines[:hitIdx]...)
	out = append(out, repLines...)
	out = append(out, srcLines[hitIdx+len(patLines):]...)
	return strings.Join(out, "\n"), 1
}

func replaceTrimmedBlock(source, search, replace string) (string, int) {
	srcLines := strings.Split(source, "\n")
	patLines := strings.Split(search, "\n")
	if len(patLines) == 0 || len(patLines) > len(srcLines) {
		return source, 0
	}
	trimPat := make([]string, len(patLines))
	for i, l := range patLines {
		trimPat[i] = strings.TrimSpace(l)
	}
	hitIdx := -1
	hits := 0
	for i := 0; i <= len(srcLines)-len(patLines); i++ {
		ok := true
		for j := 0; j < len(patLines); j++ {
			if strings.TrimSpace(srcLines[i+j]) != trimPat[j] {
				ok = false
				break
			}
		}
		if ok {
			hits++
			hitIdx = i
			if hits > 1 {
				return source, hits
			}
		}
	}
	if hits != 1 {
		return source, hits
	}
	repLines := strings.Split(replace, "\n")
	out := make([]string, 0, len(srcLines)-len(patLines)+len(repLines))
	out = append(out, srcLines[:hitIdx]...)
	out = append(out, repLines...)
	out = append(out, srcLines[hitIdx+len(patLines):]...)
	return strings.Join(out, "\n"), 1
}

// ApplyParamOverrides applies deterministic knob substitutions supporting:
//   - template placeholders `{{KEY}}`
//   - C/C++/CUDA macros `#define KEY <val>`
//   - C++ `constexpr <type> KEY = <val>;`
//   - inline markers `/* KARSI_PARAM:KEY */ <val>`
func ApplyParamOverrides(source string, overrides map[string]string) (string, int, error) {
	if len(overrides) == 0 {
		return source, 0, nil
	}
	keys := make([]string, 0, len(overrides))
	for k := range overrides {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	cur := source
	totalReplaced := 0
	for _, k := range keys {
		v := overrides[k]
		if !isSafeIdent(k) {
			return "", totalReplaced, fmt.Errorf("invalid parameter identifier %q", k)
		}
		if strings.ContainsAny(v, "\r\n") {
			return "", totalReplaced, fmt.Errorf("parameter %q value must not contain newlines", k)
		}
		replaced := 0

		placeholder := "{{" + k + "}}"
		if c := strings.Count(cur, placeholder); c > 0 {
			cur = strings.ReplaceAll(cur, placeholder, v)
			replaced += c
		}

		qk := regexp.QuoteMeta(k)
		reMarker := regexp.MustCompile(`(/\*\s*KARSI_PARAM:` + qk + `\s*\*/\s*)([A-Za-z0-9_.+-]+)`)
		if reMarker.MatchString(cur) {
			cur = reMarker.ReplaceAllStringFunc(cur, func(m string) string {
				replaced++
				sub := reMarker.FindStringSubmatch(m)
				return sub[1] + v
			})
		}

		reDefine := regexp.MustCompile(`(?m)^([ \t]*#[ \t]*define[ \t]+` + qk + `[ \t]+)([^\r\n]*?)(\r?)$`)
		if replaced == 0 && reDefine.MatchString(cur) {
			cur = reDefine.ReplaceAllStringFunc(cur, func(m string) string {
				replaced++
				sub := reDefine.FindStringSubmatch(m)
				_, trailWS, comment := splitDefineValueAndComment(sub[2])
				return sub[1] + v + trailWS + comment + sub[3]
			})
		}

		reConstexpr := regexp.MustCompile(`(?m)^([ \t]*(?:static[ \t]+)?(?:constexpr|const)[ \t]+[A-Za-z0-9_:<>\s\*&]+[ \t]+` + qk + `[ \t]*=[ \t]*)([^;\r\n]+)(;)`)
		if replaced == 0 && reConstexpr.MatchString(cur) {
			cur = reConstexpr.ReplaceAllStringFunc(cur, func(m string) string {
				replaced++
				sub := reConstexpr.FindStringSubmatch(m)
				return sub[1] + v + sub[3]
			})
		}

		// Python/Triton inline marker: `BLOCK_TOK = 16  # KARSI_PARAM:BLOCK_TOK` or `# KARSI_PARAM:KEY <val>`.
		rePyMarkerAssign := regexp.MustCompile(`(?m)^([ \t]*` + qk + `[ \t]*(?::[ \t]*[A-Za-z_][A-Za-z0-9_.\[\] \t|]*[ \t]*)?=[ \t]*)([0-9][A-Za-z0-9_.+-]*|True|False)([ \t]*#[ \t]*KARSI_PARAM:` + qk + `\b[^\r\n]*)(\r?)$`)
		if replaced == 0 && rePyMarkerAssign.MatchString(cur) {
			cur = rePyMarkerAssign.ReplaceAllStringFunc(cur, func(m string) string {
				replaced++
				sub := rePyMarkerAssign.FindStringSubmatch(m)
				return sub[1] + v + sub[3] + sub[4]
			})
		}
		rePyMarker := regexp.MustCompile(`(#[ \t]*KARSI_PARAM:` + qk + `[ \t]+)([A-Za-z0-9_.+-]+)`)
		if replaced == 0 && rePyMarker.MatchString(cur) {
			cur = rePyMarker.ReplaceAllStringFunc(cur, func(m string) string {
				replaced++
				sub := rePyMarker.FindStringSubmatch(m)
				return sub[1] + v
			})
		}

		// Python/Triton constant assignment: `BLOCK_TOK = 32` or `BLOCK_TOK: int = 32` (with optional trailing comment).
		rePyAssign := regexp.MustCompile(`(?m)^([ \t]*` + qk + `[ \t]*(?::[ \t]*[A-Za-z_][A-Za-z0-9_.\[\] \t|]*[ \t]*)?=[ \t]*)([0-9][A-Za-z0-9_.+-]*|True|False)([ \t]*(?:#[^\r\n]*)?)(\r?)$`)
		if replaced == 0 && rePyAssign.MatchString(cur) {
			cur = rePyAssign.ReplaceAllStringFunc(cur, func(m string) string {
				replaced++
				sub := rePyAssign.FindStringSubmatch(m)
				return sub[1] + v + sub[3] + sub[4]
			})
		}

		// Python/Triton keyword argument: `num_warps=4,` or `num_stages=2)`.
		rePyKwarg := regexp.MustCompile(`(?m)(\b` + qk + `[ \t]*=[ \t]*)([0-9][A-Za-z0-9_.+-]*|True|False)([ \t]*[,)])`)
		if replaced == 0 && rePyKwarg.MatchString(cur) {
			cur = rePyKwarg.ReplaceAllStringFunc(cur, func(m string) string {
				replaced++
				sub := rePyKwarg.FindStringSubmatch(m)
				return sub[1] + v + sub[3]
			})
		}

		if replaced == 0 {
			return "", totalReplaced, fmt.Errorf("parameter %q not found in source", k)
		}
		totalReplaced += replaced
	}
	return cur, totalReplaced, nil
}

func isSafeIdent(s string) bool {
	if s == "" {
		return false
	}
	for i, r := range s {
		if i == 0 && r >= '0' && r <= '9' {
			return false
		}
		if !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_') {
			return false
		}
	}
	return true
}

func splitDefineValueAndComment(rest string) (val, trailWS, comment string) {
	inQuote := byte(0)
	for i := 0; i < len(rest); i++ {
		c := rest[i]
		if inQuote != 0 {
			if c == '\\' && i+1 < len(rest) {
				i++
				continue
			}
			if c == inQuote {
				inQuote = 0
			}
			continue
		}
		if c == '"' || c == '\'' {
			inQuote = c
			continue
		}
		if c == '/' && i+1 < len(rest) && (rest[i+1] == '/' || rest[i+1] == '*') {
			before := rest[:i]
			trimmed := strings.TrimRight(before, " \t")
			return trimmed, before[len(trimmed):], rest[i:]
		}
	}
	trimmed := strings.TrimRight(rest, " \t")
	return trimmed, rest[len(trimmed):], ""
}

var (
	cInclude = regexp.MustCompile(`(?m)^[ \t]*#[ \t]*include[ \t]*[<"]`)
	// Whole statements only: prose in a C comment may start with "import the ..." or "from the ... import".
	pyStatement = regexp.MustCompile(`(?m)^[ \t]*(?:(?:async[ \t]+)?def[ \t]+\w+[ \t]*\(|@triton\.jit|@T\.prim_func|` +
		`from[ \t]+[\w.]+[ \t]+import[ \t]+[\w(*]|` +
		`import[ \t]+[\w.]+(?:[ \t]+as[ \t]+\w+)?(?:[ \t]*,[ \t]*[\w.]+(?:[ \t]+as[ \t]+\w+)?)*[ \t]*(?:#.*)?\r?$)`)
)

// IsPython reports whether source is Python, for example a Triton kernel, and not a C dialect.
func IsPython(source string) bool {
	return !cInclude.MatchString(source) && pyStatement.MatchString(source)
}

// CheckDelimiterBalance verifies balanced {}, (), and [] while skipping comments and string/char literals.
func CheckDelimiterBalance(source string) error {
	type frame struct {
		ch   byte
		line int
	}
	var stack []frame
	n := len(source)
	isPy := IsPython(source) // there // is floor division, not a comment
	line := 1
	inPreproc := false
	atLineStart := true
	for i := 0; i < n; i++ {
		c := source[i]
		if c == '\n' {
			if inPreproc && i > 0 {
				prev := source[i-1]
				if prev == '\r' && i > 1 {
					prev = source[i-2]
				}
				if prev != '\\' {
					inPreproc = false
				}
			}
			line++
			atLineStart = true
			continue
		}
		if atLineStart && (c == ' ' || c == '\t' || c == '\r') {
			continue
		}
		// Skip // line comments (C/CUDA/Go/Rust).
		if !isPy && c == '/' && i+1 < n && source[i+1] == '/' {
			for i < n && source[i] != '\n' {
				i++
			}
			if inPreproc && i > 0 {
				prev := source[i-1]
				if prev == '\r' && i > 1 {
					prev = source[i-2]
				}
				if prev != '\\' {
					inPreproc = false
				}
			}
			if i < n {
				line++
				atLineStart = true
			}
			continue
		}
		// Skip /* ... */ block comments and fail on unclosed block comment.
		if !isPy && c == '/' && i+1 < n && source[i+1] == '*' {
			openLine := line
			i += 2
			closed := false
			for i+1 < n {
				if source[i] == '*' && source[i+1] == '/' {
					i++
					closed = true
					break
				}
				if source[i] == '\n' {
					line++
				}
				i++
			}
			if !closed {
				return fmt.Errorf("unclosed block comment opened at line %d", openLine)
			}
			atLineStart = false
			continue
		}
		// Handle # directives vs Python # comments.
		if c == '#' {
			if atLineStart && !isPythonLineComment(source, i) {
				inPreproc = true
				atLineStart = false
				continue
			}
			if !inPreproc && isPythonLineComment(source, i) {
				for i < n && source[i] != '\n' {
					i++
				}
				if i < n {
					line++
					atLineStart = true
				}
				continue
			}
			atLineStart = false
			continue
		}
		atLineStart = false
		// Skip C++ raw string literals R"delim(...)delim".
		if c == 'R' && i+1 < n && source[i+1] == '"' {
			if endIdx, linesAdded, ok := skipCppRawString(source, i); ok {
				i = endIdx
				line += linesAdded
				continue
			}
		}
		// Skip Python triple-quoted strings ("""...""" / '''...''').
		if (c == '"' || c == '\'') && i+2 < n && source[i+1] == c && source[i+2] == c {
			q := c
			i += 3
			for i < n {
				if source[i] == '\\' && i+1 < n {
					if source[i+1] == '\n' {
						line++
					}
					i += 2
					continue
				}
				if source[i] == '\n' {
					line++
				}
				if i+2 < n && source[i] == q && source[i+1] == q && source[i+2] == q {
					i += 2
					break
				}
				i++
			}
			continue
		}
		// Skip string and char literals.
		if c == '"' || c == '\'' {
			quote := c
			i++
			for i < n {
				if source[i] == '\\' && i+1 < n {
					if source[i+1] == '\n' {
						line++
					}
					i += 2
					continue
				}
				if source[i] == '\n' {
					line++
				}
				if source[i] == quote {
					break
				}
				i++
			}
			continue
		}
		switch c {
		case '{', '(', '[':
			stack = append(stack, frame{ch: c, line: line})
		case '}', ')', ']':
			if len(stack) == 0 {
				return fmt.Errorf("unmatched closing '%c' at line %d", c, line)
			}
			top := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if !pairs(top.ch, c) {
				return fmt.Errorf("mismatched delimiter: '%c' (line %d) closed by '%c' (line %d)", top.ch, top.line, c, line)
			}
		}
	}
	if len(stack) > 0 {
		top := stack[len(stack)-1]
		return fmt.Errorf("unclosed '%c' opened at line %d", top.ch, top.line)
	}
	return nil
}

func skipCppRawString(source string, rIdx int) (endIdx int, linesAdded int, ok bool) {
	// Parse delimiter between R" and ( (max 16 chars, no whitespace/backslash/paren).
	n := len(source)
	start := rIdx + 2
	delimEnd := -1
	for j := start; j < n && j-start <= 16; j++ {
		ch := source[j]
		if ch == '(' {
			delimEnd = j
			break
		}
		if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\\' || ch == ')' {
			return 0, 0, false
		}
	}
	if delimEnd < 0 {
		return 0, 0, false
	}
	closeSeq := ")" + source[start:delimEnd] + `"`
	body := source[delimEnd+1:]
	if pos := strings.Index(body, closeSeq); pos >= 0 {
		consumed := body[:pos+len(closeSeq)]
		return delimEnd + pos + len(closeSeq), strings.Count(consumed, "\n"), true
	}
	return n - 1, strings.Count(body, "\n"), true
}

func isPythonLineComment(source string, idx int) bool {
	// Skip C/C++ token-pasting `##`.
	if idx+1 < len(source) && source[idx+1] == '#' {
		return false
	}
	if idx > 0 && source[idx-1] == '#' {
		return false
	}
	rest := strings.TrimLeft(source[idx+1:], " \t")
	cPreprocs := []string{"include", "define", "ifdef", "ifndef", "if ", "if(", "elif", "else", "endif", "pragma", "undef", "error", "warning", "line"}
	for _, kw := range cPreprocs {
		if strings.HasPrefix(rest, kw) {
			return false
		}
	}
	return true
}

func pairs(open, closeCh byte) bool {
	return (open == '{' && closeCh == '}') ||
		(open == '(' && closeCh == ')') ||
		(open == '[' && closeCh == ']')
}

// ApplyToFile reads controlPath, applies surgical edits and/or param overrides,
// validates delimiter balance, and atomically writes candidatePath without mutating controlPath.
func ApplyToFile(controlPath, candidatePath string, edits []EditOp, overrides map[string]string) error {
	raw, err := os.ReadFile(controlPath)
	if err != nil {
		return err
	}
	next := string(raw)
	if len(edits) > 0 {
		next, err = ApplyEdits(next, edits)
		if err != nil {
			return err
		}
	}
	if len(overrides) > 0 {
		next, _, err = ApplyParamOverrides(next, overrides)
		if err != nil {
			return err
		}
	}
	ext := strings.ToLower(filepath.Ext(candidatePath))
	if ext != ".json" && ext != ".md" && ext != ".txt" {
		if err := CheckDelimiterBalance(next); err != nil {
			return fmt.Errorf("syntax balance check failed: %w", err)
		}
	}
	if err := os.MkdirAll(filepath.Dir(candidatePath), 0o755); err != nil {
		return err
	}
	tmpFile, err := os.CreateTemp(filepath.Dir(candidatePath), ".karsi-patch-*")
	if err != nil {
		return err
	}
	tmp := tmpFile.Name()
	if _, err := tmpFile.WriteString(next); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Chmod(tmp, 0o644); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, candidatePath); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}
