package patch

import (
	"fmt"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	markerProtectedBegin = "KARSI-PROTECTED-BEGIN"
	markerProtectedEnd   = "KARSI-PROTECTED-END"
	markerEditableBegin  = "KARSI-EDITABLE-BEGIN"
	markerEditableEnd    = "KARSI-EDITABLE-END"
)

// AutofixAction records one deterministic, zero-LLM mechanical repair.
type AutofixAction struct {
	Rule   string `json:"rule"`
	Line   int    `json:"line"`
	Before string `json:"before"`
	After  string `json:"after"`
	Reason string `json:"reason"`
}

// AutofixOptions controls mechanical pre-repair before errors reach an LLM.
type AutofixOptions struct {
	FilePath          string `json:"file_path,omitempty"`
	Diagnostic        string `json:"diagnostic,omitempty"`
	TargetWarpSize    int    `json:"target_warp_size,omitempty"`
	EnsureHeaderGuard bool   `json:"ensure_header_guard,omitempty"`
}

// AutofixResult contains the repaired source and structured audit actions.
type AutofixResult struct {
	Source  string          `json:"-"`
	Changed bool            `json:"changed"`
	Actions []AutofixAction `json:"actions,omitempty"`
}

type byteSpan struct {
	start int
	end   int
}

func splitSourceLines(source string) (lines []string, hasTrailingNL bool) {
	if source == "" {
		return nil, false
	}
	norm := strings.ReplaceAll(source, "\r\n", "\n")
	hasTrailingNL = strings.HasSuffix(norm, "\n")
	if hasTrailingNL {
		norm = norm[:len(norm)-1]
	}
	return strings.Split(norm, "\n"), hasTrailingNL
}

func findProtectedMarkerSpans(src, begin, end string) []byteSpan {
	var out []byteSpan
	off := 0
	for {
		i := strings.Index(src[off:], begin)
		if i < 0 {
			return out
		}
		s := off + i
		// Extend backward to start of marker line when marker is on a comment line.
		lineStart := strings.LastIndexByte(src[:s], '\n') + 1
		j := strings.Index(src[s:], end)
		if j < 0 {
			out = append(out, byteSpan{lineStart, len(src)})
			return out
		}
		e := s + j + len(end)
		if nl := strings.IndexByte(src[e:], '\n'); nl >= 0 {
			e += nl + 1
		} else {
			e = len(src)
		}
		out = append(out, byteSpan{lineStart, e})
		off = e
	}
}

func protectedBlocksEqual(before, after string) bool {
	bp := findProtectedMarkerSpans(before, markerProtectedBegin, markerProtectedEnd)
	ap := findProtectedMarkerSpans(after, markerProtectedBegin, markerProtectedEnd)
	if len(bp) != len(ap) {
		return false
	}
	for i := range bp {
		if before[bp[i].start:bp[i].end] != after[ap[i].start:ap[i].end] {
			return false
		}
	}
	return true
}

func lineIsProtected(lines []string, lineIdx int) bool {
	inProt := false
	for i := 0; i <= lineIdx && i < len(lines); i++ {
		if strings.Contains(lines[i], markerProtectedBegin) {
			inProt = true
		}
		if i == lineIdx && inProt {
			return true
		}
		if strings.Contains(lines[i], markerProtectedEnd) {
			inProt = false
		}
	}
	return false
}

func hasEditableMarkers(src string) bool {
	return strings.Contains(src, markerEditableBegin) && strings.Contains(src, markerEditableEnd)
}

// AutoFix applies deterministic zero-LLM mechanical fixes (64-lane shuffle mask/width,
// Triton tl.constexpr annotations, Python indentation offsets, and missing headers/guards).
// KARSI-PROTECTED regions are never modified and verified byte-for-byte after every rule.
func AutoFix(source string, opts AutofixOptions) AutofixResult {
	res := AutofixResult{Source: source}
	if source == "" {
		return res
	}
	cur := source
	diag := opts.Diagnostic
	diagLower := strings.ToLower(diag)
	ext := strings.ToLower(filepath.Ext(opts.FilePath))
	isPython := isPythonSource(ext, cur)
	isCCuda := isCCudaSource(ext, cur)

	applyRule := func(next string, actions []AutofixAction) {
		if len(actions) == 0 || next == cur {
			return
		}
		// Hard invariant: never mutate any KARSI-PROTECTED block.
		if !protectedBlocksEqual(cur, next) {
			return
		}
		cur = next
		res.Actions = append(res.Actions, actions...)
	}

	if isCCuda {
		wantWarp64 := opts.TargetWarpSize == 64 ||
			strings.Contains(diagLower, "kp11") ||
			strings.Contains(diagLower, "kp12") ||
			strings.Contains(diagLower, "warp64") ||
			strings.Contains(diagLower, "64-lane")
		if wantWarp64 {
			next, acts := autofixWarp64Masks(cur)
			applyRule(next, acts)
			if strings.Contains(diagLower, "kp12") || strings.Contains(diagLower, "warp64-shuffle-width") || opts.TargetWarpSize == 64 {
				next, acts = autofixWarp64ShuffleOffset32(cur)
				applyRule(next, acts)
			}
		}
		next, acts := autofixMissingHeadersAndGuards(cur, opts, diag)
		applyRule(next, acts)
	}

	if isPython {
		next, acts := autofixPythonIndent(cur, diag)
		applyRule(next, acts)
		next, acts = autofixTritonConstexpr(cur, diag)
		applyRule(next, acts)
	}

	res.Source = cur
	res.Changed = cur != source
	return res
}

func isPythonSource(ext, src string) bool {
	if ext == ".py" || ext == ".pyi" {
		return true
	}
	if ext != "" && ext != ".txt" {
		return false
	}
	return strings.Contains(src, "@triton.jit") || strings.Contains(src, "import triton") || strings.Contains(src, "\ndef ") || strings.HasPrefix(src, "def ")
}

func isCCudaSource(ext, src string) bool {
	if ext == "" {
		return strings.Contains(src, "__shfl_") || strings.Contains(src, "__global__") || strings.Contains(src, "__device__") || strings.Contains(src, "#include")
	}
	return ext != ".py" && verify.IsKernelSourceExt(ext)
}

var (
	reShflSyncCall = regexp.MustCompile(`\b(__shfl_(?:xor|down|up)_sync|__shfl_sync|__ballot_sync)\s*\(([^;{}]*)\)`)
	reMask32Lit    = regexp.MustCompile(`\b0[xX][fF]{8}(?:[uU][lL]?)?\b`)
	reShflXorLine  = regexp.MustCompile(`^([ \t]*)([A-Za-z_][A-Za-z0-9_.\[\]]*)[ \t]*(\+=)[ \t]*(__shfl_xor_sync\s*\([^,]+,[ \t]*[A-Za-z_][A-Za-z0-9_.\[\]]*[ \t]*,[ \t]*)(\d+)([ \t]*(?:,[^)]+)?\)[ \t]*;[ \t]*(?://.*)?)$`)
)

func autofixWarp64Masks(src string) (string, []AutofixAction) {
	lines, hasNL := splitSourceLines(src)
	var actions []AutofixAction
	changed := false

	for i, line := range lines {
		if lineIsProtected(lines, i) {
			continue
		}
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "//") || strings.HasPrefix(trimmed, "/*") {
			continue
		}
		// Do not rewrite inside trailing line comments.
		codePart, commentPart := cutLineComment(line, "//")
		updated := reShflSyncCall.ReplaceAllStringFunc(codePart, func(call string) string {
			return reMask32Lit.ReplaceAllString(call, "0xffffffffffffffffULL")
		})
		if updated != codePart {
			newLine := updated + commentPart
			actions = append(actions, AutofixAction{
				Rule:   "warp64_shfl_mask",
				Line:   i + 1,
				Before: line,
				After:  newLine,
				Reason: "widen 32-bit warp mask to 64-bit mask (0xffffffffffffffffULL) for 64-lane wavefront",
			})
			lines[i] = newLine
			changed = true
		}
	}
	if !changed {
		return src, nil
	}
	return joinSourceLines(lines, hasNL), actions
}

func autofixWarp64ShuffleOffset32(src string) (string, []AutofixAction) {
	// Skip if file already has offset 32 shuffle or dynamic warpSize loop.
	if regexp.MustCompile(`\b__shfl_(?:xor|down)(?:_sync)?\s*\([^;]*,\s*32\s*[,)]`).MatchString(src) ||
		regexp.MustCompile(`warpSize\s*(?:/\s*2|>>\s*1)`).MatchString(src) {
		return src, nil
	}
	lines, hasNL := splitSourceLines(src)
	var actions []AutofixAction
	out := make([]string, 0, len(lines)+2)
	wantOffsets := []string{"16", "8", "4", "2", "1"}

	for i := 0; i < len(lines); i++ {
		if i+len(wantOffsets) <= len(lines) && !lineIsProtected(lines, i) {
			m0 := reShflXorLine.FindStringSubmatch(lines[i])
			if len(m0) == 7 && m0[5] == "16" {
				matchedSeq := true
				for k := 1; k < len(wantOffsets); k++ {
					if lineIsProtected(lines, i+k) {
						matchedSeq = false
						break
					}
					mk := reShflXorLine.FindStringSubmatch(lines[i+k])
					if len(mk) != 7 || mk[2] != m0[2] || mk[3] != m0[3] || mk[4] != m0[4] || mk[5] != wantOffsets[k] {
						matchedSeq = false
						break
					}
				}
				if matchedSeq {
					line32 := m0[1] + m0[2] + " " + m0[3] + " " + m0[4] + "32" + m0[6]
					out = append(out, line32)
					actions = append(actions, AutofixAction{
						Rule:   "warp64_shfl_offset32",
						Line:   i + 1,
						Before: lines[i],
						After:  line32 + "\n" + lines[i],
						Reason: "insert missing offset=32 butterfly step before offset=16 for 64-lane wavefront reduction",
					})
				}
			}
		}
		out = append(out, lines[i])
	}
	if len(actions) == 0 {
		return src, nil
	}
	return joinSourceLines(out, hasNL), actions
}

func cutPyComment(line string) string {
	code, _ := cutLineComment(line, "#")
	return code
}

// cutLineComment splits a line at the first marker outside a string.
func cutLineComment(line, marker string) (code, comment string) {
	inStr := byte(0)
	for i := 0; i < len(line); i++ {
		c := line[i]
		if inStr != 0 {
			if c == '\\' && i+1 < len(line) {
				i++
			} else if c == inStr {
				inStr = 0
			}
			continue
		}
		if c == '"' || c == '\'' {
			inStr = c
			continue
		}
		if strings.HasPrefix(line[i:], marker) {
			return line[:i], line[i:]
		}
	}
	return line, ""
}

type headerRule struct {
	header string
	syms   []string
	cOnly  string // optional C fallback header for .c files
}

var commonHeaderRules = []headerRule{
	{header: "<cstdint>", cOnly: "<stdint.h>", syms: []string{"uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "uintptr_t", "intptr_t"}},
	{header: "<cstddef>", cOnly: "<stddef.h>", syms: []string{"size_t", "ptrdiff_t", "NULL"}},
	{header: "<cfloat>", cOnly: "<float.h>", syms: []string{"FLT_MAX", "FLT_MIN", "DBL_MAX", "DBL_MIN", "FLT_EPSILON"}},
	{header: "<climits>", cOnly: "<limits.h>", syms: []string{"INT_MAX", "INT_MIN", "UINT_MAX", "LONG_MAX", "LLONG_MAX"}},
	{header: "<cmath>", cOnly: "<math.h>", syms: []string{"INFINITY", "NAN", "M_PI", "sqrtf", "expf", "logf", "fabsf", "fmaxf", "fminf", "fmaf", "isnan", "isinf", "isfinite", "std::exp", "std::sqrt", "std::fabs", "std::isnan", "std::isinf", "std::isfinite"}},
	{header: "<algorithm>", syms: []string{"std::max", "std::min", "std::clamp", "std::swap", "std::sort"}},
	{header: "<limits>", syms: []string{"std::numeric_limits"}},
	{header: "<cstring>", cOnly: "<string.h>", syms: []string{"memcpy", "memset", "memmove", "strlen"}},
	{header: "<cstdio>", cOnly: "<stdio.h>", syms: []string{"printf", "fprintf", "snprintf"}},
	{header: "<cassert>", cOnly: "<assert.h>", syms: []string{"assert"}},
	{header: "<vector>", syms: []string{"std::vector"}},
	{header: "<array>", syms: []string{"std::array"}},
	{header: "<cuda_fp16.h>", syms: []string{"__half", "__half2", "__float2half", "__half2float", "__hadd", "__hmul", "__hfma"}},
	{header: "<cuda_bf16.h>", syms: []string{"__nv_bfloat16", "__nv_bfloat162", "__float2bfloat16", "__bfloat162float"}},
	{header: "<cuda_runtime.h>", syms: []string{"cudaError_t", "cudaSuccess", "cudaStream_t", "cudaMemcpy", "cudaMalloc", "cudaGetLastError", "cudaDeviceSynchronize"}},
	{header: "<cooperative_groups.h>", syms: []string{"cooperative_groups"}},
}

var (
	reMacroRedef = regexp.MustCompile(`(?i)(?:warning|error)?:?[ \t]*['"\x60]([A-Za-z_][A-Za-z0-9_]*)['"\x60][ \t]+(?:macro[ \t]+)?redefined|redefinition of[ \t]+['"\x60]?([A-Za-z_][A-Za-z0-9_]*)['"\x60]?`)
	reHeaderName = regexp.MustCompile(`#[ \t]*include[ \t]*[<"]([^>"]+)[>"]`)
)

func autofixMissingHeadersAndGuards(src string, opts AutofixOptions, diag string) (string, []AutofixAction) {
	if hasEditableMarkers(src) {
		// Respect KARSI-EDITABLE boundaries: do not inject headers or header guards outside them.
		return src, nil
	}
	ext := strings.ToLower(filepath.Ext(opts.FilePath))
	diagLower := strings.ToLower(diag)
	lines, hasNL := splitSourceLines(src)
	var actions []AutofixAction

	// 1. Missing standard headers guided by compiler diagnostics.
	existing := make(map[string]bool)
	for _, l := range lines {
		if m := reHeaderName.FindStringSubmatch(l); len(m) == 2 {
			existing[strings.TrimSpace(m[1])] = true
		}
	}
	isMissingDiag := strings.Contains(diagLower, "undeclared") ||
		strings.Contains(diagLower, "not declared") ||
		strings.Contains(diagLower, "unknown type") ||
		strings.Contains(diagLower, "not a member of") ||
		strings.Contains(diagLower, "implicit declaration") ||
		strings.Contains(diagLower, "incomplete type")

	var neededHeaders []string
	seenHeader := make(map[string]bool)
	if isMissingDiag {
		for _, hr := range commonHeaderRules {
			hdr := hr.header
			if ext == ".c" {
				if hr.cOnly == "" {
					continue
				}
				hdr = hr.cOnly
			}
			inner := strings.Trim(hdr, "<>")
			if existing[inner] || seenHeader[hdr] {
				continue
			}
			matchedSym := ""
			for _, sym := range hr.syms {
				reSym := regexp.MustCompile(`\b` + regexp.QuoteMeta(sym) + `\b`)
				if reSym.MatchString(diag) && reSym.MatchString(src) {
					matchedSym = sym
					break
				}
			}
			if matchedSym != "" {
				seenHeader[hdr] = true
				neededHeaders = append(neededHeaders, hdr)
				actions = append(actions, AutofixAction{
					Rule:   "missing_header",
					Line:   0,
					Before: "",
					After:  "#include " + hdr,
					Reason: fmt.Sprintf("diagnostic references missing declaration %q", matchedSym),
				})
			}
		}
	}

	if len(neededHeaders) > 0 {
		insertAt := headerInsertIndex(lines)
		incLines := make([]string, 0, len(neededHeaders))
		for _, h := range neededHeaders {
			incLines = append(incLines, "#include "+h)
		}
		for idx := range actions {
			actions[idx].Line = insertAt + 1 + idx
		}
		next := make([]string, 0, len(lines)+len(incLines))
		next = append(next, lines[:insertAt]...)
		next = append(next, incLines...)
		next = append(next, lines[insertAt:]...)
		lines = next
	}

	// 2. Macro guard for redefined #define macros outside protected regions.
	if strings.Contains(diagLower, "redefin") {
		macroNames := extractRedefinedMacros(diag)
		for _, name := range macroNames {
			reDef := regexp.MustCompile(`^([ \t]*)#[ \t]*define[ \t]+` + regexp.QuoteMeta(name) + `\b`)
			for i := 0; i < len(lines); i++ {
				if lineIsProtected(lines, i) || !reDef.MatchString(lines[i]) {
					continue
				}
				if i > 0 && strings.Contains(lines[i-1], "#ifndef "+name) {
					break
				}
				orig := lines[i]
				wrapped := []string{"#ifndef " + name, orig, "#endif"}
				next := make([]string, 0, len(lines)+2)
				next = append(next, lines[:i]...)
				next = append(next, wrapped...)
				next = append(next, lines[i+1:]...)
				lines = next
				actions = append(actions, AutofixAction{
					Rule:   "macro_guard",
					Line:   i + 1,
					Before: orig,
					After:  strings.Join(wrapped, "\n"),
					Reason: fmt.Sprintf("wrap redefined macro %s in #ifndef guard", name),
				})
				break
			}
		}
	}

	// 3. Header guard on .h/.cuh/.hpp files when requested or on redefinition errors.
	isHeader := isCCudaSource(ext, "") && !verify.IsCompiledSourceExt(ext)
	wantGuard := isHeader && (opts.EnsureHeaderGuard || strings.Contains(diagLower, "redefinition of"))
	if wantGuard && !hasHeaderGuard(lines) {
		guard := makeHeaderGuardName(opts.FilePath)
		next := make([]string, 0, len(lines)+3)
		next = append(next, "#ifndef "+guard, "#define "+guard)
		next = append(next, lines...)
		next = append(next, "#endif  // "+guard)
		lines = next
		hasNL = true
		actions = append(actions, AutofixAction{
			Rule:   "header_guard",
			Line:   1,
			Before: "",
			After:  fmt.Sprintf("#ifndef %s / #define %s ... #endif", guard, guard),
			Reason: "add missing include guard to header file",
		})
	}

	if len(actions) == 0 {
		return src, nil
	}
	return joinSourceLines(lines, hasNL), actions
}

func headerInsertIndex(lines []string) int {
	inProt := false
	insertAt := 0
	for i, l := range lines {
		if strings.Contains(l, markerProtectedBegin) {
			inProt = true
		}
		if inProt {
			if strings.Contains(l, markerProtectedEnd) {
				inProt = false
				insertAt = i + 1
			}
			continue
		}
		trim := strings.TrimSpace(l)
		if strings.HasPrefix(trim, "#pragma once") || strings.HasPrefix(trim, "#include") {
			insertAt = i + 1
		}
	}
	return insertAt
}

func hasHeaderGuard(lines []string) bool {
	seenIfndef := ""
	for _, l := range lines {
		t := strings.TrimSpace(l)
		if t == "" || strings.HasPrefix(t, "//") || strings.HasPrefix(t, "/*") {
			continue
		}
		if strings.HasPrefix(t, "#pragma once") {
			return true
		}
		if strings.HasPrefix(t, "#ifndef ") {
			seenIfndef = strings.TrimSpace(strings.TrimPrefix(t, "#ifndef "))
			continue
		}
		if seenIfndef != "" && strings.HasPrefix(t, "#define ") {
			def := strings.Fields(strings.TrimPrefix(t, "#define "))
			if len(def) > 0 && def[0] == seenIfndef {
				return true
			}
		}
		break
	}
	return false
}

func makeHeaderGuardName(filePath string) string {
	base := filepath.Base(filePath)
	if base == "" || base == "." {
		base = "KARSI_HEADER_H"
	}
	var sb strings.Builder
	for _, r := range strings.ToUpper(base) {
		if (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			sb.WriteRune(r)
		} else {
			sb.WriteByte('_')
		}
	}
	g := strings.Trim(sb.String(), "_")
	if g == "" || (g[0] >= '0' && g[0] <= '9') {
		g = "H_" + g
	}
	return g + "_INCLUDED_"
}

func extractRedefinedMacros(diag string) []string {
	seen := make(map[string]bool)
	var out []string
	for _, m := range reMacroRedef.FindAllStringSubmatch(diag, -1) {
		name := m[1]
		if name == "" {
			name = m[2]
		}
		if name != "" && !seen[name] {
			seen[name] = true
			out = append(out, name)
		}
	}
	sort.Strings(out)
	return out
}

var (
	rePyDiagLine     = regexp.MustCompile(`(?i)\bline\s+(\d+)\b`)
	rePyTritonDec    = regexp.MustCompile(`^\s*@triton\.(?:jit|autotune)\b`)
	rePyDefStart     = regexp.MustCompile(`^(\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\()`)
	reTritonConstLit = regexp.MustCompile(`^(?:BLOCK(?:_[A-Z0-9]+)?|TILE(?:_[A-Z0-9]+)?|HEAD_DIM|D_HEAD|GROUP_SIZE(?:_[A-Z0-9]+)?|SPLIT_K|NUM_WARPS|NUM_STAGES|IS_CAUSAL|EVEN_[MNK]|USE_[A-Z0-9_]+|HAS_[A-Z0-9_]+)$`)
	reDiagConstName  = regexp.MustCompile(`(?i)(?:parameter|argument|name)?\s*['"\x60]([A-Za-z_][A-Za-z0-9_]*)['"\x60].{0,40}constexpr|constexpr.{0,40}['"\x60]([A-Za-z_][A-Za-z0-9_]*)['"\x60]`)
)

func autofixPythonIndent(src, diag string) (string, []AutofixAction) {
	diagLower := strings.ToLower(diag)
	isIndentErr := strings.Contains(diagLower, "indentationerror") ||
		strings.Contains(diagLower, "taberror") ||
		strings.Contains(diagLower, "unexpected indent") ||
		strings.Contains(diagLower, "expected an indented block") ||
		strings.Contains(diagLower, "unindent does not match")

	lines, hasNL := splitSourceLines(src)
	var actions []AutofixAction

	// 1. Always normalize leading tabs to 4 spaces when tabs mix with spaces or TabError occurs.
	hasTab := false
	hasSpace := false
	for i, l := range lines {
		if lineIsProtected(lines, i) || strings.TrimSpace(l) == "" {
			continue
		}
		if strings.HasPrefix(l, "\t") || strings.Contains(leadingWS(l), "\t") {
			hasTab = true
		} else if strings.HasPrefix(l, " ") {
			hasSpace = true
		}
	}
	if strings.Contains(diagLower, "taberror") || (hasTab && hasSpace) {
		for i, l := range lines {
			if lineIsProtected(lines, i) {
				continue
			}
			ws := leadingWS(l)
			if !strings.Contains(ws, "\t") {
				continue
			}
			rest := l[len(ws):]
			newWS := strings.ReplaceAll(ws, "\t", "    ")
			newLine := newWS + rest
			actions = append(actions, AutofixAction{
				Rule:   "py_indent_tabs",
				Line:   i + 1,
				Before: l,
				After:  newLine,
				Reason: "convert leading tabs to 4 spaces to eliminate mixed indentation",
			})
			lines[i] = newLine
		}
	}

	if !isIndentErr {
		if len(actions) == 0 {
			return src, nil
		}
		return joinSourceLines(lines, hasNL), actions
	}

	targetLine := 0
	if ms := rePyDiagLine.FindAllStringSubmatch(diag, -1); len(ms) > 0 {
		if n, err := strconv.Atoi(ms[len(ms)-1][1]); err == nil && n >= 1 && n <= len(lines) {
			targetLine = n
		}
	}

	if targetLine > 0 {
		idx := targetLine - 1
		if !lineIsProtected(lines, idx) && strings.TrimSpace(lines[idx]) != "" {
			prevIdx := prevCodeLine(lines, idx-1)
			stack := indentStackUpTo(lines, idx)
			curIndent := leadingSpaces(lines[idx])
			trimmed := strings.TrimLeft(lines[idx], " ")

			switch {
			case strings.Contains(diagLower, "expected an indented block"):
				headerIdx := prevIdx
				if headerIdx >= 0 && strings.HasSuffix(strings.TrimSpace(cutPyComment(lines[headerIdx])), ":") {
					want := leadingSpaces(lines[headerIdx]) + 4
					if curIndent <= leadingSpaces(lines[headerIdx]) {
						newLine := strings.Repeat(" ", want) + trimmed
						actions = append(actions, AutofixAction{
							Rule:   "py_indent",
							Line:   targetLine,
							Before: lines[idx],
							After:  newLine,
							Reason: fmt.Sprintf("indent block body from %d to %d spaces after ':'", curIndent, want),
						})
						lines[idx] = newLine
					}
				}
			case strings.Contains(diagLower, "unexpected indent"):
				if prevIdx >= 0 {
					prevCode := strings.TrimSpace(cutPyComment(lines[prevIdx]))
					want := leadingSpaces(lines[prevIdx])
					if strings.HasSuffix(prevCode, ":") {
						want += 4
					}
					if curIndent != want {
						newLine := strings.Repeat(" ", want) + trimmed
						actions = append(actions, AutofixAction{
							Rule:   "py_indent",
							Line:   targetLine,
							Before: lines[idx],
							After:  newLine,
							Reason: fmt.Sprintf("align unexpected indent from %d to %d spaces", curIndent, want),
						})
						lines[idx] = newLine
					}
				}
			case strings.Contains(diagLower, "unindent does not match"):
				want := nearestStackIndent(stack, curIndent)
				if curIndent != want {
					newLine := strings.Repeat(" ", want) + trimmed
					actions = append(actions, AutofixAction{
						Rule:   "py_indent",
						Line:   targetLine,
						Before: lines[idx],
						After:  newLine,
						Reason: fmt.Sprintf("snap unindent from %d to enclosing block indent %d spaces", curIndent, want),
					})
					lines[idx] = newLine
				}
			}
		}
	}

	if len(actions) == 0 {
		return src, nil
	}
	return joinSourceLines(lines, hasNL), actions
}

func prevCodeLine(lines []string, idx int) int {
	for i := idx; i >= 0; i-- {
		t := strings.TrimSpace(lines[i])
		if t != "" && !strings.HasPrefix(t, "#") {
			return i
		}
	}
	return -1
}

func leadingWS(line string) string {
	n := 0
	for n < len(line) && (line[n] == ' ' || line[n] == '\t') {
		n++
	}
	return line[:n]
}

func leadingSpaces(line string) int {
	n := 0
	for n < len(line) && line[n] == ' ' {
		n++
	}
	return n
}

func indentStackUpTo(lines []string, limit int) []int {
	stack := []int{0}
	for i := 0; i < limit && i < len(lines); i++ {
		t := strings.TrimSpace(lines[i])
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		ind := leadingSpaces(lines[i])
		top := stack[len(stack)-1]
		if ind > top {
			stack = append(stack, ind)
		} else {
			for len(stack) > 1 && stack[len(stack)-1] > ind {
				stack = stack[:len(stack)-1]
			}
		}
	}
	return stack
}

func nearestStackIndent(stack []int, cur int) int {
	best := 0
	bestDist := cur + 1000
	for _, s := range stack {
		d := cur - s
		if d < 0 {
			d = -d
		}
		if d < bestDist || (d == bestDist && s < best) {
			bestDist = d
			best = s
		}
	}
	return best
}

func autofixTritonConstexpr(src, diag string) (string, []AutofixAction) {
	if !strings.Contains(src, "@triton.jit") {
		return src, nil
	}
	diagLower := strings.ToLower(diag)
	explicitNames := make(map[string]bool)
	for _, m := range reDiagConstName.FindAllStringSubmatch(diag, -1) {
		if m[1] != "" {
			explicitNames[m[1]] = true
		}
		if m[2] != "" {
			explicitNames[m[2]] = true
		}
	}
	wantConstexpr := len(explicitNames) > 0 ||
		strings.Contains(diagLower, "constexpr") ||
		strings.Contains(diagLower, "compile-time constant") ||
		strings.Contains(diagLower, "tl.arange")

	lines, hasNL := splitSourceLines(src)
	var actions []AutofixAction
	sawTriton := false

	for i := 0; i < len(lines); i++ {
		if rePyTritonDec.MatchString(lines[i]) {
			sawTriton = true
			continue
		}
		trim := strings.TrimSpace(lines[i])
		if sawTriton && (trim == "" || strings.HasPrefix(trim, "@") || strings.HasPrefix(trim, "#")) {
			continue
		}
		if !sawTriton {
			continue
		}
		// Consume decorator-attached def signature (may span multiple lines).
		if !rePyDefStart.MatchString(lines[i]) {
			sawTriton = false
			continue
		}
		sawTriton = false
		if lineIsProtected(lines, i) {
			continue
		}
		endIdx := i
		parenDepth := strings.Count(lines[i], "(") - strings.Count(lines[i], ")")
		for parenDepth > 0 && endIdx+1 < len(lines) {
			endIdx++
			parenDepth += strings.Count(lines[endIdx], "(") - strings.Count(lines[endIdx], ")")
		}
		// Only annotate when diagnostic points to constexpr OR parameter matches well-known constant names.
		sigStart := i
		sigEnd := endIdx
		sigJoined := strings.Join(lines[sigStart:sigEnd+1], "\n")
		openPos := strings.IndexByte(sigJoined, '(')
		closePos := strings.LastIndexByte(sigJoined, ')')
		if openPos < 0 || closePos <= openPos {
			i = endIdx
			continue
		}
		paramText := sigJoined[openPos+1 : closePos]
		rewritten, changedParams := annotateTritonParams(paramText, explicitNames, wantConstexpr)
		if len(changedParams) > 0 {
			updatedJoined := sigJoined[:openPos+1] + rewritten + sigJoined[closePos:]
			updatedLines := strings.Split(updatedJoined, "\n")
			if len(updatedLines) == sigEnd-sigStart+1 {
				for k := range updatedLines {
					if lineIsProtected(lines, sigStart+k) {
						updatedLines[k] = lines[sigStart+k]
						continue
					}
					if updatedLines[k] != lines[sigStart+k] {
						actions = append(actions, AutofixAction{
							Rule:   "triton_constexpr",
							Line:   sigStart + k + 1,
							Before: lines[sigStart+k],
							After:  updatedLines[k],
							Reason: "add missing tl.constexpr annotation to Triton compile-time constant parameter(s): " + strings.Join(changedParams, ", "),
						})
						lines[sigStart+k] = updatedLines[k]
					}
				}
			}
		}
		i = endIdx
	}

	if len(actions) == 0 {
		return src, nil
	}
	return joinSourceLines(lines, hasNL), actions
}

var reParamToken = regexp.MustCompile(`^(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*(?:=[^,#\n]*)?)(\s*(?:#.*)?)$`)

func annotateTritonParams(paramText string, explicitNames map[string]bool, wantConstexpr bool) (string, []string) {
	// Split at top-level commas while preserving exact whitespace/newlines/comments.
	var segs []string
	depth := 0
	inStr := byte(0)
	inComment := false
	start := 0
	for i := 0; i < len(paramText); i++ {
		c := paramText[i]
		if inComment {
			if c == '\n' {
				inComment = false
			}
			continue
		}
		if inStr != 0 {
			if c == '\\' && i+1 < len(paramText) {
				i++
			} else if c == inStr {
				inStr = 0
			}
			continue
		}
		switch c {
		case '#':
			inComment = true
		case '"', '\'':
			inStr = c
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			if depth > 0 {
				depth--
			}
		case ',':
			if depth == 0 {
				segs = append(segs, paramText[start:i])
				start = i + 1
			}
		}
	}
	segs = append(segs, paramText[start:])

	var changed []string
	for idx, seg := range segs {
		if strings.TrimSpace(seg) == "" {
			continue
		}
		// Keep leading comment lines untouched before matching the parameter identifier.
		prefix := ""
		tail := seg
		for strings.Contains(tail, "\n") {
			nl := strings.IndexByte(tail, '\n')
			line := tail[:nl]
			if strings.HasPrefix(strings.TrimSpace(line), "#") || strings.TrimSpace(line) == "" {
				prefix += line + "\n"
				tail = tail[nl+1:]
				continue
			}
			break
		}
		if strings.Contains(cutPyComment(tail), ":") {
			continue
		}
		m := reParamToken.FindStringSubmatch(tail)
		if len(m) != 5 {
			continue
		}
		name := m[2]
		if !(explicitNames[name] || (reTritonConstLit.MatchString(name) && (wantConstexpr || strings.HasPrefix(name, "BLOCK_") || strings.HasPrefix(name, "TILE_")))) {
			continue
		}
		defPart := m[3]
		if strings.HasPrefix(strings.TrimSpace(defPart), "=") {
			defPart = " = " + strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(defPart), "="))
		}
		segs[idx] = prefix + m[1] + name + ": tl.constexpr" + defPart + m[4]
		changed = append(changed, name)
	}
	if len(changed) == 0 {
		return paramText, nil
	}
	return strings.Join(segs, ","), changed
}

func joinSourceLines(lines []string, hasTrailingNL bool) string {
	if len(lines) == 0 {
		return ""
	}
	out := strings.Join(lines, "\n")
	if hasTrailingNL {
		out += "\n"
	}
	return out
}

// HasDeviceKernel reports whether source code already contains a real GPU device kernel
// (outside comments), distinguishing PyTorch reference baselines from existing GPU kernels.
func HasDeviceKernel(src string) bool {
	code := StripSourceComments(src)
	return strings.Contains(code, "@triton.jit") ||
		strings.Contains(code, "@triton.autotune") ||
		strings.Contains(code, "__global__") ||
		strings.Contains(code, "@T.prim_func")
}

var (
	reDiagModConstexprAnn = regexp.MustCompile(`triton-module-constexpr-annotation:\s+module-scope\s+'([A-Za-z_][A-Za-z0-9_]*):\s*tl\.constexpr\s*=`)
	reDiagNonConstGlobal  = regexp.MustCompile(`triton-non-constexpr-global:\s+@triton\.jit\s+kernel\s+'[^']+'\s+accesses\s+module\s+global\s+'([A-Za-z_][A-Za-z0-9_]*)'\s+\(line\s+(\d+)\)\s+without\s+tl\.constexpr`)
	reTritonLangAlias     = regexp.MustCompile(`(?m)^\s*import\s+triton\.language\s+as\s+([A-Za-z_][A-Za-z0-9_]*)\b`)
	reModAssignLine       = regexp.MustCompile(`^(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*(?::\s*[^=]+)?)=\s*(.+?)\s*$`)
)

// IsTritonModuleConstexprDiag reports whether a T0 lint error is exclusively a mechanical
// Triton module-scope constexpr error (annotation or unwrapped module scalar).
func IsTritonModuleConstexprDiag(d verify.LintDiagnostic) bool {
	if d.RuleID != "KP21" {
		return false
	}
	return reDiagModConstexprAnn.MatchString(d.Message) || reDiagNonConstGlobal.MatchString(d.Message)
}

// FixTritonModuleConstexpr rewrites module-scope constants named in T0 lint diagnostics
// (`triton-module-constexpr-annotation` and `triton-non-constexpr-global`) into
// `<ident> = <tl>.constexpr(<rhs>)`, using only the identifier and line number reported
// by the verifier so detection has a single source of truth.
func FixTritonModuleConstexpr(src string, diags []verify.LintDiagnostic) AutofixResult {
	res := AutofixResult{Source: src}
	if src == "" || len(diags) == 0 {
		return res
	}
	type target struct {
		line int
		name string
	}
	seen := make(map[target]bool)
	var targets []target
	for _, d := range diags {
		if m := reDiagModConstexprAnn.FindStringSubmatch(d.Message); len(m) == 2 && d.Line > 0 {
			t := target{line: d.Line, name: m[1]}
			if !seen[t] {
				seen[t] = true
				targets = append(targets, t)
			}
			continue
		}
		if m := reDiagNonConstGlobal.FindStringSubmatch(d.Message); len(m) == 3 {
			if ln, err := strconv.Atoi(m[2]); err == nil && ln > 0 {
				t := target{line: ln, name: m[1]}
				if !seen[t] {
					seen[t] = true
					targets = append(targets, t)
				}
			}
		}
	}
	if len(targets) == 0 {
		return res
	}
	sort.Slice(targets, func(i, j int) bool { return targets[i].line < targets[j].line })

	tlAlias := "tl"
	if m := reTritonLangAlias.FindStringSubmatch(src); len(m) == 2 {
		tlAlias = m[1]
	} else if !strings.Contains(src, "import triton.language") && strings.Contains(src, "triton.language.") {
		tlAlias = "triton.language"
	}

	lines, hasNL := splitSourceLines(src)
	var actions []AutofixAction
	for _, tgt := range targets {
		idx := tgt.line - 1
		if idx < 0 || idx >= len(lines) || lineIsProtected(lines, idx) {
			continue
		}
		raw := lines[idx]
		codePart := cutPyComment(raw)
		commentPart := raw[len(codePart):]
		trimmedCode := strings.TrimRight(codePart, " \t")
		trailingWS := codePart[len(trimmedCode):]
		m := reModAssignLine.FindStringSubmatch(trimmedCode)
		if len(m) != 5 || m[2] != tgt.name {
			continue
		}
		indent, ident, rhs := m[1], m[2], strings.TrimSpace(m[4])
		if rhs == "" || strings.HasPrefix(rhs, tlAlias+".constexpr(") || strings.HasPrefix(rhs, "triton.language.constexpr(") {
			continue
		}
		// Refuse multiline/unbalanced expressions so mechanical wrapping stays syntactically safe.
		if strings.Count(rhs, "(") != strings.Count(rhs, ")") ||
			strings.Count(rhs, "[") != strings.Count(rhs, "]") ||
			strings.Count(rhs, "{") != strings.Count(rhs, "}") ||
			strings.HasSuffix(rhs, `\`) {
			continue
		}
		rewritten := fmt.Sprintf("%s%s = %s.constexpr(%s)%s%s", indent, ident, tlAlias, rhs, trailingWS, commentPart)
		if rewritten == raw {
			continue
		}
		lines[idx] = rewritten
		actions = append(actions, AutofixAction{
			Rule:   "triton_module_constexpr",
			Line:   tgt.line,
			Before: raw,
			After:  rewritten,
			Reason: fmt.Sprintf("wrap module constant %s with %s.constexpr(...) per T0 lint", ident, tlAlias),
		})
	}
	if len(actions) == 0 {
		return res
	}
	next := joinSourceLines(lines, hasNL)
	if !protectedBlocksEqual(src, next) {
		return res
	}
	res.Source = next
	res.Changed = true
	res.Actions = actions
	return res
}
