package patch

import (
	"fmt"
	"regexp"
	"strings"
)

// LockPolicy configures deterministic pre-compile region and signature enforcement.
type LockPolicy struct {
	LockSignatures bool `json:"lock_signatures,omitempty"`
}

// LockViolation describes one deterministic violation of an immutable region or entry signature.
type LockViolation struct {
	Rule    string `json:"rule"` // EVOLVE_BLOCK_BREACH | LOCKED_REGION_BREACH | MARKER_TAMPERED | SIGNATURE_MUTATED
	Message string `json:"message"`
}

var (
	// A marker is a comment line of its own. Knob discovery reads the same four patterns.
	evolveBeginRe = regexp.MustCompile(`(?i)^\s*(?://|#|/\*)\s*(?:KARSI-EVOLVE|KARSI-EDITABLE|EVOLVE-BLOCK)-(?:BEGIN|START)\b`)
	evolveEndRe   = regexp.MustCompile(`(?i)^\s*(?://|#|/\*)\s*(?:KARSI-EVOLVE|KARSI-EDITABLE|EVOLVE-BLOCK)-END\b`)
	lockedBeginRe = regexp.MustCompile(`(?i)^\s*(?://|#|/\*)\s*(?:KARSI-LOCKED|KARSI-PROTECTED)-(?:BEGIN|START)\b`)
	lockedEndRe   = regexp.MustCompile(`(?i)^\s*(?://|#|/\*)\s*(?:KARSI-LOCKED|KARSI-PROTECTED)-END\b`)

	wsCollapseRe = regexp.MustCompile(`\s+`)
	tritonDecoRe = regexp.MustCompile(`^\s*@triton\.jit\b`)
	cudaGlobalRe = regexp.MustCompile(`\b__global__\b`)
	cudaAttrRe   = regexp.MustCompile(`^\s*(?:__launch_bounds__|__cluster_dims__|__grid_constant__)\b`)
	pyDefStartRe = regexp.MustCompile(`^def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(`)
)

func normalizeNL(s string) string {
	return strings.ReplaceAll(s, "\r\n", "\n")
}

// stripCommentsPreserveLines blanks out C/C++ (//, /* */) and Python (#) comments
// while preserving string literals and line boundaries so commented-out entry points
// are not mistaken for active kernel signatures.
func stripCommentsPreserveLines(src string) string {
	n := len(src)
	isPy := IsPython(src)
	var b strings.Builder
	b.Grow(n)
	inPreproc := false
	atLineStart := true
	for i := 0; i < n; i++ {
		c := src[i]
		if c == '\n' {
			if inPreproc && i > 0 && src[i-1] != '\\' {
				inPreproc = false
			}
			b.WriteByte('\n')
			atLineStart = true
			continue
		}
		if atLineStart && (c == ' ' || c == '\t') {
			b.WriteByte(c)
			continue
		}
		if !isPy && c == '/' && i+1 < n && src[i+1] == '/' {
			for i < n && src[i] != '\n' {
				i++
			}
			if i < n {
				if inPreproc && src[i-1] != '\\' {
					inPreproc = false
				}
				b.WriteByte('\n')
				atLineStart = true
			}
			continue
		}
		if !isPy && c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				if src[i] == '\n' {
					b.WriteByte('\n')
				}
				i++
			}
			i++
			atLineStart = false
			continue
		}
		if c == '#' {
			if atLineStart && !isPythonLineComment(src, i) {
				inPreproc = true
				b.WriteByte(c)
				atLineStart = false
				continue
			}
			if !inPreproc && isPythonLineComment(src, i) {
				for i < n && src[i] != '\n' {
					i++
				}
				if i < n {
					b.WriteByte('\n')
					atLineStart = true
				}
				continue
			}
		}
		atLineStart = false
		if (c == '"' || c == '\'') && i+2 < n && src[i+1] == c && src[i+2] == c {
			q := c
			b.WriteByte(q)
			b.WriteByte(q)
			b.WriteByte(q)
			i += 3
			for i < n {
				b.WriteByte(src[i])
				if src[i] == '\\' && i+1 < n {
					i++
					b.WriteByte(src[i])
					i++
					continue
				}
				if i+2 < n && src[i] == q && src[i+1] == q && src[i+2] == q {
					b.WriteByte(q)
					b.WriteByte(q)
					i += 2
					break
				}
				i++
			}
			continue
		}
		if c == '"' || c == '\'' {
			q := c
			b.WriteByte(q)
			i++
			for i < n {
				b.WriteByte(src[i])
				if src[i] == '\\' && i+1 < n {
					i++
					b.WriteByte(src[i])
					i++
					continue
				}
				if src[i] == q {
					break
				}
				i++
			}
			continue
		}
		b.WriteByte(c)
	}
	return b.String()
}

func checkBlockCommentBalance(block string) error {
	n := len(block)
	inPreproc := false
	atLineStart := true
	for i := 0; i < n; i++ {
		c := block[i]
		if c == '\n' {
			if inPreproc && i > 0 {
				prev := block[i-1]
				if prev == '\r' && i > 1 {
					prev = block[i-2]
				}
				if prev != '\\' {
					inPreproc = false
				}
			}
			atLineStart = true
			continue
		}
		if atLineStart && (c == ' ' || c == '\t' || c == '\r') {
			continue
		}
		if c == '/' && i+1 < n && block[i+1] == '/' {
			for i < n && block[i] != '\n' {
				i++
			}
			if i < n {
				if inPreproc && block[i-1] != '\\' {
					inPreproc = false
				}
				atLineStart = true
			}
			continue
		}
		if c == '/' && i+1 < n && block[i+1] == '*' {
			i += 2
			closed := false
			for i+1 < n {
				if block[i] == '*' && block[i+1] == '/' {
					i++
					closed = true
					break
				}
				i++
			}
			if !closed {
				return fmt.Errorf("unclosed block comment /* inside evolve block")
			}
			atLineStart = false
			continue
		}
		if c == '*' && i+1 < n && block[i+1] == '/' {
			return fmt.Errorf("stray closing block comment */ inside evolve block")
		}
		if c == '#' {
			if atLineStart && !isPythonLineComment(block, i) {
				inPreproc = true
				atLineStart = false
				continue
			}
			if !inPreproc && isPythonLineComment(block, i) {
				for i < n && block[i] != '\n' {
					i++
				}
				if i < n {
					atLineStart = true
				}
				continue
			}
			atLineStart = false
			continue
		}
		atLineStart = false
		if (c == '"' || c == '\'') && i+2 < n && block[i+1] == c && block[i+2] == c {
			q := c
			i += 3
			closed := false
			for i < n {
				if block[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if i+2 < n && block[i] == q && block[i+1] == q && block[i+2] == q {
					i += 2
					closed = true
					break
				}
				i++
			}
			if !closed {
				return fmt.Errorf("unclosed triple-quoted string %c%c%c inside evolve block", q, q, q)
			}
			continue
		}
		if c == '"' || c == '\'' {
			q := c
			i++
			for i < n {
				if block[i] == '\\' && i+1 < n {
					i += 2
					continue
				}
				if block[i] == q {
					break
				}
				i++
			}
		}
	}
	return nil
}

func findBalancedParenEnd(s string, openIdx int) int {
	depth := 0
	for j := openIdx; j < len(s); j++ {
		switch s[j] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				return j
			}
		}
	}
	return -1
}

func findPyDefHeader(rest string) (int, int, bool) {
	lines := strings.Split(rest, "\n")
	offset := 0
	for _, line := range lines {
		trim := strings.TrimSpace(line)
		if trim == "" || strings.HasPrefix(trim, "@") {
			offset += len(line) + 1
			continue
		}
		lead := len(line) - len(strings.TrimLeft(line, " \t"))
		start := offset + lead
		if !pyDefStartRe.MatchString(rest[start:]) {
			return 0, 0, false
		}
		openRel := strings.IndexByte(rest[start:], '(')
		if openRel < 0 {
			return 0, 0, false
		}
		closeIdx := findBalancedParenEnd(rest, start+openRel)
		if closeIdx < 0 {
			return 0, 0, false
		}
		colonRel := strings.IndexByte(rest[closeIdx+1:], ':')
		if colonRel < 0 {
			return 0, 0, false
		}
		return start, closeIdx + 1 + colonRel + 1, true
	}
	return 0, 0, false
}

// splitByMarkers extracts ordered outside segments (immutable) and inside segments (mutable).
func splitByMarkers(src string, beginRe, endRe *regexp.Regexp) (outside []string, inside []string, err string) {
	lines := strings.Split(normalizeNL(src), "\n")
	inBlock := false
	var cur []string
	for idx, line := range lines {
		if beginRe.MatchString(line) {
			if inBlock {
				return nil, nil, fmt.Sprintf("nested begin marker at line %d", idx+1)
			}
			cur = append(cur, line)
			outside = append(outside, strings.Join(cur, "\n"))
			cur = nil
			inBlock = true
			continue
		}
		if endRe.MatchString(line) {
			if !inBlock {
				return nil, nil, fmt.Sprintf("unmatched end marker at line %d", idx+1)
			}
			inside = append(inside, strings.Join(cur, "\n"))
			cur = []string{line}
			inBlock = false
			continue
		}
		cur = append(cur, line)
	}
	if inBlock {
		return nil, nil, "unterminated begin marker"
	}
	outside = append(outside, strings.Join(cur, "\n"))
	return outside, inside, ""
}

// extractEntrySignatures returns normalized entry-point signatures for CUDA/MACA/HIP
// __global__ kernels and Python @triton.jit functions.
func extractEntrySignatures(src string) []string {
	norm := stripCommentsPreserveLines(normalizeNL(src))
	var sigs []string

	// 1. Python @triton.jit def ...(...):
	lines := strings.Split(norm, "\n")
	for i := 0; i < len(lines); i++ {
		if !tritonDecoRe.MatchString(lines[i]) {
			continue
		}
		rest := strings.Join(lines[i+1:], "\n")
		if s, e, ok := findPyDefHeader(rest); ok {
			sig := strings.TrimSpace(wsCollapseRe.ReplaceAllString(rest[s:e], " "))
			sigs = append(sigs, sig)
		}
	}

	// 2. C/CUDA/MACA/HIP __global__ ...(...)
	for _, loc := range cudaGlobalRe.FindAllStringIndex(norm, -1) {
		// Expand backward to include `extern "C"` if present on the same declaration prefix.
		start := loc[0]
		lineStart := strings.LastIndex(norm[:start], "\n") + 1
		if lineStart < start {
			lead := strings.TrimSpace(norm[lineStart:start])
			if strings.Contains(lead, `extern "C"`) || strings.Contains(lead, `extern "C++"`) {
				start = lineStart + strings.Index(norm[lineStart:start], "extern")
			}
		}
		tail := norm[loc[1]:]
		scan := 0
		for scan < len(tail) {
			if m := cudaAttrRe.FindStringIndex(tail[scan:]); m != nil {
				afterAttr := scan + m[1]
				wsTrim := len(tail[afterAttr:]) - len(strings.TrimLeft(tail[afterAttr:], " \t\n"))
				if afterAttr+wsTrim < len(tail) && tail[afterAttr+wsTrim] == '(' {
					endAttr := findBalancedParenEnd(tail, afterAttr+wsTrim)
					if endAttr < 0 {
						scan = len(tail)
						break
					}
					scan = endAttr + 1
					continue
				}
				scan = afterAttr
				continue
			}
			break
		}
		openRel := strings.IndexByte(tail[scan:], '(')
		if openRel < 0 {
			continue
		}
		openIdx := scan + openRel
		closeIdx := findBalancedParenEnd(tail, openIdx)
		if closeIdx < 0 {
			continue
		}
		rawSig := norm[start : loc[1]+closeIdx+1]
		// Ignore forward declarations ending with ';' right after ')'.
		after := strings.TrimSpace(tail[closeIdx+1:])
		if strings.HasPrefix(after, ";") {
			continue
		}
		sig := strings.TrimSpace(wsCollapseRe.ReplaceAllString(rawSig, " "))
		sigs = append(sigs, sig)
	}

	return sigs
}

// damagedParentMarkers refuses the candidate: without usable markers nobody knows what is locked.
func damagedParentMarkers(kind, problem string) LockViolation {
	return LockViolation{
		Rule:    "MARKER_TAMPERED",
		Message: fmt.Sprintf("%s markers in the parent are damaged (%s); correct the baseline and start again", kind, problem),
	}
}

// ValidateLockedRegions deterministically checks evolve-block boundaries, explicit locked
// regions, and (when enabled) kernel entry-point signatures before compile or GPU timing.
func ValidateLockedRegions(parent, candidate string, policy LockPolicy) []LockViolation {
	var out []LockViolation

	// 1. Evolve-block check: if parent defines >=1 evolve block, all text outside must stay byte-identical.
	pOut, pIn, pErr := splitByMarkers(parent, evolveBeginRe, evolveEndRe)
	if pErr != "" {
		out = append(out, damagedParentMarkers("evolve-block", pErr))
	} else if len(pIn) > 0 {
		cOut, cIn, cErr := splitByMarkers(candidate, evolveBeginRe, evolveEndRe)
		if cErr != "" {
			out = append(out, LockViolation{
				Rule:    "MARKER_TAMPERED",
				Message: "evolve-block markers corrupted in candidate: " + cErr,
			})
		} else if len(cIn) != len(pIn) {
			out = append(out, LockViolation{
				Rule:    "MARKER_TAMPERED",
				Message: fmt.Sprintf("evolve-block count changed: parent has %d, candidate has %d", len(pIn), len(cIn)),
			})
		} else {
			for i := range pOut {
				if pOut[i] != cOut[i] {
					out = append(out, LockViolation{
						Rule:    "EVOLVE_BLOCK_BREACH",
						Message: fmt.Sprintf("immutable region #%d outside EVOLVE-BLOCK was modified", i+1),
					})
					break
				}
			}
			for i, blk := range cIn {
				if err := checkBlockCommentBalance(blk); err != nil {
					out = append(out, LockViolation{
						Rule:    "MARKER_TAMPERED",
						Message: fmt.Sprintf("evolve block #%d: %s", i+1, err.Error()),
					})
					break
				}
			}
		}
	}

	// 2. Explicit locked regions: every KARSI-LOCKED block in parent must survive verbatim.
	_, plIn, plErr := splitByMarkers(parent, lockedBeginRe, lockedEndRe)
	if plErr != "" {
		out = append(out, damagedParentMarkers("KARSI-LOCKED", plErr))
	} else if len(plIn) > 0 {
		_, clIn, clErr := splitByMarkers(candidate, lockedBeginRe, lockedEndRe)
		if clErr != "" {
			out = append(out, LockViolation{
				Rule:    "MARKER_TAMPERED",
				Message: "KARSI-LOCKED markers corrupted in candidate: " + clErr,
			})
		} else if len(clIn) != len(plIn) {
			out = append(out, LockViolation{
				Rule:    "MARKER_TAMPERED",
				Message: fmt.Sprintf("KARSI-LOCKED block count changed: parent has %d, candidate has %d", len(plIn), len(clIn)),
			})
		} else {
			for i := range plIn {
				if plIn[i] != clIn[i] {
					out = append(out, LockViolation{
						Rule:    "LOCKED_REGION_BREACH",
						Message: fmt.Sprintf("explicitly locked region #%d was modified", i+1),
					})
					break
				}
			}
		}
	}

	// 3. Entry-point signature immutability check.
	if policy.LockSignatures {
		parentSigs := extractEntrySignatures(parent)
		if len(parentSigs) > 0 {
			candSigs := extractEntrySignatures(candidate)
			candSet := make(map[string]int, len(candSigs))
			for _, cs := range candSigs {
				candSet[cs]++
			}
			for _, ps := range parentSigs {
				if candSet[ps] > 0 {
					candSet[ps]--
					continue
				}
				out = append(out, LockViolation{
					Rule:    "SIGNATURE_MUTATED",
					Message: fmt.Sprintf("entry signature mutated or removed: %s", ps),
				})
			}
		}
	}

	return out
}
