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
	evolveBeginRe = regexp.MustCompile(`(?i)^\s*(?://|#)\s*(?:KARSI-EVOLVE-BEGIN|EVOLVE-BLOCK-START)\b`)
	evolveEndRe   = regexp.MustCompile(`(?i)^\s*(?://|#)\s*(?:KARSI-EVOLVE-END|EVOLVE-BLOCK-END)\b`)
	lockedBeginRe = regexp.MustCompile(`(?i)^\s*(?://|#)\s*KARSI-LOCKED-BEGIN\b`)
	lockedEndRe   = regexp.MustCompile(`(?i)^\s*(?://|#)\s*KARSI-LOCKED-END\b`)

	wsCollapseRe  = regexp.MustCompile(`\s+`)
	tritonDecoRe  = regexp.MustCompile(`^\s*@triton\.jit\b`)
	cudaGlobalRe  = regexp.MustCompile(`\b__global__\b`)
	pyDefHeaderRe = regexp.MustCompile(`(?s)def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*(?:->\s*[^:]+)?\s*:`)
)

func normalizeNL(s string) string {
	return strings.ReplaceAll(s, "\r\n", "\n")
}

// HasLockMarkers reports whether src contains any KARSI/EVOLVE lock or evolve-block markers.
func HasLockMarkers(src string) bool {
	for _, line := range strings.Split(normalizeNL(src), "\n") {
		if evolveBeginRe.MatchString(line) || evolveEndRe.MatchString(line) ||
			lockedBeginRe.MatchString(line) || lockedEndRe.MatchString(line) {
			return true
		}
	}
	return false
}

// splitByMarkers extracts ordered outside segments (immutable) and inside segments (mutable).
// It returns matched=true only when at least one begin/end pair is seen.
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
	norm := normalizeNL(src)
	var sigs []string

	// 1. Python @triton.jit def ...(...):
	lines := strings.Split(norm, "\n")
	for i := 0; i < len(lines); i++ {
		if !tritonDecoRe.MatchString(lines[i]) {
			continue
		}
		rest := strings.Join(lines[i+1:], "\n")
		// Skip optional blank lines / additional decorators before def.
		if loc := pyDefHeaderRe.FindStringIndex(rest); loc != nil {
			prefix := strings.TrimSpace(rest[:loc[0]])
			if prefix == "" || strings.HasPrefix(prefix, "@") {
				sig := strings.TrimSpace(wsCollapseRe.ReplaceAllString(rest[loc[0]:loc[1]], " "))
				sigs = append(sigs, sig)
			}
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
		openIdx := strings.IndexByte(tail, '(')
		if openIdx < 0 {
			continue
		}
		depth := 0
		closeIdx := -1
		for j := openIdx; j < len(tail); j++ {
			switch tail[j] {
			case '(':
				depth++
			case ')':
				depth--
				if depth == 0 {
					closeIdx = j
				}
			}
			if closeIdx >= 0 {
				break
			}
		}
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

// ValidateLockedRegions deterministically checks evolve-block boundaries, explicit locked
// regions, and (when enabled) kernel entry-point signatures before compile or GPU timing.
func ValidateLockedRegions(parent, candidate string, policy LockPolicy) []LockViolation {
	var out []LockViolation

	// 1. Evolve-block check: if parent defines >=1 evolve block, all text outside must stay byte-identical.
	pOut, pIn, pErr := splitByMarkers(parent, evolveBeginRe, evolveEndRe)
	if pErr == "" && len(pIn) > 0 {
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
		}
	}

	// 2. Explicit locked regions: every KARSI-LOCKED block in parent must survive verbatim.
	_, plIn, plErr := splitByMarkers(parent, lockedBeginRe, lockedEndRe)
	if plErr == "" && len(plIn) > 0 {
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
