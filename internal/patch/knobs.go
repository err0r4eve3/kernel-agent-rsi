package patch

import (
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// DiscoveredKnob represents one statically identified tunable hyperparameter in kernel source.
type DiscoveredKnob struct {
	Name    string   `json:"name"`
	Current string   `json:"current"`
	Values  []string `json:"values"`
	Kind    string   `json:"kind"` // define | constexpr | py_const | py_kwarg | marker
	Line    int      `json:"line"`
}

var (
	reKnobMarkerC    = regexp.MustCompile(`/\*\s*KARSI_PARAM:([A-Za-z_][A-Za-z0-9_]*)\s*\*/\s*([0-9]+)`)
	reKnobMarkerPy   = regexp.MustCompile(`#\s*KARSI_PARAM:([A-Za-z_][A-Za-z0-9_]*)\s+([0-9]+)`)
	reKnobDefine     = regexp.MustCompile(`^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]+([0-9]+)\b`)
	reKnobConstexpr  = regexp.MustCompile(`^[ \t]*(?:static[ \t]+)?(?:constexpr|const)[ \t]+[A-Za-z0-9_:<>\s\*&]+[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*([0-9]+)[ \t]*;`)
	reKnobPyConst    = regexp.MustCompile(`^([A-Z][A-Z0-9_]*)[ \t]*(?::[ \t]*[A-Za-z_][A-Za-z0-9_.\[\] \t|]*[ \t]*)?=[ \t]*([0-9]+)[ \t]*(?:#.*)?$`)
	reKnobPyKwarg    = regexp.MustCompile(`\b(num_warps|num_stages|maxnreg|[A-Z][A-Z0-9_]*)[ \t]*=[ \t]*([0-9]+)[ \t]*[,)]`)
	reProtectedStart = regexp.MustCompile(`(?i)(?:KARSI-PROTECTED|KARSI-LOCKED)-(?:START|BEGIN)\b`)
	reProtectedEnd   = regexp.MustCompile(`(?i)(?:KARSI-PROTECTED|KARSI-LOCKED)-END\b`)
	reEvolveStart    = regexp.MustCompile(`(?i)(?:EVOLVE-BLOCK|KARSI-EVOLVE|KARSI-EDITABLE)-(?:START|BEGIN)\b`)
	reEvolveEnd      = regexp.MustCompile(`(?i)(?:EVOLVE-BLOCK|KARSI-EVOLVE|KARSI-EDITABLE)-END\b`)
	rePyIndentedLoop = regexp.MustCompile(`^[ \t]+(?:for|while)\b`)
	rePyTopNumStages = regexp.MustCompile(`(?m)^([ \t]*NUM_STAGES\s*(?::[^=\n]+)?=\s*)\d+\b`)
	rePyKwNumStages  = regexp.MustCompile(`\bnum_stages\s*=\s*[A-Za-z_][A-Za-z0-9_]*|\bnum_stages\s*=\s*\d+`)
	reNumStagesIdent = regexp.MustCompile(`\bNUM_STAGES\b`)
)

func isTunableKnobName(name string) bool {
	up := strings.ToUpper(name)
	switch up {
	case "BM", "BN", "BK", "BD", "BLOCK", "THREADS", "WARPS", "STAGES", "MAXNREG":
		return true
	}
	for _, pref := range []string{
		"BLOCK_", "TILE_", "WARP", "NW_", "ROWS_", "NUM_", "SPLIT", "STAGE", "UNROLL", "VEC", "CHUNK", "GROUP_", "THREADS_", "MAXNREG",
	} {
		if strings.HasPrefix(up, pref) {
			return true
		}
	}
	for _, suf := range []string{
		"_WARPS", "_WARP", "_STAGES", "_STAGE", "_BLOCK", "_TILE", "_SPLITS", "_SPLIT", "_THREADS", "_UNROLL", "_CHUNK",
	} {
		if strings.HasSuffix(up, suf) {
			return true
		}
	}
	return false
}

func isWarpKnobName(up string) bool {
	return up == "NUM_WARPS" || up == "WARPS" || strings.HasPrefix(up, "NW_") || strings.HasSuffix(up, "_WARPS") || strings.HasSuffix(up, "_WARP")
}

func isStageKnobName(up string) bool {
	return up == "NUM_STAGES" || up == "STAGES" || strings.HasSuffix(up, "_STAGES") || strings.HasSuffix(up, "_STAGE")
}

// IsStageKnobName reports whether name refers to a software-pipelining stage count knob
// (e.g. num_stages, NUM_STAGES, *_STAGES, *_STAGE).
func IsStageKnobName(name string) bool {
	return isStageKnobName(strings.ToUpper(strings.TrimSpace(name)))
}

// HasTritonJITWithoutLoops reports whether src defines at least one @triton.jit function
// and none of the @triton.jit function bodies contain a for/while loop (meaning software
// pipelining num_stages is a compile-time no-op producing identical device machine code).
func HasTritonJITWithoutLoops(src string) bool {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	jitCount := 0
	pendingJIT := false
	waitingJITSig := false
	inJITBody := false

	for _, ln := range lines {
		noComment := ln
		if idx := strings.IndexByte(noComment, '#'); idx >= 0 {
			noComment = noComment[:idx]
		}
		trimmed := strings.TrimSpace(noComment)
		if trimmed == "" {
			continue
		}
		isTop := ln[0] != ' ' && ln[0] != '\t'
		if isTop {
			if strings.HasPrefix(trimmed, "@triton.jit") {
				pendingJIT = true
				waitingJITSig = false
				inJITBody = false
				continue
			}
			if strings.HasPrefix(trimmed, "@") {
				if !pendingJIT {
					waitingJITSig = false
					inJITBody = false
				}
				continue
			}
			if pendingJIT && strings.HasPrefix(trimmed, "def ") {
				jitCount++
				pendingJIT = false
				if strings.HasSuffix(trimmed, ":") {
					inJITBody = true
					waitingJITSig = false
				} else {
					inJITBody = false
					waitingJITSig = true
				}
				continue
			}
			if waitingJITSig && strings.HasSuffix(trimmed, ":") {
				waitingJITSig = false
				inJITBody = true
				continue
			}
			if waitingJITSig {
				continue
			}
			pendingJIT = false
			inJITBody = false
			continue
		}
		if waitingJITSig {
			if strings.HasSuffix(trimmed, ":") {
				waitingJITSig = false
				inJITBody = true
			}
			continue
		}
		if inJITBody && rePyIndentedLoop.MatchString(noComment) {
			return false
		}
	}
	return jitCount > 0
}

// CanonicalTritonEquivHash hashes Python kernel code after stripping comments/whitespace
// and normalizing dead num_stages knobs on loop-free @triton.jit kernels.
func CanonicalTritonEquivHash(src string) string {
	norm := src
	if HasTritonJITWithoutLoops(norm) {
		stripped := StripSourceComments(norm)
		withoutStageOnly := rePyTopNumStages.ReplaceAllString(stripped, "")
		withoutStageOnly = rePyKwNumStages.ReplaceAllString(withoutStageOnly, "")
		if !reNumStagesIdent.MatchString(withoutStageOnly) {
			norm = rePyTopNumStages.ReplaceAllString(norm, "${1}1")
		}
		norm = rePyKwNumStages.ReplaceAllString(norm, "num_stages=1")
	}
	return CanonicalCodeHash(norm)
}

func knobPriority(k DiscoveredKnob) int {
	up := strings.ToUpper(k.Name)
	switch {
	case k.Kind == "marker":
		return 0
	case isWarpKnobName(up):
		return 1
	case isStageKnobName(up):
		return 2
	case strings.HasPrefix(up, "BLOCK_") || strings.HasPrefix(up, "TILE_") || strings.HasSuffix(up, "_BLOCK") || strings.HasSuffix(up, "_TILE") || up == "BM" || up == "BN" || up == "BK" || up == "BD":
		return 3
	case strings.HasPrefix(up, "SPLIT") || strings.HasSuffix(up, "_SPLITS") || strings.HasSuffix(up, "_SPLIT"):
		return 4
	case strings.HasPrefix(up, "THREADS") || strings.HasPrefix(up, "WARP") || strings.HasPrefix(up, "ROWS_"):
		return 5
	default:
		return 6
	}
}

func isPow2(n int) bool {
	return n > 0 && (n&(n-1)) == 0
}

func candidateValuesForKnob(name string, current int, hasMatrixDot bool) []string {
	up := strings.ToUpper(name)
	seen := map[int]bool{}
	var vals []int
	add := func(v int) {
		if v > 0 && !seen[v] {
			seen[v] = true
			vals = append(vals, v)
		}
	}
	add(current)

	switch {
	case isWarpKnobName(up):
		if hasMatrixDot && current >= 4 {
			for _, v := range []int{4, 8, 16} {
				add(v)
			}
		} else {
			for _, v := range []int{1, 2, 4, 8, 16} {
				add(v)
			}
		}
	case isStageKnobName(up):
		if hasMatrixDot {
			for _, v := range []int{1, 2} {
				add(v)
			}
		} else {
			for _, v := range []int{1, 2, 3, 4} {
				if v >= current-1 && v <= current+2 {
					add(v)
				}
			}
		}
	case strings.HasPrefix(up, "MAXNREG"):
		for _, v := range []int{64, 96, 128, 168, 255} {
			add(v)
		}
	case strings.HasPrefix(up, "SPLIT") || strings.HasSuffix(up, "_SPLITS") || strings.HasSuffix(up, "_SPLIT") || strings.HasPrefix(up, "UNROLL") || strings.HasSuffix(up, "_UNROLL"):
		if isPow2(current) {
			if current/2 >= 1 {
				add(current / 2)
			}
			if current*2 <= 32 {
				add(current * 2)
			}
		} else {
			if current-1 >= 1 {
				add(current - 1)
			}
			if current+1 <= 32 {
				add(current + 1)
			}
		}
	case isPow2(current):
		lo := 8
		hi := 4096
		if current < 8 {
			lo = 1
		}
		if current/2 >= lo {
			add(current / 2)
		}
		if current*2 <= hi {
			add(current * 2)
		}
	default:
		if current > 1 {
			add(current - 1)
		}
		add(current + 1)
	}

	out := make([]string, len(vals))
	for i, v := range vals {
		out[i] = strconv.Itoa(v)
	}
	return out
}

// DiscoverKnobs extracts up to 6 highest-leverage tunable integer hyperparameters from CUDA/C++/Triton source.
// It excludes KARSI-PROTECTED regions and, when EVOLVE-BLOCK markers exist, restricts discovery to editable blocks.
func DiscoverKnobs(source string) []DiscoveredKnob {
	lines := strings.Split(source, "\n")
	hasEvolve := false
	for _, ln := range lines {
		if reEvolveStart.MatchString(ln) {
			hasEvolve = true
			break
		}
	}

	inProtected := false
	inEvolve := !hasEvolve
	seen := make(map[string]bool)
	var out []DiscoveredKnob

	lowSrc := strings.ToLower(source)
	hasMatrixDot := strings.Contains(lowSrc, "tl.dot") || strings.Contains(lowSrc, "wmma") || strings.Contains(lowSrc, "mfma")
	skipDeadStages := HasTritonJITWithoutLoops(source)

	record := func(name, valStr, kind string, lineNo int) {
		if name == "" || seen[name] {
			return
		}
		if skipDeadStages && IsStageKnobName(name) {
			return
		}
		v, err := strconv.Atoi(valStr)
		if err != nil || v <= 0 {
			return
		}
		seen[name] = true
		out = append(out, DiscoveredKnob{
			Name:    name,
			Current: valStr,
			Values:  candidateValuesForKnob(name, v, hasMatrixDot),
			Kind:    kind,
			Line:    lineNo,
		})
	}

	for idx, raw := range lines {
		lineNo := idx + 1
		if reProtectedStart.MatchString(raw) {
			inProtected = true
			continue
		}
		if reProtectedEnd.MatchString(raw) {
			inProtected = false
			continue
		}
		if hasEvolve {
			if reEvolveStart.MatchString(raw) {
				inEvolve = true
				continue
			}
			if reEvolveEnd.MatchString(raw) {
				inEvolve = false
				continue
			}
		}
		if inProtected || !inEvolve {
			continue
		}

		if m := reKnobMarkerC.FindStringSubmatch(raw); len(m) == 3 {
			record(m[1], m[2], "marker", lineNo)
			continue
		}
		if m := reKnobMarkerPy.FindStringSubmatch(raw); len(m) == 3 {
			record(m[1], m[2], "marker", lineNo)
			continue
		}
		if m := reKnobDefine.FindStringSubmatch(raw); len(m) == 3 && isTunableKnobName(m[1]) {
			record(m[1], m[2], "define", lineNo)
			continue
		}
		if m := reKnobConstexpr.FindStringSubmatch(raw); len(m) == 3 && isTunableKnobName(m[1]) {
			record(m[1], m[2], "constexpr", lineNo)
			continue
		}
		if m := reKnobPyConst.FindStringSubmatch(raw); len(m) == 3 && isTunableKnobName(m[1]) {
			record(m[1], m[2], "py_const", lineNo)
			continue
		}
		trimmed := strings.TrimSpace(raw)
		if strings.HasPrefix(trimmed, "def ") || strings.HasPrefix(trimmed, "async def ") {
			continue
		}
		for _, m := range reKnobPyKwarg.FindAllStringSubmatch(raw, -1) {
			if len(m) == 3 {
				name := m[1]
				if name != "num_warps" && name != "num_stages" && name != "maxnreg" && !isTunableKnobName(name) {
					continue
				}
				record(name, m[2], "py_kwarg", lineNo)
			}
		}
	}

	sort.SliceStable(out, func(i, j int) bool {
		pi, pj := knobPriority(out[i]), knobPriority(out[j])
		if pi != pj {
			return pi < pj
		}
		return out[i].Line < out[j].Line
	})
	if len(out) > 6 {
		out = out[:6]
	}
	return out
}
