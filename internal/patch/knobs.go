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
	reKnobPyConst    = regexp.MustCompile(`^[ \t]*([A-Za-z][A-Za-z0-9_]*)[ \t]*=[ \t]*([0-9]+)[ \t]*(?:#.*)?$`)
	reKnobPyKwarg    = regexp.MustCompile(`\b(num_warps|num_stages|maxnreg)[ \t]*=[ \t]*([0-9]+)[ \t]*[,)]`)
	reProtectedStart = regexp.MustCompile(`(?i)(?:KARSI-PROTECTED|KARSI-LOCKED)-(?:START|BEGIN)\b`)
	reProtectedEnd   = regexp.MustCompile(`(?i)(?:KARSI-PROTECTED|KARSI-LOCKED)-END\b`)
	reEvolveStart    = regexp.MustCompile(`(?i)(?:EVOLVE-BLOCK|KARSI-EVOLVE|KARSI-EDITABLE)-(?:START|BEGIN)\b`)
	reEvolveEnd      = regexp.MustCompile(`(?i)(?:EVOLVE-BLOCK|KARSI-EVOLVE|KARSI-EDITABLE)-END\b`)
)

func isTunableKnobName(name string) bool {
	up := strings.ToUpper(name)
	switch up {
	case "BM", "BN", "BK", "BD", "BLOCK", "THREADS", "WARPS", "STAGES", "MAXNREG":
		return true
	}
	for _, pref := range []string{
		"BLOCK_", "TILE_", "WARP", "NUM_", "SPLIT", "STAGE", "UNROLL", "VEC", "CHUNK", "GROUP_", "THREADS_", "MAXNREG",
	} {
		if strings.HasPrefix(up, pref) {
			return true
		}
	}
	return false
}

func knobPriority(k DiscoveredKnob) int {
	up := strings.ToUpper(k.Name)
	switch {
	case k.Kind == "marker":
		return 0
	case up == "NUM_WARPS":
		return 1
	case up == "NUM_STAGES":
		return 2
	case strings.HasPrefix(up, "BLOCK_") || strings.HasPrefix(up, "TILE_") || up == "BM" || up == "BN" || up == "BK" || up == "BD":
		return 3
	case strings.HasPrefix(up, "SPLIT"):
		return 4
	case strings.HasPrefix(up, "THREADS") || strings.HasPrefix(up, "WARP"):
		return 5
	default:
		return 6
	}
}

func isPow2(n int) bool {
	return n > 0 && (n&(n-1)) == 0
}

func candidateValuesForKnob(name string, current int) []string {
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
	case up == "NUM_WARPS":
		for _, v := range []int{2, 4, 8} {
			add(v)
		}
		if current == 1 {
			add(1)
		}
	case up == "NUM_STAGES":
		for _, v := range []int{1, 2, 3, 4} {
			if v >= current-1 && v <= current+2 {
				add(v)
			}
		}
	case strings.HasPrefix(up, "MAXNREG"):
		for _, v := range []int{64, 96, 128, 168, 255} {
			add(v)
		}
	case strings.HasPrefix(up, "SPLIT") || strings.HasPrefix(up, "UNROLL"):
		if isPow2(current) {
			if current/2 >= 1 {
				add(current / 2)
			}
			if current*2 <= 16 {
				add(current * 2)
			}
		} else {
			if current-1 >= 1 {
				add(current - 1)
			}
			if current+1 <= 16 {
				add(current + 1)
			}
		}
	case isPow2(current):
		lo := 8
		hi := 512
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

	record := func(name, valStr, kind string, lineNo int) {
		if name == "" || seen[name] {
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
			Values:  candidateValuesForKnob(name, v),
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
		for _, m := range reKnobPyKwarg.FindAllStringSubmatch(raw, -1) {
			if len(m) == 3 {
				record(m[1], m[2], "py_kwarg", lineNo)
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
