package memory

import (
	"regexp"
	"sort"
	"strings"
)

const (
	// MetaHeldFixed stores sorted structural/tiling constants observed on the parent
	// source when an L2 episode was measured, enabling KernelForge-style conditional
	// negative reopening (IN_SCOPE vs RE_OPENABLE) once those constants change.
	MetaHeldFixed = "held_fixed"

	// StatusReopenable marks a prior refutation whose recorded held_fixed structural
	// constants differ from the current parent source. It does not close the family.
	StatusReopenable = "RE_OPENABLE"

	maxScopeConstants = 12
)

var (
	reLineCommentPy = regexp.MustCompile(`(?m)#.*$`)
	reBlockCommentC = regexp.MustCompile(`(?s)/\*.*?\*/`)
	reLineCommentC  = regexp.MustCompile(`(?m)//.*$`)
	reDefineConst   = regexp.MustCompile(`(?m)^\s*#define\s+(BLOCK_[A-Z0-9_]+|TILE_[A-Z0-9_]+|NUM_WARPS|NUM_STAGES|SPLIT_K|GROUP_SIZE_[A-Z0-9_]+|WARPS_PER_CTA|STAGES|kBlock[A-Za-z0-9_]*|kTile[A-Za-z0-9_]*|kStages|kThreads|kWarps)\s+([0-9]+)\b`)
	reAssignConst   = regexp.MustCompile(`(?i)\b(BLOCK_[A-Z0-9_]+|TILE_[A-Z0-9_]+|NUM_WARPS|NUM_STAGES|SPLIT_K|GROUP_SIZE_[A-Z0-9_]+|WARPS_PER_CTA|STAGES|kBlock[A-Za-z0-9_]*|kTile[A-Za-z0-9_]*|kStages|kThreads|kWarps)\b\s*=\s*([0-9]+)\b`)
)

func stripCommentsForConstants(src string) string {
	s := reBlockCommentC.ReplaceAllString(src, "")
	s = reLineCommentC.ReplaceAllString(s, "")
	// Preserve C preprocessor #define lines while stripping Python # comments.
	lines := strings.Split(s, "\n")
	for i, ln := range lines {
		if strings.HasPrefix(strings.TrimSpace(ln), "#define") {
			continue
		}
		lines[i] = reLineCommentPy.ReplaceAllString(ln, "")
	}
	return strings.Join(lines, "\n")
}

// ExtractKernelScopeConstants scans structural tiling, warp, stage, and split constants
// from kernel source (after stripping comments) and returns up to 12 deterministic entries.
func ExtractKernelScopeConstants(src string) map[string]string {
	if strings.TrimSpace(src) == "" {
		return nil
	}
	clean := stripCommentsForConstants(src)
	found := make(map[string]string)
	for _, m := range reDefineConst.FindAllStringSubmatch(clean, -1) {
		key := strings.ToUpper(m[1])
		if _, exists := found[key]; !exists {
			found[key] = m[2]
		}
	}
	for _, m := range reAssignConst.FindAllStringSubmatch(clean, -1) {
		key := strings.ToUpper(m[1])
		if _, exists := found[key]; !exists {
			found[key] = m[2]
		}
	}
	if len(found) == 0 {
		return nil
	}
	if len(found) <= maxScopeConstants {
		return found
	}
	keys := make([]string, 0, len(found))
	for k := range found {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make(map[string]string, maxScopeConstants)
	for _, k := range keys[:maxScopeConstants] {
		out[k] = found[k]
	}
	return out
}

// FormatHeldFixed encodes a constant map deterministically as "K1=V1,K2=V2".
func FormatHeldFixed(m map[string]string) string {
	if len(m) == 0 {
		return ""
	}
	keys := make([]string, 0, len(m))
	for k, v := range m {
		if strings.TrimSpace(k) == "" || strings.TrimSpace(v) == "" {
			continue
		}
		keys = append(keys, strings.ToUpper(strings.TrimSpace(k)))
	}
	if len(keys) == 0 {
		return ""
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	seen := make(map[string]bool, len(keys))
	for _, k := range keys {
		if seen[k] {
			continue
		}
		seen[k] = true
		val := strings.TrimSpace(m[k])
		if val == "" {
			for ok, ov := range m {
				if strings.EqualFold(strings.TrimSpace(ok), k) {
					val = strings.TrimSpace(ov)
					break
				}
			}
		}
		if val != "" {
			parts = append(parts, k+"="+val)
		}
	}
	return strings.Join(parts, ",")
}

// ParseHeldFixed parses a "K1=V1,K2=V2" metadata string back into a map.
func ParseHeldFixed(raw string) map[string]string {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil
	}
	out := make(map[string]string)
	for _, part := range strings.Split(raw, ",") {
		k, v, ok := strings.Cut(strings.TrimSpace(part), "=")
		k = strings.ToUpper(strings.TrimSpace(k))
		v = strings.TrimSpace(v)
		if ok && k != "" && v != "" {
			out[k] = v
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// DiffHeldFixed compares constants recorded at failure time against the current parent's
// constants. Returns changed diffs ("BLOCK_M=64->128") when any constant moved, or
// sameScope=true when every recorded constant is still present with the identical value.
func DiffHeldFixed(recorded, current map[string]string) (changed []string, sameScope bool) {
	if len(recorded) == 0 {
		return nil, false
	}
	keys := make([]string, 0, len(recorded))
	for k := range recorded {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	missing := 0
	for _, k := range keys {
		oldVal := recorded[k]
		curVal, ok := current[k]
		if !ok {
			missing++
			continue
		}
		if curVal != oldVal {
			changed = append(changed, k+"="+oldVal+"->"+curVal)
		}
	}
	if len(changed) > 0 {
		return changed, false
	}
	if missing == 0 && len(current) > 0 {
		return nil, true
	}
	// If a recorded constant was removed and current defines different constants, allow reopening.
	if missing > 0 && len(current) > 0 {
		for k := range keys {
			name := keys[k]
			if _, ok := current[name]; !ok {
				changed = append(changed, name+"="+recorded[name]+"->removed")
			}
		}
		if len(changed) > 0 {
			return changed, false
		}
	}
	return nil, false
}
