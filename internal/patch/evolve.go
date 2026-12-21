package patch

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// KnobDef captures a tunable macro, constexpr, or KARSI_PARAM marker line.
type KnobDef struct {
	Name  string `json:"name"`
	Value string `json:"value"`
	Line  int    `json:"line"`
}

// FuncDef captures a C/CUDA/MACA function definition span (1-indexed inclusive lines).
type FuncDef struct {
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	StartLine int    `json:"start_line"`
	EndLine   int    `json:"end_line"`
}

// Outline summarizes tunable parameters and function boundaries for large kernels.
type Outline struct {
	Knobs      []KnobDef `json:"knobs,omitempty"`
	Funcs      []FuncDef `json:"funcs,omitempty"`
	TotalLines int       `json:"total_lines"`
}

var (
	reOutlineDefine    = regexp.MustCompile(`^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]+([^/\r\n]+?)([ \t]*(?://.*|/\*.*\*/)?)$`)
	reOutlineConstexpr = regexp.MustCompile(`^[ \t]*(?:static[ \t]+)?(?:constexpr|const)[ \t]+[A-Za-z0-9_:<>\s\*&]+[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*([^;\r\n]+);`)
	reOutlineMarker    = regexp.MustCompile(`/\*\s*KARSI_PARAM:([A-Za-z_][A-Za-z0-9_]*)\s*\*/\s*([A-Za-z0-9_.+-]+)`)
	reOutlineFuncHdr   = regexp.MustCompile(`^\s*(?:template\s*<[^>]*>\s*)?(?:(__global__|__device__|__host__)\s+)?(?:inline\s+|static\s+|__forceinline__\s+)*(?:[A-Za-z_][A-Za-z0-9_:<>\*&]+\s+)+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
)

// ExtractOutline extracts tunable knobs and top-level function spans from C/C++/CUDA/MACA source.
func ExtractOutline(source string) Outline {
	lines := strings.Split(source, "\n")
	out := Outline{TotalLines: len(lines)}
	braceDepth := 0
	var activeFunc *FuncDef

	for i, raw := range lines {
		lineno := i + 1
		if m := reOutlineDefine.FindStringSubmatch(raw); len(m) >= 3 {
			out.Knobs = append(out.Knobs, KnobDef{Name: m[1], Value: strings.TrimSpace(m[2]), Line: lineno})
		} else if m := reOutlineConstexpr.FindStringSubmatch(raw); len(m) >= 3 {
			out.Knobs = append(out.Knobs, KnobDef{Name: m[1], Value: strings.TrimSpace(m[2]), Line: lineno})
		}
		if ms := reOutlineMarker.FindAllStringSubmatch(raw, -1); len(ms) > 0 {
			for _, m := range ms {
				out.Knobs = append(out.Knobs, KnobDef{Name: m[1], Value: strings.TrimSpace(m[2]), Line: lineno})
			}
		}

		trimmed := strings.TrimSpace(raw)
		if braceDepth == 0 && activeFunc == nil && !strings.HasPrefix(trimmed, "//") && !strings.HasPrefix(trimmed, "#") && !strings.HasSuffix(trimmed, ";") {
			if m := reOutlineFuncHdr.FindStringSubmatch(raw); len(m) >= 3 {
				name := m[2]
				if name != "if" && name != "for" && name != "while" && name != "switch" && name != "return" {
					kind := m[1]
					if kind == "" {
						kind = "host"
					}
					if strings.Contains(raw, "{") {
						activeFunc = &FuncDef{Name: name, Kind: kind, StartLine: lineno}
					} else if i+1 < len(lines) && strings.Contains(lines[i+1], "{") {
						activeFunc = &FuncDef{Name: name, Kind: kind, StartLine: lineno}
					}
				}
			}
		}

		opens := strings.Count(raw, "{")
		closes := strings.Count(raw, "}")
		braceDepth += opens - closes
		if braceDepth < 0 {
			braceDepth = 0
		}
		if activeFunc != nil && braceDepth == 0 && closes > 0 {
			activeFunc.EndLine = lineno
			out.Funcs = append(out.Funcs, *activeFunc)
			activeFunc = nil
		}
	}
	if activeFunc != nil {
		activeFunc.EndLine = len(lines)
		out.Funcs = append(out.Funcs, *activeFunc)
	}
	return out
}

type lineRange struct {
	start int
	end   int
}

func mergeRanges(ranges []lineRange, totalLines int) []lineRange {
	if len(ranges) == 0 || totalLines <= 0 {
		return nil
	}
	norm := make([]lineRange, 0, len(ranges))
	for _, r := range ranges {
		s := r.start
		e := r.end
		if s < 1 {
			s = 1
		}
		if e > totalLines {
			e = totalLines
		}
		if s <= e {
			norm = append(norm, lineRange{start: s, end: e})
		}
	}
	if len(norm) == 0 {
		return nil
	}
	sort.Slice(norm, func(i, j int) bool {
		if norm[i].start != norm[j].start {
			return norm[i].start < norm[j].start
		}
		return norm[i].end < norm[j].end
	})
	merged := []lineRange{norm[0]}
	for _, cur := range norm[1:] {
		last := &merged[len(merged)-1]
		if cur.start <= last.end+1 {
			if cur.end > last.end {
				last.end = cur.end
			}
		} else {
			merged = append(merged, cur)
		}
	}
	return merged
}

// ExtractErrorWindow returns 1-indexed line-numbered source hunks around errorLines (capped at 80 lines).
func ExtractErrorWindow(source string, errorLines []int, radius int) string {
	if source == "" || len(errorLines) == 0 {
		return ""
	}
	if radius <= 0 {
		radius = 8
	}
	lines := strings.Split(source, "\n")
	var ranges []lineRange
	for _, ln := range errorLines {
		if ln > 0 {
			ranges = append(ranges, lineRange{start: ln - radius, end: ln + radius})
		}
	}
	merged := mergeRanges(ranges, len(lines))
	if len(merged) == 0 {
		return ""
	}
	var sb strings.Builder
	emitted := 0
	const maxLines = 80
	for ri, r := range merged {
		if ri > 0 {
			sb.WriteString("...\n")
		}
		for ln := r.start; ln <= r.end; ln++ {
			if emitted >= maxLines {
				sb.WriteString("... [truncated]\n")
				return strings.TrimRight(sb.String(), "\n")
			}
			sb.WriteString(fmt.Sprintf("%4d: %s\n", ln, lines[ln-1]))
			emitted++
		}
	}
	return strings.TrimRight(sb.String(), "\n")
}

// FormatFocusedSource returns source verbatim when under maxBytes, or a compact outline + focused
// line-numbered windows strictly bounded by maxBytes.
func FormatFocusedSource(source string, maxBytes int, focusLines []int) string {
	if maxBytes <= 0 || len(source) <= maxBytes {
		return source
	}
	outline := ExtractOutline(source)
	lines := strings.Split(source, "\n")

	var sb strings.Builder
	sb.WriteString("# Kernel Outline\n")
	if len(outline.Knobs) > 0 {
		sb.WriteString("Knobs:\n")
		for _, k := range outline.Knobs {
			sb.WriteString(fmt.Sprintf("  L%d: %s = %s\n", k.Line, k.Name, k.Value))
		}
	}
	if len(outline.Funcs) > 0 {
		sb.WriteString("Functions:\n")
		for _, f := range outline.Funcs {
			sb.WriteString(fmt.Sprintf("  L%d-L%d: %s %s\n", f.StartLine, f.EndLine, f.Kind, f.Name))
		}
	}
	sb.WriteByte('\n')

	targets := append([]int{}, focusLines...)
	if len(targets) == 0 {
		for _, k := range outline.Knobs {
			targets = append(targets, k.Line)
			if len(targets) >= 3 {
				break
			}
		}
		for _, f := range outline.Funcs {
			if f.Kind == "__global__" {
				targets = append(targets, f.StartLine)
				break
			}
		}
		if len(targets) == 0 {
			targets = append(targets, 1)
		}
	}

	var ranges []lineRange
	for _, t := range targets {
		ranges = append(ranges, lineRange{start: t - 12, end: t + 24})
	}
	merged := mergeRanges(ranges, len(lines))
	for _, r := range merged {
		hdr := fmt.Sprintf("## Window L%d-L%d\n", r.start, r.end)
		if sb.Len()+len(hdr) >= maxBytes-20 {
			break
		}
		sb.WriteString(hdr)
		for ln := r.start; ln <= r.end; ln++ {
			row := fmt.Sprintf("%4d: %s\n", ln, lines[ln-1])
			if sb.Len()+len(row) > maxBytes-16 {
				sb.WriteString("... [truncated]\n")
				out := sb.String()
				if len(out) > maxBytes {
					return out[:maxBytes]
				}
				return out
			}
			sb.WriteString(row)
		}
	}
	out := sb.String()
	if len(out) > maxBytes {
		return out[:maxBytes]
	}
	return out
}

type lineHunk struct {
	start int // 0-indexed inclusive in base
	end   int // 0-indexed exclusive in base (insertion when start == end)
	repl  []string
}

func computeLineHunks(base, cand []string) []lineHunk {
	// Trim common prefix and suffix first for speed and clean boundaries.
	n, m := len(base), len(cand)
	pre := 0
	for pre < n && pre < m && base[pre] == cand[pre] {
		pre++
	}
	suf := 0
	for suf < n-pre && suf < m-pre && base[n-1-suf] == cand[m-1-suf] {
		suf++
	}
	if pre == n && pre == m {
		return nil
	}
	bMid := base[pre : n-suf]
	cMid := cand[pre : m-suf]
	bm, cm := len(bMid), len(cMid)

	// Guard against pathological huge diffs: fall back to one middle hunk.
	if bm*cm > 160_000 {
		return []lineHunk{{start: pre, end: n - suf, repl: append([]string{}, cMid...)}}
	}

	// LCS DP over middle slices to isolate minimal orthogonal hunks.
	dp := make([][]int, bm+1)
	for i := range dp {
		dp[i] = make([]int, cm+1)
	}
	for i := bm - 1; i >= 0; i-- {
		for j := cm - 1; j >= 0; j-- {
			if bMid[i] == cMid[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}

	type anchor struct{ bi, cj int }
	var anchors []anchor
	i, j := 0, 0
	for i < bm && j < cm {
		if bMid[i] == cMid[j] {
			anchors = append(anchors, anchor{i, j})
			i++
			j++
		} else if dp[i+1][j] >= dp[i][j+1] {
			i++
		} else {
			j++
		}
	}

	var hunks []lineHunk
	bi, cj := 0, 0
	for _, a := range anchors {
		if bi < a.bi || cj < a.cj {
			hunks = append(hunks, lineHunk{
				start: pre + bi,
				end:   pre + a.bi,
				repl:  append([]string{}, cMid[cj:a.cj]...),
			})
		}
		bi = a.bi + 1
		cj = a.cj + 1
	}
	if bi < bm || cj < cm {
		hunks = append(hunks, lineHunk{
			start: pre + bi,
			end:   pre + bm,
			repl:  append([]string{}, cMid[cj:cm]...),
		})
	}
	return hunks
}

func hunksOverlap(a, b lineHunk) bool {
	// Treat pure insertions at the same line or touching boundaries as overlapping.
	aEnd := a.end
	if a.start == aEnd {
		aEnd = a.start + 1
	}
	bEnd := b.end
	if b.start == bEnd {
		bEnd = b.start + 1
	}
	return a.start < bEnd && b.start < aEnd
}

// RecombineDiffs performs deterministic zero-LLM-turn orthogonal crossover (`candA ⊕ candB`)
// over a common base source. Fails closed if either diff is empty, any hunks overlap,
// the merged text equals either parent, or delimiter balance breaks.
func RecombineDiffs(base, candA, candB string) (string, bool, string) {
	baseLines := strings.Split(base, "\n")
	aLines := strings.Split(candA, "\n")
	bLines := strings.Split(candB, "\n")

	hA := computeLineHunks(baseLines, aLines)
	hB := computeLineHunks(baseLines, bLines)
	if len(hA) == 0 || len(hB) == 0 {
		return "", false, "empty diff hunk set"
	}
	for _, ha := range hA {
		for _, hb := range hB {
			if hunksOverlap(ha, hb) {
				return "", false, fmt.Sprintf("overlapping hunks [%d,%d) and [%d,%d)", ha.start, ha.end, hb.start, hb.end)
			}
		}
	}

	all := make([]lineHunk, 0, len(hA)+len(hB))
	all = append(all, hA...)
	all = append(all, hB...)
	sort.Slice(all, func(i, j int) bool {
		if all[i].start != all[j].start {
			return all[i].start > all[j].start
		}
		return all[i].end > all[j].end
	})

	cur := append([]string{}, baseLines...)
	for _, h := range all {
		next := make([]string, 0, len(cur)-(h.end-h.start)+len(h.repl))
		next = append(next, cur[:h.start]...)
		next = append(next, h.repl...)
		next = append(next, cur[h.end:]...)
		cur = next
	}
	merged := strings.Join(cur, "\n")
	if merged == candA || merged == candB || merged == base {
		return "", false, "merged output identical to parent"
	}
	if err := CheckDelimiterBalance(merged); err != nil {
		return "", false, "merged delimiter balance failed: " + err.Error()
	}
	return merged, true, fmt.Sprintf("recombined %d+%d non-overlapping hunks", len(hA), len(hB))
}
