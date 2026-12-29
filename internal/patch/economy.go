package patch

import (
	"fmt"
	"strings"
	"unicode"
)

const (
	// SoftFusedEchoBytes triggers a compact PatchEconomy feedback warning when most replaced lines are unchanged echo.
	SoftFusedEchoBytes = 1600
	// SoftFusedEchoRatio is the minimum unchanged-line fraction paired with SoftFusedEchoBytes to warn.
	SoftFusedEchoRatio = 0.60
	// HardFusedEchoBytes triggers a PatchEconomy warning on gratuitous whole-file echoes inside inline edits/patch on non-root parents.
	HardFusedEchoBytes = 10000
	// HardFusedCoverageRatio triggers a PatchEconomy warning when inline edits span nearly an entire non-root file with mostly unchanged echo.
	HardFusedCoverageRatio = 0.85
	// HardFusedEchoRatio is the unchanged-line fraction threshold for HardFusedCoverageRatio / HardFusedEchoBytes warnings.
	HardFusedEchoRatio = 0.70
	// MinParentBytesForCoverageReject prevents coverage warnings on tiny helper snippets or short reference files.
	MinParentBytesForCoverageReject = 2400
)

// EditEchoStats quantifies how much unchanged parent code an inline edit batch echoes back verbatim.
type EditEchoStats struct {
	SearchBytes         int     `json:"search_bytes"`
	ReplaceBytes        int     `json:"replace_bytes"`
	ChangedLines        int     `json:"changed_lines"`
	UnchangedLines      int     `json:"unchanged_lines"`
	EchoRatio           float64 `json:"echo_ratio"`
	ParentCoverageRatio float64 `json:"parent_coverage_ratio"`
	ShouldWarn          bool    `json:"should_warn"`
	HardReject          bool    `json:"hard_reject"`
	Reason              string  `json:"reason,omitempty"`
}

// AnalyzeEditEcho inspects inline edits against parentSource to flag or intercept full-file rewrites
// stuffed into SEARCH/REPLACE hunks (root first-draft rewrites are exempt at the caller).
func AnalyzeEditEcho(ops []EditOp, parentSource string) EditEchoStats {
	var st EditEchoStats
	for _, op := range ops {
		st.SearchBytes += len(op.Search)
		st.ReplaceBytes += len(op.Replace)
		sLines := splitNonEmptyKeepIndent(op.Search)
		rLines := splitNonEmptyKeepIndent(op.Replace)
		common, changed := orderedLineDiffCounts(sLines, rLines)
		st.UnchangedLines += common
		st.ChangedLines += changed
	}
	totalLines := st.UnchangedLines + st.ChangedLines
	if totalLines > 0 {
		st.EchoRatio = float64(st.UnchangedLines) / float64(totalLines)
	}
	if len(parentSource) > 0 {
		st.ParentCoverageRatio = float64(st.SearchBytes) / float64(len(parentSource))
	}
	switch {
	case st.ChangedLines == 0 && st.UnchangedLines > 0:
		st.HardReject = true
		st.Reason = "inline patch echoes unchanged lines with 0 changed lines"
	case st.ReplaceBytes >= HardFusedEchoBytes && st.EchoRatio >= HardFusedEchoRatio:
		st.ShouldWarn = true
		st.Reason = fmt.Sprintf(
			"[PatchEconomy] inline patch echoed %d%% unchanged lines (%d replace bytes); applied anyway, but emit minimal surgical SEARCH/REPLACE hunks (<=3 context lines) next turn to save output tokens and wall time.",
			int(st.EchoRatio*100+0.5), st.ReplaceBytes,
		)
	case len(parentSource) >= MinParentBytesForCoverageReject && st.ParentCoverageRatio >= HardFusedCoverageRatio && st.EchoRatio >= HardFusedEchoRatio:
		st.ShouldWarn = true
		st.Reason = fmt.Sprintf(
			"[PatchEconomy] inline patch spanned %d%% of parent source with %d%% unchanged lines echoed verbatim; applied anyway, but send only the changed function/loop hunk next turn to save output tokens and wall time.",
			int(st.ParentCoverageRatio*100+0.5), int(st.EchoRatio*100+0.5),
		)
	case st.ReplaceBytes >= SoftFusedEchoBytes && st.EchoRatio >= SoftFusedEchoRatio:
		st.ShouldWarn = true
		st.Reason = fmt.Sprintf(
			"[PatchEconomy] %d%% of %d replace bytes were unchanged lines; trim SEARCH/REPLACE hunks to the changed lines + <=2 context lines next turn to cut output tokens.",
			int(st.EchoRatio*100+0.5), st.ReplaceBytes,
		)
	}
	return st
}

func splitNonEmptyKeepIndent(s string) []string {
	var out []string
	for line := range strings.Lines(s) {
		rtrimmed := strings.TrimRight(line, " \t\r\n")
		if strings.TrimSpace(rtrimmed) != "" {
			out = append(out, rtrimmed)
		}
	}
	return out
}

func orderedLineDiffCounts(a, b []string) (common, changed int) {
	prefix := 0
	for prefix < len(a) && prefix < len(b) && a[prefix] == b[prefix] {
		prefix++
	}
	aEnd, bEnd := len(a), len(b)
	for aEnd > prefix && bEnd > prefix && a[aEnd-1] == b[bEnd-1] {
		aEnd--
		bEnd--
	}
	suffix := len(a) - aEnd
	aMid := a[prefix:aEnd]
	bMid := b[prefix:bEnd]
	if len(aMid) == 0 && len(bMid) == 0 {
		return prefix + suffix, 0
	}
	midCommon := 0
	if len(aMid) > 0 && len(bMid) > 0 {
		if len(aMid)*len(bMid) <= 1_000_000 {
			dp := make([]int, len(bMid)+1)
			for i := 1; i <= len(aMid); i++ {
				prev := 0
				for j := 1; j <= len(bMid); j++ {
					cur := dp[j]
					if aMid[i-1] == bMid[j-1] {
						dp[j] = prev + 1
					} else if dp[j-1] > dp[j] {
						dp[j] = dp[j-1]
					}
					prev = cur
				}
			}
			midCommon = dp[len(bMid)]
		} else {
			bag := make(map[string]int, len(aMid))
			for _, l := range aMid {
				bag[l]++
			}
			for _, l := range bMid {
				if bag[l] > 0 {
					bag[l]--
					midCommon++
				}
			}
			// Differing middle slices must always count at least 1 changed line.
			maxMid := max(len(aMid), len(bMid))
			if midCommon >= maxMid {
				midCommon = maxMid - 1
			}
		}
	}
	common = prefix + suffix + midCommon
	changed = max(len(aMid), len(bMid)) - midCommon
	return common, max(1, changed)
}

func tokenizeSnippetIdent(s string) map[string]bool {
	out := make(map[string]bool)
	var cur strings.Builder
	flush := func() {
		if cur.Len() >= 2 {
			out[strings.ToLower(cur.String())] = true
		}
		cur.Reset()
	}
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return out
}

// NearestSnippet locates the line-numbered window in source with highest token overlap to query
// so mismatched SEARCH/REPLACE blocks recover in one turn without a full-file Read.
func NearestSnippet(source, query string, radius int) string {
	if strings.TrimSpace(source) == "" || strings.TrimSpace(query) == "" {
		return ""
	}
	qToks := tokenizeSnippetIdent(query)
	if len(qToks) == 0 {
		return ""
	}
	lines := strings.Split(source, "\n")
	bestIdx := -1
	bestScore := 0
	for i, line := range lines {
		lToks := tokenizeSnippetIdent(line)
		score := 0
		for t := range qToks {
			if lToks[t] {
				score++
			}
		}
		if score > bestScore {
			bestScore = score
			bestIdx = i
		}
	}
	if bestIdx < 0 || bestScore == 0 {
		return ""
	}
	if radius <= 0 {
		radius = 4
	}
	start := max(0, bestIdx-radius)
	end := min(len(lines)-1, bestIdx+radius)
	var sb strings.Builder
	for i := start; i <= end; i++ {
		fmt.Fprintf(&sb, "%4d: %s\n", i+1, lines[i])
	}
	return strings.TrimRight(sb.String(), "\n")
}
