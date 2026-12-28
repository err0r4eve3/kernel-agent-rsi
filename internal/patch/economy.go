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
	// HardFusedEchoBytes rejects gratuitous whole-file echoes inside inline edits/patch on non-root parents.
	HardFusedEchoBytes = 10000
	// HardFusedCoverageRatio rejects inline edits spanning nearly an entire non-root file with mostly unchanged echo.
	HardFusedCoverageRatio = 0.85
	// HardFusedEchoRatio is the unchanged-line fraction threshold for HardFusedCoverageRatio / HardFusedEchoBytes rejection.
	HardFusedEchoRatio = 0.70
	// MinParentBytesForCoverageReject prevents rejecting tiny helper snippets or short reference files.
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
		sLines := splitNonEmptyTrimmed(op.Search)
		rLines := splitNonEmptyTrimmed(op.Replace)
		sBag := make(map[string]int, len(sLines))
		for _, l := range sLines {
			sBag[l]++
		}
		common := 0
		for _, l := range rLines {
			if sBag[l] > 0 {
				sBag[l]--
				common++
			}
		}
		st.UnchangedLines += common
		changed := max(len(sLines), len(rLines)) - common
		st.ChangedLines += max(0, changed)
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

func splitNonEmptyTrimmed(s string) []string {
	var out []string
	for line := range strings.Lines(s) {
		if t := strings.TrimSpace(line); t != "" {
			out = append(out, t)
		}
	}
	return out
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
