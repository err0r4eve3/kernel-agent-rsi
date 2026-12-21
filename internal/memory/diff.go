package memory

import (
	"fmt"
	"strings"
)

// UnifiedDiff computes a deterministic, zero-dependency unified diff between
// two multi-line texts (simple LCS line diff capped for bounded context).
func UnifiedDiff(fromName, toName, a, b string) string {
	if a == b {
		return ""
	}
	la := splitLines(a)
	lb := splitLines(b)

	// Guard against huge inputs in LCS table; fall back to full hunk replacement.
	const maxCells = 400_000
	if len(la)*len(lb) > maxCells {
		var sb strings.Builder
		fmt.Fprintf(&sb, "--- %s\n+++ %s\n@@ -1,%d +1,%d @@\n", fromName, toName, len(la), len(lb))
		for _, line := range la {
			sb.WriteString("-")
			sb.WriteString(line)
			sb.WriteString("\n")
		}
		for _, line := range lb {
			sb.WriteString("+")
			sb.WriteString(line)
			sb.WriteString("\n")
		}
		return sb.String()
	}

	m, n := len(la), len(lb)
	dp := make([][]int, m+1)
	for i := range dp {
		dp[i] = make([]int, n+1)
	}
	for i := m - 1; i >= 0; i-- {
		for j := n - 1; j >= 0; j-- {
			if la[i] == lb[j] {
				dp[i][j] = dp[i+1][j+1] + 1
			} else if dp[i+1][j] >= dp[i][j+1] {
				dp[i][j] = dp[i+1][j]
			} else {
				dp[i][j] = dp[i][j+1]
			}
		}
	}

	type opLine struct {
		kind byte
		text string
	}
	var ops []opLine
	i, j := 0, 0
	for i < m && j < n {
		if la[i] == lb[j] {
			ops = append(ops, opLine{' ', la[i]})
			i++
			j++
		} else if dp[i+1][j] >= dp[i][j+1] {
			ops = append(ops, opLine{'-', la[i]})
			i++
		} else {
			ops = append(ops, opLine{'+', lb[j]})
			j++
		}
	}
	for ; i < m; i++ {
		ops = append(ops, opLine{'-', la[i]})
	}
	for ; j < n; j++ {
		ops = append(ops, opLine{'+', lb[j]})
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "--- %s\n+++ %s\n@@ -1,%d +1,%d @@\n", fromName, toName, len(la), len(lb))
	for _, op := range ops {
		sb.WriteByte(op.kind)
		sb.WriteString(op.text)
		sb.WriteByte('\n')
	}
	return sb.String()
}

func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	trimmed := strings.TrimSuffix(s, "\n")
	return strings.Split(trimmed, "\n")
}
