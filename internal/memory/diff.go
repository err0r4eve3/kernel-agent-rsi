package memory

import (
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

// UnifiedDiff computes a deterministic, zero-dependency unified diff between
// two multi-line texts (patch.DiffLines with all unchanged lines kept).
func UnifiedDiff(fromName, toName, a, b string) string {
	if a == b {
		return ""
	}
	la := splitLines(a)
	lb := splitLines(b)

	var sb strings.Builder
	fmt.Fprintf(&sb, "--- %s\n+++ %s\n@@ -1,%d +1,%d @@\n", fromName, toName, len(la), len(lb))
	write := func(kind byte, lines []string) {
		for _, line := range lines {
			sb.WriteByte(kind)
			sb.WriteString(line)
			sb.WriteByte('\n')
		}
	}
	same := 0
	for _, h := range patch.DiffLines(la, lb, 400_000) {
		write(' ', la[same:h.BaseStart])
		write('-', la[h.BaseStart:h.BaseEnd])
		write('+', lb[h.CandStart:h.CandEnd])
		same = h.BaseEnd
	}
	write(' ', la[same:])
	return sb.String()
}

func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	trimmed := strings.TrimSuffix(s, "\n")
	return strings.Split(trimmed, "\n")
}
