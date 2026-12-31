package patch

import "strings"

func leadingIndent(line string) string {
	idx := 0
	for idx < len(line) && (line[idx] == ' ' || line[idx] == '\t') {
		idx++
	}
	return line[:idx]
}

func reindentReplacementLines(srcSpan, patLines, repLines []string) []string {
	anchorIdx := -1
	for i := 0; i < len(srcSpan) && i < len(patLines); i++ {
		if strings.TrimSpace(srcSpan[i]) != "" && strings.TrimSpace(patLines[i]) != "" {
			anchorIdx = i
			break
		}
	}
	if anchorIdx < 0 {
		return repLines
	}
	srcInd := leadingIndent(srcSpan[anchorIdx])
	patInd := leadingIndent(patLines[anchorIdx])
	if srcInd == patInd {
		return repLines
	}
	if strings.HasPrefix(srcInd, patInd) {
		add := srcInd[len(patInd):]
		out := make([]string, len(repLines))
		for i, l := range repLines {
			if strings.TrimSpace(l) == "" {
				out[i] = l
			} else {
				out[i] = add + l
			}
		}
		return out
	}
	if strings.HasPrefix(patInd, srcInd) {
		trim := patInd[len(srcInd):]
		out := make([]string, len(repLines))
		for i, l := range repLines {
			if strings.TrimSpace(l) == "" {
				out[i] = l
			} else {
				out[i] = strings.TrimPrefix(l, trim)
			}
		}
		return out
	}
	return repLines
}

func replaceNormalizedBlock(source, search, replace string, norm func(string) string, preserveIndent bool) (string, int) {
	srcLines := strings.Split(source, "\n")
	patLines := strings.Split(search, "\n")
	hitIdx, hits := findUniqueNormalizedSpan(srcLines, patLines, norm)
	if hits != 1 {
		return source, hits
	}
	repLines := strings.Split(replace, "\n")
	if preserveIndent {
		repLines = reindentReplacementLines(srcLines[hitIdx:hitIdx+len(patLines)], patLines, repLines)
	}
	out := make([]string, 0, len(srcLines)-len(patLines)+len(repLines))
	out = append(out, srcLines[:hitIdx]...)
	out = append(out, repLines...)
	out = append(out, srcLines[hitIdx+len(patLines):]...)
	return strings.Join(out, "\n"), 1
}

func isASCIIHexOrAlnum(b byte) bool {
	return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')
}

func isCppDigitSeparator(source string, quoteIdx int) bool {
	if quoteIdx <= 0 || quoteIdx+1 >= len(source) {
		return false
	}
	if !isASCIIHexOrAlnum(source[quoteIdx-1]) || !isASCIIHexOrAlnum(source[quoteIdx+1]) {
		return false
	}
	j := quoteIdx - 1
	for j > 0 && (isASCIIHexOrAlnum(source[j-1]) || source[j-1] == '_' || source[j-1] == '\'') {
		j--
	}
	return source[j] >= '0' && source[j] <= '9'
}

func skipCppRawString(source string, rIdx int) (endIdx int, linesAdded int, ok bool) {
	// Parse delimiter between R" and ( (max 16 chars, no whitespace/backslash/paren).
	n := len(source)
	start := rIdx + 2
	delimEnd := -1
	for j := start; j < n && j-start <= 16; j++ {
		ch := source[j]
		if ch == '(' {
			delimEnd = j
			break
		}
		if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\\' || ch == ')' {
			return 0, 0, false
		}
	}
	if delimEnd < 0 {
		return 0, 0, false
	}
	closeSeq := ")" + source[start:delimEnd] + `"`
	body := source[delimEnd+1:]
	if pos := strings.Index(body, closeSeq); pos >= 0 {
		consumed := body[:pos+len(closeSeq)]
		return delimEnd + pos + len(closeSeq), strings.Count(consumed, "\n"), true
	}
	return n - 1, strings.Count(body, "\n"), true
}
