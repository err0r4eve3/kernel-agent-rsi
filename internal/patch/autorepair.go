package patch

import (
	"fmt"
	"regexp"
	"strings"
)

var (
	reTrailingCommaJSON = regexp.MustCompile(`,(\s*[}\]])`)
	reCodeFenceHeader   = regexp.MustCompile("^```[A-Za-z0-9_+-]*\\s*\\n")
	reCodeFenceFooter   = regexp.MustCompile("\\n```\\s*$")
)

func stripCodeFence(s string) (string, bool) {
	trimmed := strings.TrimSpace(s)
	if !strings.HasPrefix(trimmed, "```") || !strings.HasSuffix(trimmed, "```") {
		return s, false
	}
	out := reCodeFenceHeader.ReplaceAllString(trimmed, "")
	out = reCodeFenceFooter.ReplaceAllString(out, "")
	return out, true
}

func leadingIndent(line string) string {
	i := 0
	for i < len(line) && (line[i] == ' ' || line[i] == '\t') {
		i++
	}
	return line[:i]
}

func findUniqueTrimmedSpan(srcLines, patLines []string) (int, int) {
	if len(patLines) == 0 || len(patLines) > len(srcLines) {
		return -1, 0
	}
	trimPat := make([]string, len(patLines))
	for i, l := range patLines {
		trimPat[i] = strings.TrimSpace(l)
	}
	hitIdx := -1
	hits := 0
	for i := 0; i <= len(srcLines)-len(patLines); i++ {
		ok := true
		for j := 0; j < len(patLines); j++ {
			if strings.TrimSpace(srcLines[i+j]) != trimPat[j] {
				ok = false
				break
			}
		}
		if ok {
			hits++
			hitIdx = i
			if hits > 1 {
				return -1, hits
			}
		}
	}
	return hitIdx, hits
}

func reindentLike(srcBaseIndent, searchBaseIndent, replace string) string {
	if srcBaseIndent == searchBaseIndent {
		return replace
	}
	lines := strings.Split(replace, "\n")
	for i, ln := range lines {
		if strings.TrimSpace(ln) == "" {
			continue
		}
		if searchBaseIndent != "" && strings.HasPrefix(ln, searchBaseIndent) {
			lines[i] = srcBaseIndent + strings.TrimPrefix(ln, searchBaseIndent)
		} else if searchBaseIndent == "" {
			lines[i] = srcBaseIndent + ln
		}
	}
	return strings.Join(lines, "\n")
}

// AutoRepairEdits deterministically repairs common weak-model formatting defects
// (CRLF line endings, accidental markdown code fences, and indentation drift on
// unique trimmed-line matches) with zero LLM calls.
func AutoRepairEdits(source string, edits []EditOp) ([]EditOp, []string) {
	if len(edits) == 0 {
		return edits, nil
	}
	srcNorm := strings.ReplaceAll(source, "\r\n", "\n")
	srcLines := strings.Split(srcNorm, "\n")
	out := make([]EditOp, len(edits))
	var notes []string

	for i, op := range edits {
		repaired := op
		if strings.Contains(repaired.Search, "\r\n") {
			repaired.Search = strings.ReplaceAll(repaired.Search, "\r\n", "\n")
			notes = append(notes, fmt.Sprintf("edit[%d]: normalized CRLF in search", i))
		}
		if strings.Contains(repaired.Replace, "\r\n") {
			repaired.Replace = strings.ReplaceAll(repaired.Replace, "\r\n", "\n")
			notes = append(notes, fmt.Sprintf("edit[%d]: normalized CRLF in replace", i))
		}
		if s, ok := stripCodeFence(repaired.Search); ok {
			repaired.Search = s
			notes = append(notes, fmt.Sprintf("edit[%d]: stripped markdown fence from search", i))
		}
		if r, ok := stripCodeFence(repaired.Replace); ok {
			repaired.Replace = r
			notes = append(notes, fmt.Sprintf("edit[%d]: stripped markdown fence from replace", i))
		}
		if repaired.Search != "" && strings.Count(srcNorm, repaired.Search) == 0 {
			patLines := strings.Split(repaired.Search, "\n")
			if hitIdx, hits := findUniqueTrimmedSpan(srcLines, patLines); hits == 1 && hitIdx >= 0 {
				srcBase := ""
				patBase := ""
				for j := 0; j < len(patLines); j++ {
					if strings.TrimSpace(srcLines[hitIdx+j]) != "" {
						srcBase = leadingIndent(srcLines[hitIdx+j])
						patBase = leadingIndent(patLines[j])
						break
					}
				}
				repaired.Search = strings.Join(srcLines[hitIdx:hitIdx+len(patLines)], "\n")
				repaired.Replace = reindentLike(srcBase, patBase, repaired.Replace)
				notes = append(notes, fmt.Sprintf("edit[%d]: snapped indentation to line %d", i, hitIdx+1))
			}
		}
		out[i] = repaired
	}
	return out, notes
}

// autoRepairJSONText strips UTF-8 BOM, converts curly quotes to ASCII double quotes,
// and removes trailing commas before closing braces/brackets.
func autoRepairJSONText(raw string) string {
	s := strings.TrimPrefix(raw, "\uFEFF")
	s = strings.ReplaceAll(s, "“", `"`)
	s = strings.ReplaceAll(s, "”", `"`)
	s = reTrailingCommaJSON.ReplaceAllString(s, "$1")
	return s
}
