package memory

import "strings"

func extractNoteTitle(filename, content string) string {
	inFM := false
	for i, line := range strings.Split(content, "\n") {
		t := strings.TrimSpace(line)
		if i == 0 && t == "---" {
			inFM = true
			continue
		}
		if inFM {
			if t == "---" {
				inFM = false
			}
			continue
		}
		if strings.HasPrefix(t, "# ") {
			return strings.TrimSpace(strings.TrimPrefix(t, "# "))
		}
		if t != "" {
			if len([]rune(t)) > 60 {
				return string([]rune(t)[:60]) + "…"
			}
			return t
		}
	}
	return strings.TrimSuffix(filename, ".md")
}
