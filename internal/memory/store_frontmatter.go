package memory

import "strings"

func parseSourcesFrontmatter(content string) []string {
	lines := strings.Split(content, "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != "---" {
		return nil
	}
	var out []string
	inSources := false
	for _, line := range lines[1:] {
		t := strings.TrimSpace(line)
		if t == "---" {
			break
		}
		if inSources {
			if strings.HasPrefix(t, "- ") {
				id := strings.Trim(strings.TrimSpace(strings.TrimPrefix(t, "- ")), `"'`)
				if id != "" {
					out = append(out, id)
				}
				continue
			}
			inSources = false
		}
		if strings.HasPrefix(t, "sources:") {
			val := strings.TrimSpace(strings.TrimPrefix(t, "sources:"))
			if val == "" {
				inSources = true
			} else if strings.HasPrefix(val, "[") && strings.HasSuffix(val, "]") {
				for _, part := range strings.Split(val[1:len(val)-1], ",") {
					id := strings.Trim(strings.TrimSpace(part), `"'`)
					if id != "" {
						out = append(out, id)
					}
				}
			} else {
				out = append(out, strings.Trim(val, `"'`))
			}
		}
	}
	return out
}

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
