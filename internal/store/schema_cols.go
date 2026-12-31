package store

import "strings"

func parseSchemaTableCols(rawSQL string) map[string]map[string]bool {
	out := make(map[string]map[string]bool, 24)
	var curTable string
	for _, rawLine := range strings.Split(rawSQL, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "--") {
			continue
		}
		if curTable == "" {
			const ddlHead = "CREATE " + "TABLE IF NOT EXISTS "
			if rest, ok := strings.CutPrefix(line, ddlHead); ok {
				if tbl, _, ok2 := strings.Cut(rest, "("); ok2 {
					curTable = strings.TrimSpace(tbl)
					out[curTable] = make(map[string]bool, 16)
				}
			}
			continue
		}
		if strings.HasPrefix(line, ")") {
			curTable = ""
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		switch strings.ToUpper(strings.TrimRight(fields[0], "(,")) {
		case "PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "CONSTRAINT":
			continue
		}
		if col := strings.Trim(fields[0], `",`+"`"); col != "" {
			out[curTable][col] = true
		}
	}
	return out
}
