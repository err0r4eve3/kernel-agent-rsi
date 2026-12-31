package tools

import (
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

func buildReadHashlinesResult(src, fileName string, reqStart, reqEnd, maxWindow int) any {
	sourceArg := "source=<same source>" // every call names its source again: the server keeps none
	if fileName != "" {
		sourceArg = fmt.Sprintf("path=%q", fileName)
	}
	totalLines := 0
	if src != "" {
		totalLines = len(strings.Split(strings.TrimSuffix(src, "\n"), "\n"))
	}
	// Oversized object auto-outline downgrade when caller omits both start_line and end_line.
	if totalLines > maxWindow && reqStart <= 0 && reqEnd <= 0 {
		if fileName == "" {
			if patch.IsPython(src) {
				fileName = "kernel.py"
			} else {
				fileName = "kernel.cu"
			}
		}
		const headPreview, tailPreview = 24, 16
		tailStart := max(headPreview+1, totalLines-tailPreview+1)
		out := map[string]any{
			"lines":                 patch.FormatHashlines(src, 1, headPreview),
			"tail_lines":            patch.FormatHashlines(src, tailStart, totalLines),
			"start_line":            1,
			"end_line":              headPreview,
			"total_lines":           totalLines,
			"truncated":             true,
			"next_start_line":       headPreview + 1,
			"downgraded_to_outline": true,
		}
		exStart, exEnd, symCount := 1, min(totalLines, maxWindow), 0
		if g, err := codeslice.BuildFromSources(".", map[string]string{fileName: src}); err == nil {
			rep := g.Outline()
			out["outline"] = rep
			symCount = rep.SymbolCount
			found := false
			for _, f := range rep.Files {
				for _, sym := range f.Symbols {
					if !sym.Protected && sym.StartLine > 0 {
						exStart = sym.StartLine
						exEnd = min(sym.EndLine, sym.StartLine+maxWindow-1)
						found = true
						break
					}
				}
				if found {
					break
				}
			}
		}
		hint := fmt.Sprintf(
			"Source has %d lines (> %d-line window), auto-downgraded to symbol outline (%d symbols) plus lines 1..%d and %d..%d preview. To read an editable symbol with hash anchors, pass explicit bounds: read_hashlines(%s, start_line=%d, end_line=%d)",
			totalLines, maxWindow, symCount, headPreview, tailStart, totalLines, sourceArg, exStart, exEnd,
		)
		return WithHints(out, hint)
	}

	start := max(1, reqStart)
	end := reqEnd
	truncated := false
	if totalLines > 0 {
		if end <= 0 || end > totalLines {
			end = totalLines
		}
		if end-start+1 > maxWindow {
			end = min(totalLines, start+maxWindow-1)
			truncated = end < totalLines
		}
	}
	out := map[string]any{
		"lines":       patch.FormatHashlines(src, start, end),
		"start_line":  start,
		"end_line":    end,
		"total_lines": totalLines,
	}
	if truncated {
		out["truncated"] = true
		out["next_start_line"] = end + 1
		hint := fmt.Sprintf(
			"Returned lines %d..%d of %d (%d lines remaining). If the target section lies further down, fetch the next slice: read_hashlines(%s, start_line=%d, end_line=%d)",
			start, end, totalLines, totalLines-end, sourceArg, end+1, min(totalLines, end+maxWindow),
		)
		return WithHints(out, hint)
	}
	return out
}

func applyCandidateAll(base string, hashlineEdits []patch.HashlineOp, edits []patch.EditOp, overrides map[string]string) (string, bool, error) {
	exactOK := true
	cur := base
	if len(hashlineEdits) > 0 {
		var err error
		cur, err = patch.ApplyHashlineEdits(cur, hashlineEdits)
		if err != nil {
			return "", false, err
		}
	}
	if len(edits) > 0 {
		probe := cur
		for _, e := range edits {
			want := e.ExpectCount
			if want <= 0 {
				want = 1
			}
			if e.Search == "" || strings.Count(probe, e.Search) != want {
				exactOK = false
				break
			}
			probe = strings.Replace(probe, e.Search, e.Replace, want)
		}
		var err error
		cur, err = patch.ApplyEdits(cur, edits)
		if err != nil {
			return "", false, err
		}
	}
	if len(overrides) > 0 {
		var err error
		cur, _, err = patch.ApplyParamOverrides(cur, overrides)
		if err != nil {
			return "", exactOK, err
		}
	}
	return cur, exactOK, nil
}
