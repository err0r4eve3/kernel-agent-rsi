package patch

import (
	"fmt"
	"hash/fnv"
	"sort"
	"strconv"
	"strings"
)

// unambiguousAlphabet omits 0/O/1/I to minimize weak-model transcription errors.
const unambiguousAlphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

// ComputeLineHash returns a compact 2-char content fingerprint for a single source line.
func ComputeLineHash(line string) string {
	h := fnv.New32a()
	_, _ = h.Write([]byte(strings.TrimSpace(line)))
	v := h.Sum32()
	a := unambiguousAlphabet[v&31]
	b := unambiguousAlphabet[(v>>5)&31]
	return string([]byte{a, b})
}

// FormatHashlines renders source lines in `[startLine, endLine]` (1-based inclusive)
// prefixed with `<line>#<hash>| ` anchors for weak-model editing.
func FormatHashlines(source string, startLine, endLine int) string {
	lines := strings.Split(source, "\n")
	if len(lines) == 0 {
		return ""
	}
	if startLine <= 0 {
		startLine = 1
	}
	if endLine <= 0 || endLine > len(lines) {
		endLine = len(lines)
	}
	if startLine > endLine {
		return ""
	}
	var b strings.Builder
	for ln := startLine; ln <= endLine; ln++ {
		raw := lines[ln-1]
		fmt.Fprintf(&b, "%d#%s| %s", ln, ComputeLineHash(raw), raw)
		if ln < endLine {
			b.WriteByte('\n')
		}
	}
	return b.String()
}

// HashlineOp describes one content-hash-anchored edit against the original snapshot.
type HashlineOp struct {
	Op        string `json:"op"` // "swap" | "replace" | "del" | "ins_after" | "ins_before"
	StartLine int    `json:"start_line"`
	StartHash string `json:"start_hash"`
	EndLine   int    `json:"end_line,omitempty"` // optional for replace/del; defaults to StartLine
	EndHash   string `json:"end_hash,omitempty"`
	Content   string `json:"content,omitempty"` // replacement or inserted text
}

// ParseHashlineAnchor parses anchors like "42#VK" or "42:VK" into (line, hash).
func ParseHashlineAnchor(anchor string) (int, string, error) {
	s := strings.TrimSpace(anchor)
	sep := strings.IndexAny(s, "#:")
	if sep <= 0 || sep >= len(s)-1 {
		return 0, "", fmt.Errorf("invalid hashline anchor %q (want LINE#HASH)", anchor)
	}
	ln, err := strconv.Atoi(strings.TrimSpace(s[:sep]))
	if err != nil || ln <= 0 {
		return 0, "", fmt.Errorf("invalid line number in anchor %q", anchor)
	}
	hash := strings.ToUpper(strings.TrimSpace(s[sep+1:]))
	if len(hash) != 2 {
		return 0, "", fmt.Errorf("invalid hash length in anchor %q (want 2 chars)", anchor)
	}
	return ln, hash, nil
}

func findNearbyHash(lines []string, targetLine int, wantHash string) int {
	lo := targetLine - 15
	if lo < 1 {
		lo = 1
	}
	hi := targetLine + 15
	if hi > len(lines) {
		hi = len(lines)
	}
	bestDist := 1 << 30
	bestLine := 0
	for ln := lo; ln <= hi; ln++ {
		if ln == targetLine {
			continue
		}
		if ComputeLineHash(lines[ln-1]) == wantHash {
			d := ln - targetLine
			if d < 0 {
				d = -d
			}
			if d < bestDist {
				bestDist = d
				bestLine = ln
			}
		}
	}
	return bestLine
}

func verifyAnchor(lines []string, line int, wantHash string) error {
	if line < 1 || line > len(lines) {
		return fmt.Errorf("line %d out of range [1, %d]", line, len(lines))
	}
	want := strings.ToUpper(strings.TrimSpace(wantHash))
	if want == "" {
		return fmt.Errorf("line %d: missing anchor hash", line)
	}
	actual := ComputeLineHash(lines[line-1])
	if actual != want {
		if hint := findNearbyHash(lines, line, want); hint > 0 {
			return fmt.Errorf("line %d: hash mismatch (expected %s, actual %s; hint: hash %s found at line %d)", line, want, actual, want, hint)
		}
		return fmt.Errorf("line %d: hash mismatch (expected %s, actual %s)", line, want, actual)
	}
	return nil
}

// ApplyHashlineEdits validates every anchor against the original snapshot, rejects
// overlapping spans and stale hashes loudly, and applies edits atomically bottom-up.
func ApplyHashlineEdits(source string, ops []HashlineOp) (string, error) {
	if len(ops) == 0 {
		return "", fmt.Errorf("no hashline edits provided")
	}
	lines := strings.Split(source, "\n")

	type normOp struct {
		idx   int
		op    string
		start int
		end   int
		text  []string
	}
	norm := make([]normOp, 0, len(ops))

	for i, raw := range ops {
		kind := strings.ToLower(strings.TrimSpace(raw.Op))
		if kind == "" {
			return "", fmt.Errorf("hashline_edit[%d]: empty op", i)
		}
		if raw.StartLine == 0 && strings.ContainsAny(raw.StartHash, "#:") {
			ln, h, perr := ParseHashlineAnchor(raw.StartHash)
			if perr != nil {
				return "", fmt.Errorf("hashline_edit[%d]: %w", i, perr)
			}
			raw.StartLine, raw.StartHash = ln, h
		}
		if raw.EndLine == 0 && strings.ContainsAny(raw.EndHash, "#:") {
			ln, h, perr := ParseHashlineAnchor(raw.EndHash)
			if perr != nil {
				return "", fmt.Errorf("hashline_edit[%d]: %w", i, perr)
			}
			raw.EndLine, raw.EndHash = ln, h
		}
		if err := verifyAnchor(lines, raw.StartLine, raw.StartHash); err != nil {
			return "", fmt.Errorf("hashline_edit[%d]: %w", i, err)
		}
		endLine := raw.EndLine
		if endLine == 0 {
			endLine = raw.StartLine
		}
		if kind == "replace" || kind == "del" || kind == "swap" {
			if endLine < raw.StartLine {
				return "", fmt.Errorf("hashline_edit[%d]: end_line %d < start_line %d", i, endLine, raw.StartLine)
			}
			if raw.EndLine > 0 && raw.EndLine != raw.StartLine {
				eh := raw.EndHash
				if eh == "" {
					return "", fmt.Errorf("hashline_edit[%d]: end_hash required for multi-line %s", i, kind)
				}
				if err := verifyAnchor(lines, endLine, eh); err != nil {
					return "", fmt.Errorf("hashline_edit[%d]: %w", i, err)
				}
			}
		} else if kind != "ins_after" && kind != "ins_before" {
			return "", fmt.Errorf("hashline_edit[%d]: unsupported op %q", i, raw.Op)
		} else {
			if raw.EndLine < 0 || (raw.EndLine != 0 && raw.EndLine != raw.StartLine) {
				return "", fmt.Errorf("hashline_edit[%d]: %s cannot have end_line %d (start_line=%d)", i, kind, raw.EndLine, raw.StartLine)
			}
			endLine = raw.StartLine
		}

		var contentLines []string
		if kind != "del" {
			contentLines = strings.Split(raw.Content, "\n")
		}
		norm = append(norm, normOp{
			idx:   i,
			op:    kind,
			start: raw.StartLine,
			end:   endLine,
			text:  contentLines,
		})
	}

	// Reject overlapping mutating spans (allow distinct ins_before/ins_after on separate anchors).
	sorted := make([]normOp, len(norm))
	copy(sorted, norm)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].start != sorted[j].start {
			return sorted[i].start < sorted[j].start
		}
		if sorted[i].end != sorted[j].end {
			return sorted[i].end < sorted[j].end
		}
		return sorted[i].op < sorted[j].op
	})
	for i := 1; i < len(sorted); i++ {
		prev := sorted[i-1]
		cur := sorted[i]
		prevIsIns := prev.op == "ins_after" || prev.op == "ins_before"
		curIsIns := cur.op == "ins_after" || cur.op == "ins_before"
		if prevIsIns && curIsIns {
			if prev.start == cur.start && prev.op == cur.op {
				return "", fmt.Errorf("hashline_edit[%d] and [%d]: conflicting insert on line %d (%s)", prev.idx, cur.idx, cur.start, cur.op)
			}
			continue
		}
		if cur.start <= prev.end {
			return "", fmt.Errorf("hashline_edit[%d] and [%d]: overlapping spans [%d,%d] and [%d,%d]", prev.idx, cur.idx, prev.start, prev.end, cur.start, cur.end)
		}
	}

	// Apply bottom-up so earlier line indices remain valid.
	// On the same line, run ins_after before ins_before so ins_after targets the original line.
	sort.Slice(norm, func(i, j int) bool {
		if norm[i].start != norm[j].start {
			return norm[i].start > norm[j].start
		}
		if norm[i].op != norm[j].op {
			if norm[i].op == "ins_after" && norm[j].op == "ins_before" {
				return true
			}
			if norm[i].op == "ins_before" && norm[j].op == "ins_after" {
				return false
			}
		}
		return norm[i].idx > norm[j].idx
	})
	out := append([]string(nil), lines...)
	for _, n := range norm {
		sIdx := n.start - 1
		eIdx := n.end // exclusive end for slice [sIdx:eIdx]
		switch n.op {
		case "swap", "replace":
			next := make([]string, 0, len(out)-(eIdx-sIdx)+len(n.text))
			next = append(next, out[:sIdx]...)
			next = append(next, n.text...)
			next = append(next, out[eIdx:]...)
			out = next
		case "del":
			next := make([]string, 0, len(out)-(eIdx-sIdx))
			next = append(next, out[:sIdx]...)
			next = append(next, out[eIdx:]...)
			out = next
		case "ins_after":
			pos := sIdx + 1
			next := make([]string, 0, len(out)+len(n.text))
			next = append(next, out[:pos]...)
			next = append(next, n.text...)
			next = append(next, out[pos:]...)
			out = next
		case "ins_before":
			pos := sIdx
			next := make([]string, 0, len(out)+len(n.text))
			next = append(next, out[:pos]...)
			next = append(next, n.text...)
			next = append(next, out[pos:]...)
			out = next
		}
	}
	return strings.Join(out, "\n"), nil
}
