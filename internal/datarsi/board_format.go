package datarsi

import (
	"fmt"
	"math"
	"strings"
	"unicode"
)

func renderGauge(used, limit float64, width int, pal ansiPalette) string {
	if limit <= 0 || width <= 0 {
		return ""
	}
	ratio := clampFloat(used/limit, 0, 1)
	filled := int(math.Round(ratio * float64(width)))
	col := pal.green
	if ratio >= 0.90 {
		col = pal.red
	} else if ratio >= 0.70 {
		col = pal.yellow
	}
	return "[" + pal.wrap(col, strings.Repeat("█", filled)) + pal.wrap(pal.dim, strings.Repeat("░", width-filled)) + "]"
}

func renderRatchetSparkline(steps []BoardStep, maxWidth int, pal ansiPalette) string {
	if len(steps) == 0 || maxWidth <= 0 {
		return pal.wrap(pal.dim, "—")
	}
	vals := make([]float64, len(steps))
	minV, maxV := 1.0, 1.05
	for i, s := range steps {
		v := s.RatchetSpeedup
		if v <= 0 {
			v = 1.0
		}
		vals[i] = v
		if v > maxV {
			maxV = v
		}
	}
	sampled := sampleFloats(vals, maxWidth)
	var sb strings.Builder
	for _, v := range sampled {
		ch := string(sparkRune(v, minV, maxV))
		if v > 1.005 {
			sb.WriteString(pal.wrap(pal.green, ch))
		} else {
			sb.WriteString(pal.wrap(pal.dim, ch))
		}
	}
	return sb.String()
}

func renderStepTape(steps []BoardStep, maxWidth int, pal ansiPalette) string {
	if len(steps) == 0 || maxWidth <= 0 {
		return pal.wrap(pal.dim, "—")
	}
	slice := steps
	prefix := ""
	if len(slice) > maxWidth {
		prefix = pal.wrap(pal.dim, "…")
		slice = slice[len(slice)-(maxWidth-1):]
	}
	var sb strings.Builder
	sb.WriteString(prefix)
	for _, s := range slice {
		ch, col := stepTapeCharAndColor(s.Kind, pal)
		sb.WriteString(pal.wrap(col, ch))
	}
	return sb.String()
}

func stepTapeCharAndColor(kind string, pal ansiPalette) (string, string) {
	switch kind {
	case "champ":
		return "*", pal.bold + pal.green
	case "gain", "quick_ok":
		return "+", pal.green
	case "confirm_ok":
		return "=", pal.bold + pal.green
	case "confirm_fail":
		return "!", pal.bold + pal.red
	case "fail", "t0":
		return "x", pal.red
	case "pending":
		return "~", pal.cyan
	default:
		return ".", pal.dim
	}
}

func sparkRune(val, lo, hi float64) rune {
	if hi <= lo+1e-9 {
		return sparkBlocks[0]
	}
	ratio := clampFloat((val-lo)/(hi-lo), 0, 1)
	idx := int(math.Round(ratio * float64(len(sparkBlocks)-1)))
	return sparkBlocks[clampInt(idx, 0, len(sparkBlocks)-1)]
}

func sampleFloats(vals []float64, maxWidth int) []float64 {
	if len(vals) <= maxWidth || maxWidth <= 0 {
		return vals
	}
	out := make([]float64, maxWidth)
	for i := 0; i < maxWidth; i++ {
		pos := int(math.Round(float64(i) * float64(len(vals)-1) / float64(maxWidth-1)))
		out[i] = vals[clampInt(pos, 0, len(vals)-1)]
	}
	return out
}

func formatStatusBadge(status string, pal ansiPalette) string {
	switch status {
	case BoardStatusRunning:
		return pal.wrap(pal.bold+pal.cyan, "[RUN ]")
	case BoardStatusConfirmed:
		return pal.wrap(pal.bold+pal.green, "[OK  ]")
	case BoardStatusFlip:
		return pal.wrap(pal.bold+pal.red, "[FLIP]")
	case BoardStatusStall:
		return pal.wrap(pal.bold+pal.yellow, "[WARN]")
	case BoardStatusIdle:
		return pal.wrap(pal.dim, "[WAIT]")
	default:
		return pal.wrap(pal.blue, "[DONE]")
	}
}

func plainStatusTag(status string) string {
	switch status {
	case BoardStatusRunning:
		return "[RUN]"
	case BoardStatusConfirmed:
		return "[OK]"
	case BoardStatusFlip:
		return "[FLIP]"
	case BoardStatusStall:
		return "[WARN]"
	case BoardStatusIdle:
		return "[WAIT]"
	default:
		return "[DONE]"
	}
}

func formatConfirmCell(c CampaignBoard, width int, pal ansiPalette) string {
	switch c.ConfirmStatus {
	case "CONFIRMED":
		return pal.wrap(pal.green, padLeftVis(formatSpeedup(c.ConfirmedSpeedup), width))
	case "NOT_CONFIRMED":
		return pal.wrap(pal.bold+pal.red, padLeftVis("FLIP", width))
	default:
		return pal.wrap(pal.dim, padLeftVis("—", width))
	}
}

func formatQuotaShort(b BoardBudget, totalSteps int) string {
	if b.HasContract && b.MaxSubmissions > 0 {
		return fmt.Sprintf("%d/%d", b.UsedSubmissions, b.MaxSubmissions)
	}
	return fmt.Sprintf("%d", totalSteps)
}

func formatSpeedup(spd float64) string {
	if spd <= 0 {
		return "—"
	}
	return fmt.Sprintf("%.3fx", spd)
}

func formatDurationSec(sec float64) string {
	if sec < 60 {
		return fmt.Sprintf("%.0fs", sec)
	}
	m := int(sec) / 60
	s := int(sec) % 60
	if m < 60 {
		return fmt.Sprintf("%dm%02ds", m, s)
	}
	h := m / 60
	m = m % 60
	return fmt.Sprintf("%dh%02dm", h, m)
}

func shortTimestamp(ts string) string {
	if len(ts) >= 19 {
		// byte-cut: an RFC 3339 time is ASCII
		return strings.ReplaceAll(ts[:19], "T", " ") + "Z"
	}
	return ts
}

func boxTop(title string, width int, pal ansiPalette) string {
	tw := visWidth(title)
	rem := max(0, width-2-tw)
	left := min(2, rem)
	right := rem - left
	return pal.wrap(pal.dim, "╭"+strings.Repeat("─", left)) +
		pal.wrap(pal.bold, title) +
		pal.wrap(pal.dim, strings.Repeat("─", right)+"╮")
}

func boxSep(width int, pal ansiPalette) string {
	return pal.wrap(pal.dim, "├"+strings.Repeat("─", max(0, width-2))+"┤")
}

func boxBottom(width int, pal ansiPalette) string {
	return pal.wrap(pal.dim, "╰"+strings.Repeat("─", max(0, width-2))+"╯")
}

func boxLine(content string, width int, pal ansiPalette) string {
	inner := max(0, width-4)
	clipped := clipVis(content, inner)
	padded := padRightVis(clipped, inner)
	border := pal.wrap(pal.dim, "│")
	return border + " " + padded + " " + border
}

// visWidth measures terminal column width while ignoring ANSI CSI sequences.
func visWidth(s string) int {
	w := 0
	inEsc := false
	for i := 0; i < len(s); {
		if s[i] == '\x1b' {
			inEsc = true
			i++
			continue
		}
		if inEsc {
			if (s[i] >= 'A' && s[i] <= 'Z') || (s[i] >= 'a' && s[i] <= 'z') {
				inEsc = false
			}
			i++
			continue
		}
		r, size := decodeRuneInString(s[i:])
		w += runeColWidth(r)
		i += size
	}
	return w
}

func decodeRuneInString(s string) (rune, int) {
	for _, r := range s {
		return r, len(string(r))
	}
	return 0, 0
}

func runeColWidth(r rune) int {
	if r < 0x20 || (r >= 0x7f && r < 0xa0) {
		return 0
	}
	if unicode.Is(unicode.Mn, r) || unicode.Is(unicode.Me, r) || unicode.Is(unicode.Cf, r) {
		return 0
	}
	if (r >= 0x1100 && r <= 0x115f) ||
		(r >= 0x2e80 && r <= 0x303e) ||
		(r >= 0x3040 && r <= 0x33bf) ||
		(r >= 0x3400 && r <= 0x4dbf) ||
		(r >= 0x4e00 && r <= 0xa4cf) ||
		(r >= 0xac00 && r <= 0xd7a3) ||
		(r >= 0xf900 && r <= 0xfaff) ||
		(r >= 0xfe10 && r <= 0xfe6f) ||
		(r >= 0xff01 && r <= 0xff60) ||
		(r >= 0xffe0 && r <= 0xffe6) ||
		(r >= 0x1f300 && r <= 0x1faff) ||
		(r >= 0x20000 && r <= 0x3fffd) {
		return 2
	}
	return 1
}

func padRightVis(s string, target int) string {
	vw := visWidth(s)
	if vw >= target {
		return s
	}
	return s + strings.Repeat(" ", target-vw)
}

func padLeftVis(s string, target int) string {
	vw := visWidth(s)
	if vw >= target {
		return s
	}
	return strings.Repeat(" ", target-vw) + s
}

func clipVis(s string, maxCols int) string {
	if maxCols <= 0 {
		return ""
	}
	if visWidth(s) <= maxCols {
		return s
	}
	var sb strings.Builder
	cols := 0
	inEsc := false
	sawEsc := false
	limit := max(0, maxCols-1)
	for i := 0; i < len(s); {
		if s[i] == '\x1b' {
			inEsc = true
			sawEsc = true
			sb.WriteByte(s[i])
			i++
			continue
		}
		if inEsc {
			sb.WriteByte(s[i])
			if (s[i] >= 'A' && s[i] <= 'Z') || (s[i] >= 'a' && s[i] <= 'z') {
				inEsc = false
			}
			i++
			continue
		}
		r, size := decodeRuneInString(s[i:])
		rw := runeColWidth(r)
		if cols+rw > limit {
			break
		}
		sb.WriteRune(r)
		cols += rw
		i += size
	}
	if sawEsc {
		sb.WriteString("\x1b[0m")
	}
	if maxCols >= 1 && cols < maxCols {
		sb.WriteRune('…')
	}
	return sb.String()
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func clampFloat(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
