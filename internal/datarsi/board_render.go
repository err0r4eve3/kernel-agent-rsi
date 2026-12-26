package datarsi

import (
	"fmt"
	"math"
	"slices"
	"strings"
)

// BoardRenderOptions controls terminal formatting for TUI and compact table modes.
type BoardRenderOptions struct {
	Width         int
	Color         bool
	MaxDetail     int
	MaxStepsShown int
	RichColor     bool // terminal supports 256 colors (animation trails only)

	fx *boardFrame // set by BoardMotion.Render; nil renders the static board
}

func normalizeRenderOpts(opts BoardRenderOptions) BoardRenderOptions {
	if opts.Width < 76 {
		if opts.Width <= 0 {
			opts.Width = 112
		} else {
			opts.Width = 76
		}
	}
	if opts.MaxDetail < 0 {
		opts.MaxDetail = 0
	}
	if opts.MaxStepsShown <= 0 {
		opts.MaxStepsShown = 12
	}
	return opts
}

type ansiPalette struct {
	reset, bold, dim string
	green, yellow    string
	red, cyan, blue  string
	fx               *boardFrame // animation context for the current frame; nil = static
}

func makePalette(color bool) ansiPalette {
	if !color {
		return ansiPalette{}
	}
	return ansiPalette{
		reset:  "\x1b[0m",
		bold:   "\x1b[1m",
		dim:    "\x1b[2m",
		red:    "\x1b[31m",
		green:  "\x1b[32m",
		yellow: "\x1b[33m",
		blue:   "\x1b[34m",
		cyan:   "\x1b[36m",
	}
}

func (p ansiPalette) wrap(code, s string) string {
	if code == "" || s == "" {
		return s
	}
	return code + s + p.reset
}

var sparkBlocks = []rune{'▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'}

// RenderBoardTable renders a zero-box, nvtop/htop-style summary header + aligned table.
func RenderBoardTable(suite BoardSuite, opts BoardRenderOptions) string {
	opts = normalizeRenderOpts(opts)
	pal := makePalette(opts.Color)
	pal.fx = opts.fx
	var sb strings.Builder

	sb.WriteString(renderHeaderLine(suite, pal))
	sb.WriteByte('\n')
	if len(suite.Campaigns) == 0 {
		sb.WriteString(pal.wrap(pal.dim, "  (no campaigns matched)\n"))
		return sb.String()
	}

	nameW := clampInt(opts.Width-78, 16, 30)
	noteW := max(14, opts.Width-(6+nameW+7+7+6+11+8+10+8))
	hdr := fmt.Sprintf("%-6s %-*s %7s %7s %6s %11s %-8s %-10s %s",
		"ST", nameW, "CAMPAIGN", "IN-LOOP", "CONFIRM", "QUOTA", "GPU (UTIL)", "RATCHET", "TAPE", "NOTE")
	sb.WriteString(pal.wrap(pal.bold, hdr))
	sb.WriteByte('\n')

	for _, c := range suite.Campaigns {
		sb.WriteString(pal.fx.row(renderTableRow(c, nameW, noteW, pal), c, pal))
		sb.WriteByte('\n')
	}
	return sb.String()
}

// RenderBoardTUI renders a low-attention boxed terminal monitor with portfolio rollup,
// campaign matrix, and focused campaign inspector cards.
func RenderBoardTUI(suite BoardSuite, opts BoardRenderOptions) string {
	opts = normalizeRenderOpts(opts)
	if opts.MaxDetail == 0 {
		opts.MaxDetail = 2
	}
	return renderBoardTUICore(suite, opts, opts.MaxDetail)
}

// RenderBoardTUIWithDetail renders the boxed TUI with an explicit detail card limit (0 = matrix only).
func RenderBoardTUIWithDetail(suite BoardSuite, opts BoardRenderOptions, maxDetail int) string {
	opts = normalizeRenderOpts(opts)
	if maxDetail < 0 {
		maxDetail = 0
	}
	return renderBoardTUICore(suite, opts, maxDetail)
}

func renderBoardTUICore(suite BoardSuite, opts BoardRenderOptions, maxDetail int) string {
	pal := makePalette(opts.Color)
	pal.fx = opts.fx
	w := opts.Width
	var sb strings.Builder

	// Panel 1: Portfolio Rollup Box
	title := fmt.Sprintf(" KARSI TOP · %s ", shortTimestamp(suite.Generated))
	sb.WriteString(boxTop(title, w, pal))
	sb.WriteByte('\n')
	sb.WriteString(boxLine(renderHeaderLine(suite, pal), w, pal))
	sb.WriteByte('\n')
	legend := pal.wrap(pal.dim, "Tape: ") +
		pal.wrap(pal.bold+pal.green, "*") + pal.wrap(pal.dim, " champ  ") +
		pal.wrap(pal.green, "+") + pal.wrap(pal.dim, " pass  ") +
		pal.wrap(pal.dim, ". flat/regr  ") +
		pal.wrap(pal.red, "x") + pal.wrap(pal.dim, " fail/T0  ") +
		pal.wrap(pal.bold+pal.green, "=") + pal.wrap(pal.dim, " confirmed  ") +
		pal.wrap(pal.bold+pal.red, "!") + pal.wrap(pal.dim, " flip  ") +
		pal.wrap(pal.cyan, "~") + pal.wrap(pal.dim, " running")
	sb.WriteString(boxLine(legend, w, pal))
	sb.WriteByte('\n')
	sb.WriteString(boxBottom(w, pal))
	sb.WriteByte('\n')

	if len(suite.Campaigns) == 0 {
		sb.WriteString(boxTop(" Campaigns ", w, pal) + "\n")
		sb.WriteString(boxLine(pal.wrap(pal.dim, "No campaigns found in ledger(s)."), w, pal) + "\n")
		sb.WriteString(boxBottom(w, pal) + "\n")
		return sb.String()
	}

	// Panel 2: Campaign Matrix Box
	innerW := w - 4
	nameW := clampInt(innerW-76, 16, 28)
	noteW := max(12, innerW-(6+nameW+7+7+6+11+8+10+8))
	sb.WriteString(boxTop(fmt.Sprintf(" Campaigns (%d) ", len(suite.Campaigns)), w, pal) + "\n")
	tblHdr := fmt.Sprintf("%-6s %-*s %7s %7s %6s %11s %-8s %-10s %s",
		"ST", nameW, "CAMPAIGN", "IN-LOOP", "CONFIRM", "QUOTA", "GPU (UTIL)", "RATCHET", "TAPE", "NOTE")
	sb.WriteString(boxLine(pal.wrap(pal.bold, clipVis(tblHdr, innerW)), w, pal) + "\n")
	sb.WriteString(boxSep(w, pal) + "\n")
	for _, c := range suite.Campaigns {
		row := renderTableRow(c, nameW, noteW, pal)
		sb.WriteString(pal.fx.row(boxLine(row, w, pal), c, pal) + "\n")
	}
	sb.WriteString(boxBottom(w, pal) + "\n")

	// Panel 3: Focused Campaign Inspectors
	focused := selectFocusedCampaigns(suite.Campaigns, maxDetail)
	for _, c := range focused {
		renderInspectorBox(&sb, c, w, opts.MaxStepsShown, pal)
	}
	return sb.String()
}

func renderHeaderLine(suite BoardSuite, pal ansiPalette) string {
	r := suite.Rollup
	counts := fmt.Sprintf("%d total", r.TotalCampaigns)
	var parts []string
	if r.ActiveCampaigns > 0 {
		parts = append(parts, pal.wrap(pal.bold+pal.cyan, fmt.Sprintf("%d RUN", r.ActiveCampaigns)))
	}
	if r.ConfirmedCampaigns > 0 {
		parts = append(parts, pal.wrap(pal.bold+pal.green, fmt.Sprintf("%d OK", r.ConfirmedCampaigns)))
	}
	if r.StallCampaigns > 0 {
		parts = append(parts, pal.wrap(pal.bold+pal.yellow, fmt.Sprintf("%d WARN", r.StallCampaigns)))
	}
	if r.FlipCampaigns > 0 {
		parts = append(parts, pal.wrap(pal.bold+pal.red, fmt.Sprintf("%d FLIP", r.FlipCampaigns)))
	}
	other := r.TotalCampaigns - (r.ActiveCampaigns + r.ConfirmedCampaigns + r.StallCampaigns + r.FlipCampaigns)
	if other > 0 {
		parts = append(parts, pal.wrap(pal.dim, fmt.Sprintf("%d DONE", other)))
	}
	if len(parts) > 0 {
		counts += " (" + strings.Join(parts, ", ") + ")"
	}

	inLoop := formatSpeedup(r.InLoopGeomean)
	conf := formatSpeedup(r.ConfirmedGeomean)
	confColored := pal.wrap(pal.bold+pal.green, conf)
	if r.FlipCampaigns > 0 {
		confColored = pal.wrap(pal.bold+pal.yellow, conf)
	} else if r.ConfirmedCampaigns == 0 {
		confColored = pal.wrap(pal.dim, "—")
	}
	alertStr := pal.wrap(pal.dim, "0")
	if r.AlertCount > 0 {
		col := pal.yellow
		if r.FlipCampaigns > 0 {
			col = pal.bold + pal.red
		}
		alertStr = pal.wrap(col, fmt.Sprintf("%d", r.AlertCount))
	}
	return fmt.Sprintf("Campaigns: %s  │  Confirmed: %s  In-Loop: %s  │  GPU: %s  │  Alerts: %s",
		counts, confColored, pal.wrap(pal.bold, inLoop), formatDurationSec(r.TotalGPUSeconds), alertStr)
}

func renderTableRow(c CampaignBoard, nameW, noteW int, pal ansiPalette) string {
	badge := pal.fx.badge(c, pal)
	name := padRightVis(clipVis(c.CampaignID, nameW), nameW)
	inLoop := padLeftVis(formatSpeedup(c.InLoopSpeedup), 7)
	if c.InLoopSpeedup >= 1.05 {
		inLoop = pal.wrap(pal.bold, inLoop)
	}
	conf := formatConfirmCell(c, 7, pal)
	quota := padLeftVis(formatQuotaShort(c.Budget, len(c.Steps)), 6)
	util := clampFloat(c.GPUUtilPct, 0, 100)
	gpuUtil := padLeftVis(fmt.Sprintf("%s (%2.0f%%)", formatDurationSec(c.Budget.UsedGPUSeconds), util), 11)
	spark := padRightVis(renderRatchetSparkline(c.Steps, 8, pal), 8)
	tape := padRightVis(renderStepTape(c.Steps, 10, pal), 10)
	note := clipVis(c.Note, noteW)
	if c.Status == BoardStatusFlip {
		note = pal.wrap(pal.red, note)
	} else if c.Status == BoardStatusStall {
		note = pal.wrap(pal.yellow, note)
	} else if len(c.Alerts) == 0 {
		note = pal.wrap(pal.dim, note)
	}
	return fmt.Sprintf("%s %s %s %s %s %s %s %s %s",
		badge, name, inLoop, conf, quota, gpuUtil, spark, tape, note)
}

func renderInspectorBox(sb *strings.Builder, c CampaignBoard, w, maxSteps int, pal ansiPalette) {
	innerW := w - 4
	head := fmt.Sprintf(" Inspector · %s %s ", clipVis(c.CampaignID, max(16, w-30)), plainStatusTag(c.Status))
	if b := pal.fx.banner(c); b != "" && visWidth(head+b) <= w-4 {
		head += b
	}
	sb.WriteString(pal.fx.border(boxTop(head, w, pal), c, pal) + "\n")

	// Row 1: Gauges (Quota, GPU, Wall, Util)
	gLine := renderBudgetLine(c, pal)
	sb.WriteString(boxLine(clipVis(gLine, innerW), w, pal) + "\n")

	// Row 2: Champion + Hardware Telemetry + Headroom
	champLine := renderChampionTelemetryLine(c, pal)
	sb.WriteString(boxLine(clipVis(champLine, innerW), w, pal) + "\n")

	// Row 3: Shape Speedup Strip (when cases exist)
	if len(c.Cases) > 0 {
		shapeLine := renderShapeStripLine(c, pal)
		sb.WriteString(boxLine(clipVis(shapeLine, innerW), w, pal) + "\n")
	}

	// Row 4+: Step Bars
	if len(c.Steps) > 0 {
		sb.WriteString(boxSep(w, pal) + "\n")
		steps := c.Steps
		if len(steps) > maxSteps {
			omit := len(steps) - maxSteps
			sb.WriteString(boxLine(pal.wrap(pal.dim, fmt.Sprintf("... (%d earlier submissions omitted)", omit)), w, pal) + "\n")
			steps = steps[omit:]
		}
		maxSpd := stepBarScale(c)
		barW := clampInt(innerW-46, 10, 28)
		for _, st := range steps {
			line := renderStepBarLine(st, maxSpd, barW, innerW, pal)
			sb.WriteString(pal.fx.stepRow(boxLine(line, w, pal), c, st, pal) + "\n")
		}
	}

	// Bottom: Plain-language Alerts (if any)
	if len(c.Alerts) > 0 {
		sb.WriteString(boxSep(w, pal) + "\n")
		for _, al := range c.Alerts {
			col := pal.yellow
			if c.Status == BoardStatusFlip {
				col = pal.bold + pal.red
			}
			msg := pal.wrap(col, "! "+clipVis(al, innerW-2))
			sb.WriteString(boxLine(msg, w, pal) + "\n")
		}
	}
	sb.WriteString(boxBottom(w, pal) + "\n")
}

func renderBudgetLine(c CampaignBoard, pal ansiPalette) string {
	b := c.Budget
	var parts []string
	if b.MaxSubmissions > 0 {
		g := renderGauge(float64(b.UsedSubmissions), float64(b.MaxSubmissions), 8, pal)
		extra := ""
		if b.FreePromotions > 0 || b.T0Exempted > 0 {
			extra = fmt.Sprintf(" (+%d free)", b.FreePromotions+b.T0Exempted)
		}
		parts = append(parts, fmt.Sprintf("Quota %s %d/%d%s", g, b.UsedSubmissions, b.MaxSubmissions, extra))
	} else {
		parts = append(parts, fmt.Sprintf("Subs %d", len(c.Steps)))
	}
	if b.MaxGPUSeconds > 0 {
		g := renderGauge(b.UsedGPUSeconds, b.MaxGPUSeconds, 8, pal)
		parts = append(parts, fmt.Sprintf("GPU %s %s/%s", g, formatDurationSec(b.UsedGPUSeconds), formatDurationSec(b.MaxGPUSeconds)))
	} else {
		parts = append(parts, fmt.Sprintf("GPU %s", formatDurationSec(b.UsedGPUSeconds)))
	}
	if b.MaxWallSeconds > 0 {
		g := renderGauge(b.UsedWallSeconds, b.MaxWallSeconds, 8, pal)
		parts = append(parts, fmt.Sprintf("Wall %s %s/%s", g, formatDurationSec(b.UsedWallSeconds), formatDurationSec(b.MaxWallSeconds)))
	} else if c.SpanSeconds > 0 {
		parts = append(parts, fmt.Sprintf("Span %s", formatDurationSec(c.SpanSeconds)))
	}
	parts = append(parts, fmt.Sprintf("Util %.0f%%", clampFloat(c.GPUUtilPct, 0, 100)))
	return strings.Join(parts, "  │  ")
}

func renderChampionTelemetryLine(c CampaignBoard, pal ansiPalette) string {
	champ := c.ChampionID
	if champ == "" {
		champ = "baseline"
	} else if idx := strings.LastIndex(champ, "-s"); idx > 0 && idx+2 < len(champ) {
		champ = champ[idx+1:]
	}
	var parts []string
	parts = append(parts, fmt.Sprintf("Champ: %s", pal.wrap(pal.bold, champ)))
	parts = append(parts, fmt.Sprintf("In-Loop: %s", pal.wrap(pal.bold, formatSpeedup(c.InLoopSpeedup))))
	switch c.ConfirmStatus {
	case "CONFIRMED":
		parts = append(parts, "Confirmed: "+pal.wrap(pal.bold+pal.green, formatSpeedup(c.ConfirmedSpeedup)))
	case "NOT_CONFIRMED":
		parts = append(parts, "Confirmed: "+pal.wrap(pal.bold+pal.red, "FLIP (1.000x)"))
	default:
		parts = append(parts, "Confirmed: "+pal.wrap(pal.dim, "pending"))
	}
	if c.HeadroomPct >= 1.5 && c.OracleSpeedup > c.InLoopSpeedup {
		parts = append(parts, fmt.Sprintf("Oracle: %s (+%.1f%%)", formatSpeedup(c.OracleSpeedup), c.HeadroomPct))
	}
	k := c.Kernel
	if k.NumRegs > 0 || k.GPUEventUs > 0 || k.SharedBytes > 0 || k.NumSpills > 0 {
		var kp []string
		if k.GPUEventUs > 0 {
			kp = append(kp, fmt.Sprintf("%.1fus", k.GPUEventUs))
		}
		if k.NumRegs > 0 {
			kp = append(kp, fmt.Sprintf("regs=%d", k.NumRegs))
		}
		if k.NumSpills > 0 {
			kp = append(kp, pal.wrap(pal.red, fmt.Sprintf("spills=%d", k.NumSpills)))
		}
		if k.SharedBytes > 0 {
			kp = append(kp, fmt.Sprintf("LDS=%dB", k.SharedBytes))
		}
		parts = append(parts, "Kernel: "+strings.Join(kp, " "))
	}
	return strings.Join(parts, "  │  ")
}

func renderShapeStripLine(c CampaignBoard, pal ansiPalette) string {
	vals := make([]float64, len(c.Cases))
	for i, b := range c.Cases {
		vals[i] = b.Speedup
	}
	sorted := slices.Clone(vals)
	slices.Sort(sorted)
	med := sorted[len(sorted)/2]

	// Sample up to 24 shape blocks so large 37-shape suites fit cleanly on one line.
	sampled := sampleFloats(vals, 24)
	minV, maxV := c.MinCaseSpeedup, max(c.MaxCaseSpeedup, 1.2)
	var strip strings.Builder
	for _, v := range sampled {
		ch := sparkRune(v, min(minV, 0.9), maxV)
		s := string(ch)
		switch {
		case v < 0.98:
			s = pal.wrap(pal.red, s)
		case v >= 1.20:
			s = pal.wrap(pal.green, s)
		default:
			s = pal.wrap(pal.dim, s)
		}
		strip.WriteString(s)
	}
	regr := pal.wrap(pal.dim, "0 regr")
	if c.RegressedCases > 0 {
		regr = pal.wrap(pal.red, fmt.Sprintf("%d regr", c.RegressedCases))
	}
	return fmt.Sprintf("Shapes (%d): %s  min %.2fx · med %.2fx · max %.2fx (%s)",
		len(c.Cases), strip.String(), c.MinCaseSpeedup, med, c.MaxCaseSpeedup, regr)
}

func renderStepBarLine(st BoardStep, maxSpd float64, barW, innerW int, pal ansiPalette) string {
	pChar := "Q"
	switch st.Purpose {
	case "score":
		pChar = "S"
	case "ablate":
		pChar = "A"
	case "confirm":
		pChar = "C"
	}
	spdStr := "   —   "
	if st.Speedup > 0 {
		spdStr = fmt.Sprintf("%6.2fx", st.Speedup)
	}
	bar := ""
	if st.Kind == "pending" {
		bar = pal.fx.pendingBar(barW, pal)
	}
	if bar == "" {
		bar = renderSpeedupBar(st.barValue(), maxSpd, barW, st.Kind, st.barSpeedup > 0, pal)
	}
	gpu := fmt.Sprintf("%5.1fs", st.GPUSeconds)
	sym, tagCol := stepTapeCharAndColor(st.Kind, pal)
	tag := pal.wrap(tagCol, sym+" "+st.Tag)
	line := fmt.Sprintf("#%02d %s %s  %s  %s  %s", st.Seq, pChar, spdStr, bar, pal.wrap(pal.dim, gpu), tag)
	return clipVis(line, innerW)
}

func renderSpeedupBar(spd, maxSpd float64, width int, kind string, moving bool, pal ansiPalette) string {
	if width <= 0 {
		return ""
	}
	filled, tip := 0, ""
	if spd > 0 && maxSpd > 0.5 {
		// Log scale centered from 0.75x to maxSpd so 1.0x -> 26x and 1.0x -> 1.5x both read clearly.
		lo := math.Log(0.75)
		hi := math.Log(max(maxSpd, 1.25))
		cur := math.Log(max(spd, 0.75))
		ratio := clampFloat((cur-lo)/(hi-lo), 0, 1)
		filled, tip = pal.fx.barCells(ratio, width, moving)
		if filled == 0 && tip == "" {
			filled = 1
		}
	}
	fillStr := strings.Repeat("█", filled) + tip
	emptyStr := pal.wrap(pal.dim, strings.Repeat("░", max(0, width-visWidth(fillStr))))
	switch kind {
	case "champ", "confirm_ok":
		fillStr = pal.wrap(pal.bold+pal.green, fillStr)
	case "gain", "quick_ok":
		fillStr = pal.wrap(pal.green, fillStr)
	case "fail", "t0", "confirm_fail":
		if fillStr == "" {
			return pal.wrap(pal.red, "▏") + pal.wrap(pal.dim, strings.Repeat("░", max(0, width-1)))
		}
		fillStr = pal.wrap(pal.red, fillStr)
	case "pending":
		fillStr = pal.wrap(pal.cyan, fillStr)
	default:
		fillStr = pal.wrap(pal.dim, fillStr)
	}
	return fillStr + emptyStr
}

func selectFocusedCampaigns(camps []CampaignBoard, maxDetail int) []CampaignBoard {
	if maxDetail <= 0 || len(camps) == 0 {
		return nil
	}
	if len(camps) <= maxDetail {
		return camps
	}
	idx := make([]int, len(camps))
	for i := range idx {
		idx[i] = i
	}
	priority := func(st string) int {
		switch st {
		case BoardStatusRunning:
			return 0
		case BoardStatusFlip:
			return 1
		case BoardStatusStall:
			return 2
		case BoardStatusConfirmed:
			return 3
		default:
			return 4
		}
	}
	slices.SortStableFunc(idx, func(a, b int) int {
		pa, pb := priority(camps[a].Status), priority(camps[b].Status)
		if pa != pb {
			return pa - pb
		}
		if camps[a].DisplaySpeedup != camps[b].DisplaySpeedup {
			if camps[a].DisplaySpeedup > camps[b].DisplaySpeedup {
				return -1
			}
			return 1
		}
		return a - b
	})
	chosen := idx[:maxDetail]
	slices.Sort(chosen)
	out := make([]CampaignBoard, 0, len(chosen))
	for _, i := range chosen {
		out = append(out, camps[i])
	}
	return out
}
