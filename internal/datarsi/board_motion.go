package datarsi

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
)

const (
	motionTween      = 600 * time.Millisecond  // gauges, counters and bars ease to new values
	motionStagger    = 35 * time.Millisecond   // delay between neighbouring bars on first paint
	motionSweepPass  = 900 * time.Millisecond  // one highlight pass over a row
	motionSweepTotal = 2 * motionSweepPass     // a new champion gets two passes
	motionFlipTotal  = 1500 * time.Millisecond // a failed confirmation pulses at 2 Hz
	motionBanner     = 5 * time.Second         // "NEW BEST" title on the inspector card
	motionSpinStep   = 80 * time.Millisecond
	motionMaxStagger = 12
)

var spinnerRunes = []rune("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")
var partialBlocks = []rune(" ▏▎▍▌▋▊▉")

// BoardMotion turns successive ledger snapshots into animation frames. Every effect maps to a
// ledger fact: a pending submission, a changed value, a new champion, or a confirmation verdict.
// The caller supplies the clock, so rendering stays deterministic.
type BoardMotion struct {
	suite      BoardSuite
	fromRollup BoardRollup
	rollupAt   time.Time
	tracks     map[string]*motionTrack
	rsi        map[string]*rsiTrack
}

type motionTrack struct {
	from, to  CampaignBoard
	changedAt time.Time
	intro     bool
	champAt   time.Time
	champFrom float64
	champSeq  int64
	confirmAt time.Time
	flipAt    time.Time
}

// boardFrame is the per-frame context that renderers reach through ansiPalette.fx (nil = static).
type boardFrame struct {
	now    time.Time
	rich   bool
	motion *BoardMotion
}

// NewBoardMotion returns an empty animator; call Observe with each fresh snapshot.
func NewBoardMotion() *BoardMotion {
	return &BoardMotion{tracks: map[string]*motionTrack{}}
}

func motionKey(c CampaignBoard) string { return c.DBPath + "\x00" + c.CampaignID }

// Observe records a new snapshot and starts the effects for whatever changed since the last one.
func (m *BoardMotion) Observe(suite BoardSuite, now time.Time) {
	shown := m.tweenRollup(now)
	target := m.suite.Rollup
	if suite.Rollup.InLoopGeomean != target.InLoopGeomean ||
		suite.Rollup.ConfirmedGeomean != target.ConfirmedGeomean ||
		suite.Rollup.TotalGPUSeconds != target.TotalGPUSeconds {
		m.fromRollup, m.rollupAt = shown, now
	}
	next := make(map[string]*motionTrack, len(suite.Campaigns))
	for _, c := range suite.Campaigns {
		key := motionKey(c)
		old := m.tracks[key]
		if old == nil {
			next[key] = &motionTrack{from: introBoard(c), to: c, changedAt: now, intro: true}
			continue
		}
		tr := *old
		if motionChanged(old.to, c) {
			tr.from, tr.changedAt, tr.intro = old.tween(now), now, false
			tr.detectEvents(old.to, c, now)
		}
		tr.to = c
		next[key] = &tr
	}
	m.observeRSI(suite.RSI, now)
	m.suite, m.tracks = suite, next
}

func introBoard(c CampaignBoard) CampaignBoard {
	c.InLoopSpeedup, c.ConfirmedSpeedup = 1, 1
	c.Budget.UsedGPUSeconds = 0
	c.Steps = nil
	return c
}

func motionChanged(a, b CampaignBoard) bool {
	return a.InLoopSpeedup != b.InLoopSpeedup || a.ConfirmStatus != b.ConfirmStatus ||
		a.ConfirmedSpeedup != b.ConfirmedSpeedup || a.Budget.UsedGPUSeconds != b.Budget.UsedGPUSeconds ||
		!slices.EqualFunc(a.Steps, b.Steps, func(x, y BoardStep) bool {
			return x.Seq == y.Seq && x.Kind == y.Kind && x.Speedup == y.Speedup
		})
}

func (t *motionTrack) detectEvents(old, cur CampaignBoard, now time.Time) {
	known := make(map[int64]string, len(old.Steps))
	for _, s := range old.Steps {
		known[s.Seq] = s.Kind
	}
	for _, s := range cur.Steps {
		if s.Kind == "champ" && known[s.Seq] != "champ" {
			t.champAt, t.champFrom, t.champSeq = now, old.InLoopSpeedup, s.Seq
		}
	}
	if old.ConfirmStatus != cur.ConfirmStatus {
		switch cur.ConfirmStatus {
		case "CONFIRMED":
			t.confirmAt = now
		case "NOT_CONFIRMED":
			t.flipAt = now
		}
	}
}

// Active reports whether another frame is needed before the next snapshot arrives.
func (m *BoardMotion) Active(now time.Time) bool {
	if m.suite.RSI != nil {
		return m.rsiActive(now)
	}
	if within(m.rollupAt, now, motionTween) {
		return true
	}
	for _, t := range m.tracks {
		if hasPendingStep(t.to) || within(t.changedAt, now, t.tweenSpan()) ||
			within(t.champAt, now, motionBanner) || within(t.confirmAt, now, motionSweepPass) ||
			within(t.flipAt, now, motionFlipTotal) {
			return true
		}
	}
	return false
}

// Render draws the current snapshot as it looks at time now.
func (m *BoardMotion) Render(opts BoardRenderOptions, table bool, now time.Time) string {
	if m.suite.RSI != nil {
		opts.fx = &boardFrame{now: now, rich: opts.RichColor, motion: m}
		return m.renderRSI(opts, now)
	}
	suite := m.suite
	suite.Rollup = m.tweenRollup(now)
	suite.Campaigns = make([]CampaignBoard, len(m.suite.Campaigns))
	for i, c := range m.suite.Campaigns {
		suite.Campaigns[i] = m.tracks[motionKey(c)].tween(now)
	}
	opts.fx = &boardFrame{now: now, rich: opts.RichColor, motion: m}
	if table {
		return RenderBoardTable(suite, opts)
	}
	return RenderBoardTUIWithDetail(suite, opts, opts.MaxDetail)
}

func (m *BoardMotion) tweenRollup(now time.Time) BoardRollup {
	r := m.suite.Rollup
	if !within(m.rollupAt, now, motionTween) {
		return r
	}
	p := easeOut(now.Sub(m.rollupAt), motionTween)
	r.InLoopGeomean = lerpSpeedup(m.fromRollup.InLoopGeomean, r.InLoopGeomean, p)
	r.ConfirmedGeomean = lerpSpeedup(m.fromRollup.ConfirmedGeomean, r.ConfirmedGeomean, p)
	r.TotalGPUSeconds = lerp(m.fromRollup.TotalGPUSeconds, r.TotalGPUSeconds, p)
	return r
}

func (t *motionTrack) tweenSpan() time.Duration {
	if t.intro {
		return motionTween + motionMaxStagger*motionStagger
	}
	return motionTween
}

// tween returns the campaign with numeric fields eased between snapshots. Text labels on step
// rows keep their exact values; only bar lengths move.
func (t *motionTrack) tween(now time.Time) CampaignBoard {
	if !within(t.changedAt, now, t.tweenSpan()) {
		return t.to
	}
	c, el := t.to, now.Sub(t.changedAt)
	p := easeOut(el, motionTween)
	c.InLoopSpeedup = lerpSpeedup(t.from.InLoopSpeedup, c.InLoopSpeedup, p)
	c.ConfirmedSpeedup = lerpSpeedup(t.from.ConfirmedSpeedup, c.ConfirmedSpeedup, p)
	c.Budget.UsedGPUSeconds = lerp(t.from.Budget.UsedGPUSeconds, c.Budget.UsedGPUSeconds, p)

	prev := make(map[int64]float64, len(t.from.Steps))
	for _, s := range t.from.Steps {
		prev[s.Seq] = s.barValue()
	}
	c.barScale = stepBarScale(c)
	if len(t.from.Steps) > 0 {
		c.barScale = lerp(stepBarScale(t.from), c.barScale, p)
	}
	rescaling := len(t.from.Steps) > 0 && stepBarScale(t.from) != stepBarScale(t.to)
	c.Steps = slices.Clone(c.Steps)
	first := max(0, len(c.Steps)-motionMaxStagger)
	for i := range c.Steps {
		s := &c.Steps[i]
		if s.Speedup <= 0 || (prev[s.Seq] == s.Speedup && !rescaling) {
			continue // unchanged bars stay on whole cells, so they do not twitch
		}
		sp := p
		if t.intro {
			sp = easeOut(el-time.Duration(max(0, i-first))*motionStagger, motionTween)
		}
		// 0.75x is the left edge of the log-scaled bar.
		s.barSpeedup = lerp(max(prev[s.Seq], 0.75), max(s.Speedup, 0.75), sp)
	}
	return c
}

func (s BoardStep) barValue() float64 {
	if s.barSpeedup > 0 {
		return s.barSpeedup
	}
	return s.Speedup
}

func stepBarScale(c CampaignBoard) float64 {
	if c.barScale > 0 {
		return c.barScale
	}
	scale := 2.0
	for _, st := range c.Steps {
		scale = max(scale, st.Speedup, st.RatchetSpeedup)
	}
	return scale
}

func hasPendingStep(c CampaignBoard) bool {
	return slices.ContainsFunc(c.Steps, func(s BoardStep) bool { return s.Kind == "pending" })
}

func within(start, now time.Time, span time.Duration) bool {
	return !start.IsZero() && now.Sub(start) < span
}

func easeOut(elapsed, span time.Duration) float64 {
	p := clampFloat(float64(elapsed)/float64(span), 0, 1)
	return 1 - math.Pow(1-p, 3)
}

func lerp(a, b, p float64) float64 { return a + (b-a)*p }

// lerpSpeedup keeps "no value" (<= 0) as is and counts up from 1.0x when there was no earlier value.
func lerpSpeedup(a, b, p float64) float64 {
	if b <= 0 {
		return b
	}
	if a <= 0 {
		a = 1
	}
	return lerp(a, b, p)
}

// --- effects; every method accepts a nil receiver and then returns the static form ---

func (f *boardFrame) track(c CampaignBoard) *motionTrack {
	if f == nil {
		return nil
	}
	return f.motion.tracks[motionKey(c)]
}

func (f *boardFrame) tick() int { return int(f.now.UnixMilli() / motionSpinStep.Milliseconds()) }

// badge replaces the blank in "[RUN ]" with a spinner while a submission is being evaluated.
func (f *boardFrame) badge(c CampaignBoard, pal ansiPalette) string {
	if f == nil || c.Status != BoardStatusRunning || !hasPendingStep(c) {
		return formatStatusBadge(c.Status, pal)
	}
	return pal.wrap(pal.bold+pal.cyan, "[RUN"+string(spinnerRunes[f.tick()%len(spinnerRunes)])+"]")
}

// pendingBar is an indeterminate scanner: the ledger has no progress value for a running evaluation.
func (f *boardFrame) pendingBar(width int, pal ansiPalette) string {
	if f == nil || width < 4 {
		return ""
	}
	span := 2 * (width - 1)
	head := f.tick() % span
	dir := 1
	if head >= width {
		head, dir = span-head, -1
	}
	var sb strings.Builder
	for i := range width {
		switch (head - i) * dir {
		case 0:
			sb.WriteString(pal.wrap(pal.bold+pal.cyan, "█"))
		case 1:
			sb.WriteString(pal.wrap(pal.cyan, "▓"))
		case 2:
			sb.WriteString(pal.wrap(pal.cyan, "▒"))
		default:
			sb.WriteString(pal.wrap(pal.dim, "░"))
		}
	}
	return sb.String()
}

// row highlights a matrix row after a new champion, a passed confirmation, or a flip.
func (f *boardFrame) row(line string, c CampaignBoard, pal ansiPalette) string {
	t := f.track(c)
	if t == nil || pal.reset == "" {
		return line
	}
	switch {
	case within(t.flipAt, f.now, motionFlipTotal):
		if (f.now.Sub(t.flipAt)/(250*time.Millisecond))%2 == 0 {
			return paintBand(line, visWidth(line)-1, slices.Repeat([]string{"\x1b[1;37;41m"}, visWidth(line)))
		}
	case within(t.confirmAt, f.now, motionSweepPass):
		return f.sweep(line, t.confirmAt, winTrail(f.rich))
	case within(t.champAt, f.now, motionSweepTotal):
		return f.sweep(line, t.champAt, winTrail(f.rich))
	}
	return line
}

// stepRow repeats the champion sweep on the submission that won.
func (f *boardFrame) stepRow(line string, c CampaignBoard, st BoardStep, pal ansiPalette) string {
	t := f.track(c)
	if t == nil || pal.reset == "" || st.Seq != t.champSeq || !within(t.champAt, f.now, motionSweepTotal) {
		return line
	}
	return f.sweep(line, t.champAt, glowTrail(f.rich))
}

// banner names the improvement in the inspector title.
func (f *boardFrame) banner(c CampaignBoard) string {
	t := f.track(c)
	if t == nil || !within(t.champAt, f.now, motionBanner) {
		return ""
	}
	return fmt.Sprintf("▲ NEW BEST %s → %s ", formatSpeedup(t.champFrom), formatSpeedup(t.to.InLoopSpeedup))
}

// border runs a comet along the inspector's top edge while a submission is being evaluated.
func (f *boardFrame) border(line string, c CampaignBoard, pal ansiPalette) string {
	if f == nil || pal.reset == "" || !hasPendingStep(c) {
		return line
	}
	trail := cometTrail(f.rich)
	return paintBand(line, (f.tick()*2)%(visWidth(line)+len(trail)), trail)
}

func (f *boardFrame) sweep(line string, start time.Time, trail []string) string {
	phase := float64(f.now.Sub(start)%motionSweepPass) / float64(motionSweepPass)
	return paintBand(line, int(phase*float64(visWidth(line)+len(trail))), trail)
}

func cometTrail(rich bool) []string {
	if !rich {
		return []string{"\x1b[1;36m", "\x1b[1;36m", "\x1b[36m", "\x1b[36m", "\x1b[36m"}
	}
	return colorTrail("\x1b[1;38;5;%dm", 231, 195, 159, 123, 87, 51, 45, 39, 38, 32, 31, 25, 24)
}

func winTrail(rich bool) []string {
	if !rich {
		return slices.Repeat([]string{"\x1b[1;30;42m"}, 8)
	}
	return colorTrail("\x1b[1;38;5;16;48;5;%dm", 231, 194, 157, 156, 120, 84, 83, 77, 71, 65)
}

// glowTrail sets only the foreground: a background band would turn solid bar cells black.
func glowTrail(rich bool) []string {
	if !rich {
		return slices.Repeat([]string{"\x1b[1;37m"}, 6)
	}
	return colorTrail("\x1b[1;38;5;%dm", 231, 231, 194, 194, 157, 156, 120, 84, 83, 77)
}

func colorTrail(format string, codes ...int) []string {
	out := make([]string, len(codes))
	for i, c := range codes {
		out[i] = fmt.Sprintf(format, c)
	}
	return out
}

// paintBand restyles the columns head, head-1, ... with trail[0], trail[1], ... and leaves text,
// width and all other styling untouched.
func paintBand(line string, head int, trail []string) string {
	var sb strings.Builder
	active, painted, col := "", false, 0
	for i := 0; i < len(line); {
		if line[i] == '\x1b' {
			end := i + 1
			for end < len(line) && !(line[end] >= 'A' && line[end] <= 'Z' || line[end] >= 'a' && line[end] <= 'z') {
				end++
			}
			end = min(end+1, len(line))
			seq := line[i:end]
			if seq == "\x1b[0m" {
				active = ""
			} else {
				active += seq
			}
			if !painted {
				sb.WriteString(seq)
			}
			i = end
			continue
		}
		r, size := decodeRuneInString(line[i:])
		if d := head - col; d >= 0 && d < len(trail) {
			sb.WriteString("\x1b[0m" + trail[d])
			painted = true
		} else if painted {
			sb.WriteString("\x1b[0m" + active)
			painted = false
		}
		sb.WriteString(line[i : i+size])
		col += runeColWidth(r)
		i += size
	}
	if painted {
		sb.WriteString("\x1b[0m")
	}
	return sb.String()
}

// barCells splits a bar into full cells plus, while animating, one eighth-width cell for smooth growth.
func (f *boardFrame) barCells(ratio float64, width int, moving bool) (int, string) {
	if f == nil || !moving {
		return int(math.Round(ratio * float64(width))), ""
	}
	eighths := int(math.Round(ratio * float64(width) * 8))
	if eighths%8 == 0 {
		return eighths / 8, ""
	}
	return eighths / 8, string(partialBlocks[eighths%8])
}
