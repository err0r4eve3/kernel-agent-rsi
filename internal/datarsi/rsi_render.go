package datarsi

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
)

const motionRise = 600 * time.Millisecond // promotion comet below a layer, before the layer lights up

// RenderRSIBoard draws one two-line row per layer, highest layer on top. The band on the right is the change
// per round, mirrored around its centre line: it gets thinner as the layer settles.
func RenderRSIBoard(b RSIBoard, opts BoardRenderOptions) string {
	opts = normalizeRenderOpts(opts)
	pal := makePalette(opts.Color)
	pal.fx = opts.fx
	w := opts.Width
	inner := w - 4
	bandW := clampInt(inner-78, 16, 40)
	leftW := inner - bandW - 2
	var sb strings.Builder

	title := " KARSI TOP · RSI layers "
	if b.Replay {
		title += fmt.Sprintf("· replay %d/%d ", b.Step, b.Total)
	}
	sb.WriteString(boxTop(title, w, pal) + "\n")
	for i := len(b.Layers) - 1; i >= 0; i-- {
		l := b.Layers[i]
		top, bottom := rsiBand(l, bandW, rsiStateColor(l.State, pal), pal)
		spin := " "
		if l.Key == rsiLayerCandidate && b.Running {
			spin = pal.fx.spinner(pal)
		}
		counts := make([]string, len(l.Counts))
		for j, c := range l.Counts {
			counts[j] = fmt.Sprintf("%s %.0f", c.Label, c.Value)
		}
		head := fmt.Sprintf("%s %s %s %s  %s", pal.wrap(pal.bold, fmt.Sprintf("L%d %-13s", i+1, l.Name)), spin,
			pal.wrap(rsiStateColor(l.State, pal), fmt.Sprintf("%-10s", l.State)),
			fmt.Sprintf("%3d rounds", l.Rounds), rsiResidualText(l))
		if l.Scopes > 1 {
			head += pal.wrap(pal.dim, fmt.Sprintf("  1 of %d: %s", l.Scopes, cmp.Or(l.Scope, "ledger")))
		}
		sub := strings.Repeat(" ", 19) + strings.Join(counts, " · ")
		if l.Latest != "" {
			sub += "  " + pal.wrap(pal.dim, l.Latest)
		}
		for _, row := range [2]string{
			padRightVis(clipVis(head, leftW), leftW) + "  " + top,
			padRightVis(clipVis(sub, leftW), leftW) + "  " + bottom,
		} {
			sb.WriteString(pal.fx.rsiRow(boxLine(row, w, pal), l.Key, pal) + "\n")
		}
		if i > 0 {
			sb.WriteString(pal.fx.rsiRise(boxSep(w, pal), l.Key, pal) + "\n")
		}
	}
	sb.WriteString(boxSep(w, pal) + "\n")
	legend := fmt.Sprintf("Band: change per round. State: last %d rounds against the peak %d rounds.", rsiWindow, rsiWindow)
	sb.WriteString(boxLine(pal.wrap(pal.dim, legend), w, pal) + "\n")
	sb.WriteString(boxBottom(w, pal) + "\n")
	return sb.String()
}

func rsiStateColor(state string, pal ansiPalette) string {
	switch state {
	case RSIStateActive:
		return pal.bold + pal.cyan
	case RSIStateNarrowing:
		return pal.bold + pal.yellow
	case RSIStateSettled:
		return pal.bold + pal.green
	}
	return pal.dim
}

func rsiResidualText(l RSILayer) string {
	switch {
	case l.Rounds == 0:
		return ""
	case l.Rounds < rsiMinRounds:
		return fmt.Sprintf("%d of %d rounds needed", l.Rounds, rsiMinRounds)
	case l.Key == rsiLayerCandidate: // stored as ln(new/old), shown as the speedup it stands for
		return fmt.Sprintf("last %d: %.3fx  peak: %.2fx", rsiWindow, math.Exp(l.Residual), math.Exp(l.Peak))
	}
	return fmt.Sprintf("last %d: %.0f %s  peak: %.0f", rsiWindow, l.Residual, l.Unit, l.Peak)
}

// Braille cells filled from the bottom (upper half of the band) and from the top (lower half).
var (
	bandUp   = []rune("⠀⣀⣤⣶⣿")
	bandDown = []rune("⠀⠉⠛⠿⣿")
)

// rsiBand draws the newest width rounds, one column each. A square-root scale keeps small changes visible
// next to the first large one; a round without change leaves a thin centre line.
func rsiBand(l RSILayer, width int, color string, pal ansiPalette) (top, bottom string) {
	shown := l.Changes[max(0, len(l.Changes)-width):]
	if len(shown) == 0 {
		return strings.Repeat(" ", width), strings.Repeat(" ", width)
	}
	peak := slices.Max(l.Changes)
	var up, down strings.Builder
	for i, c := range shown {
		h := 0
		if c > 0 {
			ratio := math.Sqrt(c / peak)
			if i == len(shown)-1 && l.lastScale > 0 {
				ratio *= l.lastScale
			}
			h = clampInt(int(math.Ceil(ratio*4)), 1, 4)
		}
		if h == 0 {
			up.WriteString(pal.wrap(pal.dim, "⣀"))
			down.WriteString(" ")
			continue
		}
		up.WriteString(pal.wrap(color, string(bandUp[h])))
		down.WriteString(pal.wrap(color, string(bandDown[h])))
	}
	pad := strings.Repeat(" ", width-len(shown))
	return up.String() + pad, down.String() + pad
}

// --- motion ---

// rsiTrack animates one layer between two snapshots.
type rsiTrack struct {
	from, to  RSILayer
	changedAt time.Time
	riseAt    time.Time // something was promoted into this layer
	settledAt time.Time
}

func (m *BoardMotion) observeRSI(b *RSIBoard, now time.Time) {
	if b == nil {
		m.rsi = nil
		return
	}
	next := make(map[string]*rsiTrack, len(b.Layers))
	for _, l := range b.Layers {
		old := m.rsi[l.Key]
		if old == nil {
			next[l.Key] = &rsiTrack{to: l} // history present at startup is not news
			continue
		}
		tr := *old
		if l.Rounds != old.to.Rounds || l.Latest != old.to.Latest || !slices.Equal(l.Counts, old.to.Counts) || !slices.Equal(l.Changes, old.to.Changes) {
			tr.from, tr.changedAt = old.tween(now), now
			if l.Promotions > old.to.Promotions {
				tr.riseAt = now
			}
			if l.State == RSIStateSettled && old.to.State != RSIStateSettled {
				tr.settledAt = now
			}
		}
		tr.to = l
		next[l.Key] = &tr
	}
	m.rsi = next
}

// tween eases the counters and the height of the newest round. State, residual and round count stay exact.
func (t *rsiTrack) tween(now time.Time) RSILayer {
	l := t.to
	if !within(t.changedAt, now, motionTween) {
		return l
	}
	p := easeOut(now.Sub(t.changedAt), motionTween)
	l.Counts = slices.Clone(l.Counts)
	for i := range l.Counts {
		if i < len(t.from.Counts) {
			l.Counts[i].Value = lerp(t.from.Counts[i].Value, l.Counts[i].Value, p)
		}
	}
	if l.Rounds != t.from.Rounds {
		l.lastScale = max(p, 0.01)
	}
	return l
}

func (m *BoardMotion) rsiActive(now time.Time) bool {
	if m.suite.RSI != nil && m.suite.RSI.Running {
		return true
	}
	for _, t := range m.rsi {
		if within(t.changedAt, now, motionTween) || within(t.riseAt, now, motionRise+motionSweepPass) || within(t.settledAt, now, motionSweepTotal) {
			return true
		}
	}
	return false
}

func (m *BoardMotion) renderRSI(opts BoardRenderOptions, now time.Time) string {
	b := *m.suite.RSI
	b.Layers = slices.Clone(b.Layers)
	for i, l := range b.Layers {
		b.Layers[i] = m.rsi[l.Key].tween(now)
	}
	return RenderRSIBoard(b, opts)
}

func (f *boardFrame) spinner(pal ansiPalette) string {
	if f == nil {
		return pal.wrap(pal.cyan, "~")
	}
	return pal.wrap(pal.bold+pal.cyan, string(spinnerRunes[f.tick()%len(spinnerRunes)]))
}

func (f *boardFrame) rsiTrack(key string, pal ansiPalette) *rsiTrack {
	if f == nil || pal.reset == "" {
		return nil
	}
	return f.motion.rsi[key]
}

// rsiRise runs a comet along the line below a layer when something is promoted into it.
func (f *boardFrame) rsiRise(line, key string, pal ansiPalette) string {
	t := f.rsiTrack(key, pal)
	if t == nil || !within(t.riseAt, f.now, motionRise) {
		return line
	}
	trail := cometTrail(f.rich)
	p := float64(f.now.Sub(t.riseAt)) / float64(motionRise)
	return paintBand(line, int(p*float64(visWidth(line)+len(trail))), trail)
}

// rsiRow lights the layer once the comet has passed, and sweeps it twice when the layer settles.
func (f *boardFrame) rsiRow(line, key string, pal ansiPalette) string {
	t := f.rsiTrack(key, pal)
	switch {
	case t == nil:
		return line
	case within(t.settledAt, f.now, motionSweepTotal):
		return f.sweep(line, t.settledAt, winTrail(f.rich))
	case !t.riseAt.IsZero() && f.now.Sub(t.riseAt) >= motionRise && within(t.riseAt, f.now, motionRise+motionSweepPass):
		return f.sweep(line, t.riseAt.Add(motionRise), glowTrail(f.rich))
	}
	return line
}
