package datarsi

import (
	"regexp"
	"strings"
	"testing"
	"time"
)

var ansiSeq = regexp.MustCompile("\x1b\\[[0-9;]*m")

func motionSuite(steps ...BoardStep) BoardSuite {
	c := CampaignBoard{
		CampaignID: "mla-r1", CampaignState: "active", Status: BoardStatusRunning, InLoopSpeedup: 1,
		Budget: BoardBudget{HasContract: true, MaxSubmissions: 8, UsedSubmissions: int64(len(steps)), MaxGPUSeconds: 300},
		Steps:  steps,
	}
	for _, s := range steps {
		c.InLoopSpeedup = max(c.InLoopSpeedup, s.RatchetSpeedup)
		c.Budget.UsedGPUSeconds += s.GPUSeconds
	}
	return BoardSuite{Generated: "2026-12-25T00:00:00Z", Campaigns: []CampaignBoard{c},
		Rollup: BoardRollup{TotalCampaigns: 1, ActiveCampaigns: 1, InLoopGeomean: c.InLoopSpeedup, TotalGPUSeconds: c.Budget.UsedGPUSeconds}}
}

func champStep(seq int64, spd float64) BoardStep {
	return BoardStep{Seq: seq, Purpose: "score", Kind: "champ", Speedup: spd, RatchetSpeedup: spd, GPUSeconds: 9, Tag: "CHAMP"}
}

func pendingStep(seq int64, ratchet float64) BoardStep {
	return BoardStep{Seq: seq, Purpose: "score", Kind: "pending", RatchetSpeedup: ratchet, Tag: "RUNNING"}
}

func TestBoardMotionFramesKeepWidthAndSettleToStatic(t *testing.T) {
	t.Parallel()
	t0 := time.UnixMilli(1_800_000_000_000)
	confirmed := motionSuite(champStep(1, 1.5), champStep(2, 2.3))
	confirmed.Campaigns[0].ConfirmStatus, confirmed.Campaigns[0].ConfirmedSpeedup = "CONFIRMED", 2.3
	confirmed.Campaigns[0].Status = BoardStatusConfirmed
	flipped := motionSuite(champStep(1, 1.5), champStep(2, 2.3))
	flipped.Campaigns[0].ConfirmStatus, flipped.Campaigns[0].Status = "NOT_CONFIRMED", BoardStatusFlip

	for _, final := range []BoardSuite{confirmed, flipped} {
		for _, opts := range []BoardRenderOptions{
			{Width: 108, MaxDetail: 2}, {Width: 108, Color: true, MaxDetail: 2},
			{Width: 80, Color: true, RichColor: true, MaxDetail: 1},
		} {
			m := NewBoardMotion()
			now := t0
			for _, s := range []BoardSuite{motionSuite(champStep(1, 1.5), pendingStep(2, 1.5)), motionSuite(champStep(1, 1.5), champStep(2, 2.3)), final} {
				m.Observe(s, now)
				for range 25 {
					for i, line := range strings.Split(strings.TrimSuffix(m.Render(opts, false, now), "\n"), "\n") {
						if vw := visWidth(line); vw != opts.Width {
							t.Fatalf("opts=%+v line %d width %d:\n%s", opts, i+1, vw, line)
						}
					}
					now = now.Add(80 * time.Millisecond)
				}
			}
			now = now.Add(time.Minute)
			if m.Active(now) {
				t.Fatal("finished board must stop animating")
			}
			if got, want := m.Render(opts, false, now), RenderBoardTUI(final, opts); got != want {
				t.Fatalf("settled frame differs from static render:\n%s\n---\n%s", got, want)
			}
		}
	}
}

func TestBoardMotionEffectsFollowLedgerEvents(t *testing.T) {
	t.Parallel()
	opts := BoardRenderOptions{Width: 108, Color: true, RichColor: true, MaxDetail: 1}
	t0 := time.UnixMilli(1_800_000_000_000)
	m := NewBoardMotion()

	// An active campaign with no submission in flight is waiting on the agent, so nothing moves.
	m.Observe(motionSuite(champStep(1, 1.5)), t0)
	idle := t0.Add(10 * time.Second)
	if m.Active(idle) {
		t.Fatal("no pending submission: board must be still")
	}
	if strings.Contains(m.Render(opts, false, t0), "NEW BEST") {
		t.Fatal("history present at startup is not a new champion")
	}

	m.Observe(motionSuite(champStep(1, 1.5), pendingStep(2, 1.5)), idle)
	later := idle.Add(10 * time.Second)
	if !m.Active(later) || m.Render(opts, false, later) == m.Render(opts, false, later.Add(80*time.Millisecond)) {
		t.Fatal("pending submission must animate")
	}

	m.Observe(motionSuite(champStep(1, 1.5), champStep(2, 2.3)), later)
	mid := ansiSeq.ReplaceAllString(m.Render(opts, false, later.Add(160*time.Millisecond)), "")
	for _, want := range []string{"NEW BEST 1.500x → 2.300x", "  2.30x"} { // step labels stay exact while bars grow
		if !strings.Contains(mid, want) {
			t.Fatalf("missing %q:\n%s", want, mid)
		}
	}
	if m.Active(later.Add(motionBanner)) {
		t.Fatal("champion effect must end")
	}
}

func TestBoardMotionLeavesUnchangedBarsAlone(t *testing.T) {
	t.Parallel()
	opts := BoardRenderOptions{Width: 108, MaxDetail: 1}
	t0 := time.UnixMilli(1_800_000_000_000)
	stepLine := func(frame string) string {
		for _, l := range strings.Split(frame, "\n") {
			if strings.Contains(l, "#01 S") {
				return l
			}
		}
		return ""
	}
	regr := BoardStep{Seq: 2, Purpose: "score", Kind: "neutral", Speedup: 1.2, RatchetSpeedup: 1.37, GPUSeconds: 5, Tag: "REGR"}
	m := NewBoardMotion()
	m.Observe(motionSuite(champStep(1, 1.37)), t0)
	t1 := t0.Add(10 * time.Second)
	want := stepLine(m.Render(opts, false, t1))
	m.Observe(motionSuite(champStep(1, 1.37), regr), t1)
	for d := time.Duration(0); d < motionTween; d += 40 * time.Millisecond {
		if got := stepLine(m.Render(opts, false, t1.Add(d))); got != want || got == "" {
			t.Fatalf("unchanged bar moved at %s:\n%s\n%s", d, got, want)
		}
	}
}

func TestPaintBandPreservesTextAndRestoresStyle(t *testing.T) {
	t.Parallel()
	line := "\x1b[1m\x1b[32mab中\x1b[0mde"
	for head := range 12 {
		got := paintBand(line, head, []string{"\x1b[31m", "\x1b[33m"})
		if ansiSeq.ReplaceAllString(got, "") != "ab中de" || visWidth(got) != 6 {
			t.Fatalf("head=%d changed text: %q", head, got)
		}
	}
	if got, want := paintBand(line, 0, []string{"\x1b[31m"}), "\x1b[1m\x1b[32m\x1b[0m\x1b[31ma\x1b[0m\x1b[1m\x1b[32mb中\x1b[0mde"; got != want {
		t.Fatalf("got %q want %q", got, want)
	}
}
