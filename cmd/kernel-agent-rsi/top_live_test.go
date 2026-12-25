package main

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
)

func liveSuite(kind string) datarsi.BoardSuite {
	return datarsi.BoardSuite{Campaigns: []datarsi.CampaignBoard{{
		CampaignID: "c1", Status: datarsi.BoardStatusRunning,
		Steps: []datarsi.BoardStep{{Seq: 1, Kind: kind, Tag: "T"}},
	}}}
}

func runLiveFor(t *testing.T, d time.Duration, motion bool, load func() (datarsi.BoardSuite, error)) string {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), d)
	defer cancel()
	var out bytes.Buffer
	if err := runTopLiveLoop(ctx, topLive{
		out: &out, interval: 250 * time.Millisecond, motion: motion, load: load,
		render: datarsi.BoardRenderOptions{Width: 100, MaxDetail: 1},
		size:   func() (int, int) { return 100, 40 },
	}); err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(out.String(), "\x1b[?7h\x1b[?25h\x1b[?1049l") {
		t.Fatal("terminal state not restored on exit")
	}
	return out.String()
}

func TestTopLiveAnimatesFromMemory(t *testing.T) {
	var loads atomic.Int32
	load := func() (datarsi.BoardSuite, error) { loads.Add(1); return liveSuite("pending"), nil }
	out := runLiveFor(t, 900*time.Millisecond, true, load)
	frames := strings.Count(out, "\x1b[?2026h")
	if n := int(loads.Load()); n > 4 || frames <= n {
		t.Fatalf("frames=%d ledger reads=%d: frames must not read the ledger", frames, n)
	}
	if still := runLiveFor(t, 600*time.Millisecond, false, load); strings.Count(still, "\x1b[?2026h") != 1 {
		t.Fatal("--no-motion must not write when nothing changed")
	}
}

func TestTopLiveKeepsLastFrameWhenRefreshFails(t *testing.T) {
	var loads atomic.Int32
	out := runLiveFor(t, 500*time.Millisecond, true, func() (datarsi.BoardSuite, error) {
		if loads.Add(1) > 1 {
			return datarsi.BoardSuite{}, errors.New("ledger locked")
		}
		return liveSuite("neutral"), nil
	})
	if !strings.Contains(out, "Refresh failed, showing last good data: ledger locked") {
		t.Fatal("refresh failure must be visible")
	}
}

func TestTopPainterDiffsAndClips(t *testing.T) {
	var out bytes.Buffer
	p := topPainter{out: &out}
	_ = p.paint("a\nb\nc\n", "foot", 80, 10)
	out.Reset()
	_ = p.paint("a\nB\nc\n", "foot", 80, 10)
	if got := out.String(); got != "\x1b[?2026h\x1b[2;1H\x1b[2KB\x1b[?2026l" {
		t.Fatalf("diff output %q", got)
	}
	out.Reset()
	_ = p.paint("a\nB\nc\nd\n", "foot", 80, 3)
	if got := out.String(); strings.Contains(got, "\x1b[4;1H") || !strings.Contains(got, "2 more lines below") {
		t.Fatalf("clipped output %q", got)
	}
}
