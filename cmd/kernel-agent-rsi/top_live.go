package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"golang.org/x/sys/unix"
)

const topFrameInterval = 80 * time.Millisecond

// topLive configures the live dashboard: load reads the ledger, size reports the terminal (0 = unknown).
type topLive struct {
	out        io.Writer
	interval   time.Duration
	render     datarsi.BoardRenderOptions
	table      bool
	motion     bool
	fixedWidth bool
	status     string // footer text; empty = the refresh interval
	load       func() (datarsi.BoardSuite, error)
	size       func() (cols, rows int)
}

type topSnapshot struct {
	suite datarsi.BoardSuite
	err   error
}

// runTopLiveLoop reads the ledger once per interval and animates between reads from memory.
// With nothing moving it writes only when a line changes.
func runTopLiveLoop(ctx context.Context, cfg topLive) error {
	suite, err := cfg.load()
	if err != nil {
		return err
	}
	motion := datarsi.NewBoardMotion()
	motion.Observe(suite, time.Now())

	// Alternate screen, hidden cursor, no autowrap (a wrapped line would shift every row below it).
	_, _ = io.WriteString(cfg.out, "\x1b[?1049h\x1b[?25l\x1b[?7l")
	defer func() { _, _ = io.WriteString(cfg.out, "\x1b[?7h\x1b[?25h\x1b[?1049l") }()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)
	resizeCh := make(chan os.Signal, 1)
	signal.Notify(resizeCh, syscall.SIGWINCH)
	defer signal.Stop(resizeCh)

	refresh := time.NewTicker(cfg.interval)
	defer refresh.Stop()
	loaded := make(chan topSnapshot, 1)
	loading := false
	var loadErr error
	painter := topPainter{out: cfg.out}

	draw := func(now time.Time) error {
		cols, rows := cfg.size()
		ropts := cfg.render
		if cols > 0 && !cfg.fixedWidth {
			ropts.Width = min(ropts.Width, cols)
		}
		var frame string
		if cfg.motion {
			frame = motion.Render(ropts, cfg.table, now)
		} else {
			frame = renderTopStatic(suite, ropts, cfg.table)
		}
		return painter.paint(frame, cfg.footer(loadErr), cols, rows)
	}
	for {
		now := time.Now()
		if err := draw(now); err != nil {
			return err
		}
		var frameCh <-chan time.Time
		if cfg.motion && motion.Active(now) {
			frameCh = time.After(topFrameInterval)
		}
	wait:
		for {
			select {
			case <-ctx.Done():
				return nil
			case <-sigCh:
				return nil
			case <-resizeCh:
				break wait
			case <-frameCh:
				break wait
			case <-refresh.C:
				if !loading {
					loading = true
					go func() {
						s, err := cfg.load()
						loaded <- topSnapshot{s, err}
					}()
				}
			case snap := <-loaded:
				loading, loadErr = false, snap.err
				if snap.err == nil {
					suite = snap.suite
					motion.Observe(suite, time.Now())
				}
				break wait
			}
		}
	}
}

func (cfg topLive) footer(loadErr error) string {
	text := cfg.status
	if text == "" {
		text = fmt.Sprintf("Live refresh every %s · Ctrl-C to exit", cfg.interval)
	}
	style := "\x1b[2m"
	if loadErr != nil {
		text = "Refresh failed, showing last good data: " + strings.ReplaceAll(loadErr.Error(), "\n", " ")
		style = "\x1b[31m"
	}
	if !cfg.render.Color {
		return text
	}
	return style + text + "\x1b[0m"
}

// topPainter rewrites only the lines that differ from the previous frame.
type topPainter struct {
	out        io.Writer
	prev       []string
	cols, rows int
}

func (p *topPainter) paint(frame, footer string, cols, rows int) error {
	lines := strings.Split(strings.TrimSuffix(frame, "\n"), "\n")
	if rows > 1 && len(lines) > rows-1 {
		hidden := len(lines) - (rows - 1)
		lines = lines[:rows-1]
		footer = fmt.Sprintf("%d more lines below: enlarge the window or lower --detail/--steps · %s", hidden, footer)
	}
	lines = append(lines, footer)

	var buf strings.Builder
	if cols != p.cols || rows != p.rows {
		buf.WriteString("\x1b[2J")
		p.prev, p.cols, p.rows = nil, cols, rows
	}
	for i, line := range lines {
		if i < len(p.prev) && p.prev[i] == line {
			continue
		}
		fmt.Fprintf(&buf, "\x1b[%d;1H\x1b[2K%s", i+1, line)
	}
	if len(p.prev) > len(lines) {
		fmt.Fprintf(&buf, "\x1b[%d;1H\x1b[J", len(lines)+1)
	}
	p.prev = lines
	if buf.Len() == 0 {
		return nil
	}
	// Synchronized output: terminals that support mode 2026 show the frame in one step, others ignore it.
	_, err := io.WriteString(p.out, "\x1b[?2026h"+buf.String()+"\x1b[?2026l")
	return err
}

func stdoutSize() (cols, rows int) {
	ws, err := unix.IoctlGetWinsize(int(os.Stdout.Fd()), unix.TIOCGWINSZ)
	if err != nil {
		return 0, 0
	}
	return int(ws.Col), int(ws.Row)
}

func terminalHas256Colors() bool {
	return os.Getenv("COLORTERM") != "" || strings.Contains(os.Getenv("TERM"), "256color")
}
