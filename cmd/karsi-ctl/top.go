package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
)

// TopOptions configures the low-attention terminal experiment board (`karsi-ctl top`).
type TopOptions struct {
	DBInput    string
	Campaign   string
	Table      bool
	Once       bool
	Live       bool
	AsJSON     bool
	Interval   time.Duration
	Width      int
	Detail     int
	HideDetail bool
	Steps      int
	ForceCol   bool
	NoColor    bool
	Out        io.Writer
	IsTTYFunc  func() bool
}

func cmdTop(args []string) error {
	fs := flag.NewFlagSet("top", flag.ContinueOnError)
	opts := TopOptions{Out: os.Stdout}
	fs.StringVar(&opts.DBInput, "db", "", "comma-separated SQLite .db file(s) or directory(ies) (defaults to ./.karsi-campaigns)")
	fs.StringVar(&opts.Campaign, "campaign", "", "optional campaign ID or substring filter")
	fs.BoolVar(&opts.Table, "table", false, "render compact summary table instead of boxed TUI")
	fs.BoolVar(&opts.Once, "once", false, "render one snapshot frame and exit")
	fs.BoolVar(&opts.Live, "live", false, "force live auto-refresh loop even in --table mode")
	fs.BoolVar(&opts.AsJSON, "json", false, "emit BoardSuite JSON and exit")
	fs.DurationVar(&opts.Interval, "interval", 2*time.Second, "refresh interval in live mode")
	fs.IntVar(&opts.Width, "width", 0, "terminal width in columns (0 = auto/112)")
	fs.IntVar(&opts.Detail, "detail", 2, "max focused campaign inspector cards in TUI mode (0 = matrix only)")
	fs.IntVar(&opts.Steps, "steps", 12, "max recent submission bars shown per inspector card")
	fs.BoolVar(&opts.ForceCol, "color", false, "force ANSI color output")
	fs.BoolVar(&opts.NoColor, "no-color", false, "disable ANSI color output")
	if err := fs.Parse(args); err != nil {
		return err
	}
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "detail" && opts.Detail <= 0 {
			opts.HideDetail = true
			opts.Detail = 0
		}
	})
	if opts.DBInput == "" && fs.NArg() > 0 {
		opts.DBInput = strings.Join(fs.Args(), ",")
	}
	if opts.Detail < 0 {
		opts.HideDetail = true
		opts.Detail = 0
	} else if opts.Detail == 0 && !opts.HideDetail {
		opts.Detail = 2
	}
	return runTop(context.Background(), opts)
}

func runTop(ctx context.Context, opts TopOptions) error {
	if opts.Out == nil {
		opts.Out = os.Stdout
	}
	inputs, err := resolveTopDBInputs(opts.DBInput)
	if err != nil {
		return err
	}
	isTTY := stdoutIsTTY()
	if opts.IsTTYFunc != nil {
		isTTY = opts.IsTTYFunc()
	}

	if opts.AsJSON {
		suite, err := datarsi.LoadBoardSuite(ctx, inputs, opts.Campaign)
		if err != nil {
			return err
		}
		return printJSONTo(opts.Out, suite)
	}

	useColor := resolveTopColor(opts, isTTY)
	width := resolveTopWidth(opts.Width)
	detail := opts.Detail
	if detail == 0 && !opts.HideDetail {
		detail = 2
	}
	ropts := datarsi.BoardRenderOptions{
		Width:         width,
		Color:         useColor,
		MaxDetail:     detail,
		MaxStepsShown: opts.Steps,
	}

	renderFrame := func() (string, error) {
		suite, err := datarsi.LoadBoardSuite(ctx, inputs, opts.Campaign)
		if err != nil {
			return "", err
		}
		if opts.Table {
			return datarsi.RenderBoardTable(suite, ropts), nil
		}
		if opts.HideDetail {
			return datarsi.RenderBoardTUIWithDetail(suite, ropts, 0), nil
		}
		return datarsi.RenderBoardTUI(suite, ropts), nil
	}

	singleShot := opts.Once || !isTTY || (opts.Table && !opts.Live)
	if singleShot {
		frame, err := renderFrame()
		if err != nil {
			return err
		}
		_, err = io.WriteString(opts.Out, frame)
		return err
	}

	if opts.Interval <= 0 {
		opts.Interval = 2 * time.Second
	}
	return runTopLiveLoop(ctx, opts.Out, opts.Interval, useColor, renderFrame)
}

func runTopLiveLoop(ctx context.Context, out io.Writer, interval time.Duration, color bool, renderFrame func() (string, error)) error {
	// Enter alternate screen buffer and hide cursor for zero-flicker redraws.
	_, _ = io.WriteString(out, "\x1b[?1049h\x1b[?25l")
	defer func() {
		_, _ = io.WriteString(out, "\x1b[?25h\x1b[?1049l")
	}()

	footer := fmt.Sprintf("Live refresh every %s · Ctrl-C to exit", interval)
	if color {
		footer = "\x1b[2m" + footer + "\x1b[0m"
	}

	draw := func() error {
		frame, err := renderFrame()
		if err != nil {
			return err
		}
		var buf strings.Builder
		buf.WriteString("\x1b[H")
		for _, line := range strings.Split(strings.TrimSuffix(frame, "\n"), "\n") {
			buf.WriteString(line)
			buf.WriteString("\x1b[K\n")
		}
		buf.WriteString(footer)
		buf.WriteString("\x1b[K\x1b[J")
		_, werr := io.WriteString(out, buf.String())
		return werr
	}

	if err := draw(); err != nil {
		return err
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	tk := time.NewTicker(interval)
	defer tk.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-sigCh:
			return nil
		case <-tk.C:
			_ = draw()
		}
	}
}

func resolveTopDBInputs(raw string) ([]string, error) {
	if strings.TrimSpace(raw) != "" {
		parts := strings.Split(raw, ",")
		var out []string
		for _, p := range parts {
			if t := strings.TrimSpace(p); t != "" {
				out = append(out, t)
			}
		}
		if len(out) > 0 {
			return out, nil
		}
	}
	for _, cand := range []string{".karsi-campaigns", "campaigns.db"} {
		if _, err := os.Stat(cand); err == nil {
			return []string{cand}, nil
		}
	}
	return nil, fmt.Errorf("usage: karsi-ctl top --db <db-or-dir[,...]> [--campaign <id>] [--table] [--once] [--json]")
}

func resolveTopColor(opts TopOptions, isTTY bool) bool {
	if opts.NoColor {
		return false
	}
	if opts.ForceCol {
		return true
	}
	if os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" {
		return false
	}
	return isTTY
}

func resolveTopWidth(explicit int) int {
	if explicit > 0 {
		return explicit
	}
	if colsStr := strings.TrimSpace(os.Getenv("COLUMNS")); colsStr != "" {
		if n, err := strconv.Atoi(colsStr); err == nil && n >= 60 {
			return n
		}
	}
	return 112
}

func stdoutIsTTY() bool {
	fi, err := os.Stdout.Stat()
	if err != nil {
		return false
	}
	return (fi.Mode() & os.ModeCharDevice) != 0
}

func printJSONTo(w io.Writer, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(w, string(b))
	return err
}
