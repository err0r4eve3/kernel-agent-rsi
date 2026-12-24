package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// WatchOptions configures the zero-dependency terminal monitoring dashboard.
type WatchOptions struct {
	DBPath       string
	QueuePath    string
	SummaryPath  string
	GuardLogPath string
	Interval     time.Duration
	Once         bool
}

type watchCard struct {
	ID          string `json:"id"`
	Title       string `json:"title"`
	Family      string `json:"family"`
	Status      string `json:"status"`
	Attempts    int    `json:"attempts"`
	MaxAttempts int    `json:"max_attempts"`
}

type watchSummary struct {
	Strategy      string `json:"strategy"`
	IterationsRun int    `json:"iterations_run"`
	RepairTries   int    `json:"repair_tries"`
	Duplicates    int    `json:"duplicates_skipped"`
	Best          *struct {
		ID         string  `json:"id"`
		Family     string  `json:"family"`
		SpeedupPct float64 `json:"speedup_pct"`
		Verdict    string  `json:"verdict"`
	} `json:"best"`
	Portfolio struct {
		PortfolioSpeedup float64 `json:"portfolio_speedup"`
	} `json:"portfolio"`
	Telemetry struct {
		LLMCalls          int     `json:"llm_calls"`
		MeanTokensPerSec  float64 `json:"mean_tokens_per_sec"`
		PrefixCacheHitPct float64 `json:"prefix_cache_hit_pct"`
		ZeroLLMEvals      int     `json:"zero_llm_evals"`
		CrossoverWins     int     `json:"crossover_wins"`
	} `json:"telemetry"`
}

type guardEntry struct {
	TS         string   `json:"ts"`
	Card       string   `json:"card"`
	Iteration  int      `json:"iteration"`
	Repair     int      `json:"repair"`
	Violations []string `json:"violations"`
	Error      string   `json:"error"`
}

func cmdWatch(args []string) error {
	fs := flag.NewFlagSet("watch", flag.ContinueOnError)
	opts := WatchOptions{}
	fs.StringVar(&opts.DBPath, "db", "", "optional SQLite store DB path")
	fs.StringVar(&opts.QueuePath, "queue", "", "optional karsi-relay queue.json path")
	fs.StringVar(&opts.SummaryPath, "summary", "", "optional optimize-summary.json path")
	fs.StringVar(&opts.GuardLogPath, "guard-log", "", "optional relay guard.jsonl path")
	fs.DurationVar(&opts.Interval, "interval", 2*time.Second, "refresh interval")
	fs.BoolVar(&opts.Once, "once", false, "render once and exit")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if opts.Interval <= 0 {
		opts.Interval = 2 * time.Second
	}
	render := func() error {
		out, err := RenderWatchSnapshot(opts)
		if err != nil {
			return err
		}
		if !opts.Once {
			fmt.Print("\033[H\033[2J")
		}
		fmt.Print(out)
		return nil
	}
	if err := render(); err != nil {
		return err
	}
	if opts.Once {
		return nil
	}
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)
	tk := time.NewTicker(opts.Interval)
	defer tk.Stop()
	for {
		select {
		case <-sigCh:
			return nil
		case <-tk.C:
			_ = render()
		}
	}
}

// RenderWatchSnapshot builds a compact plain-text dashboard from any subset of
// SQLite DB, relay queue JSON, optimize-summary JSON, and guard JSONL log.
func RenderWatchSnapshot(opts WatchOptions) (string, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "=== karsi-ctl watch (%s) ===\n", time.Now().Format("2006-01-02 15:04:05"))

	if opts.DBPath != "" {
		b.WriteString("\n[Campaigns & Tasks]\n")
		if err := renderDBSection(&b, opts.DBPath); err != nil {
			fmt.Fprintf(&b, "  error reading db: %v\n", err)
		}
	}
	if opts.SummaryPath != "" {
		b.WriteString("\n[Optimizer Summary]\n")
		if err := renderSummarySection(&b, opts.SummaryPath); err != nil {
			fmt.Fprintf(&b, "  error reading summary: %v\n", err)
		}
	}
	if opts.QueuePath != "" {
		b.WriteString("\n[Hypothesis Queue]\n")
		if err := renderQueueSection(&b, opts.QueuePath); err != nil {
			fmt.Fprintf(&b, "  error reading queue: %v\n", err)
		}
	}
	if opts.GuardLogPath != "" {
		b.WriteString("\n[Guard Log]\n")
		if err := renderGuardSection(&b, opts.GuardLogPath); err != nil {
			fmt.Fprintf(&b, "  error reading guard log: %v\n", err)
		}
	}
	if opts.DBPath == "" && opts.QueuePath == "" && opts.SummaryPath == "" && opts.GuardLogPath == "" {
		b.WriteString("\nNo sources configured. Pass --db, --summary, --queue, or --guard-log.\n")
	}
	return b.String(), nil
}

func renderDBSection(b *strings.Builder, dbPath string) error {
	if _, err := os.Stat(dbPath); err != nil {
		return err
	}
	db, err := store.OpenReadOnly(dbPath)
	if err != nil {
		return err
	}
	defer db.Close()

	cRows, err := db.Raw().Query(`SELECT id, state, barren_rounds, COALESCE(champion_node_id, '-') FROM campaigns ORDER BY created_at DESC LIMIT 5`)
	if err == nil {
		defer cRows.Close()
		count := 0
		for cRows.Next() {
			var id, state, champ string
			var barren int
			if serr := cRows.Scan(&id, &state, &barren, &champ); serr == nil {
				fmt.Fprintf(b, "  campaign %-18s state=%-7s barren=%d champion=%s\n", id, state, barren, champ)
				count++
			}
		}
		if count == 0 {
			b.WriteString("  campaigns: (none)\n")
		}
	}

	tRows, err := db.Raw().Query(`SELECT id, state, COALESCE(gateway_name, '-'), model_json FROM tasks ORDER BY updated_at DESC LIMIT 5`)
	if err == nil {
		defer tRows.Close()
		count := 0
		for tRows.Next() {
			var id, state, gw, modelJSON string
			if serr := tRows.Scan(&id, &state, &gw, &modelJSON); serr == nil {
				var m struct {
					ModelID string `json:"model_id"`
					Name    string `json:"name"`
				}
				_ = json.Unmarshal([]byte(modelJSON), &m)
				model := m.ModelID
				if model == "" {
					model = m.Name
				}
				if model == "" {
					model = "-"
				}
				fmt.Fprintf(b, "  task     %-18s state=%-9s model=%-20s gw=%s\n", id, state, model, gw)
				count++
			}
		}
		if count == 0 {
			b.WriteString("  tasks: (none)\n")
		}
	}

	ctx := context.Background()
	if subs, err := db.ListSubmissions(ctx, "", ""); err == nil && len(subs) > 0 {
		byState := map[string]int{}
		for _, s := range subs {
			byState[s.State]++
		}
		fmt.Fprintf(b, "  submissions: total=%d queued=%d running=%d done=%d infra=%d void=%d\n",
			len(subs), byState[store.SubmissionQueued], byState[store.SubmissionRunning], byState[store.SubmissionDone], byState[store.SubmissionInfra], byState[store.SubmissionVoid])
	}
	if frics, err := db.ListFrictions(ctx, ""); err == nil && len(frics) > 0 {
		openCnt := 0
		for _, f := range frics {
			if f.Status == "open" {
				openCnt++
			}
		}
		fmt.Fprintf(b, "  frictions: total=%d open=%d\n", len(frics), openCnt)
	}
	if evs, err := db.ListProbeEvents(ctx, "", 10); err == nil {
		if len(evs) == 0 {
			b.WriteString("  probes: (none)\n")
		} else {
			fmt.Fprintf(b, "  probes (latest %d):\n", len(evs))
			for _, ev := range evs {
				fmt.Fprintf(b, "    probe    %-18s kind=%-8s status=%-5s cov=%s\n", ev.ProbeID, ev.Kind, ev.Status, ev.Coverage)
			}
		}
	}
	if jobs, err := db.ListSchedulerJobs(ctx, "", 20); err == nil {
		counts := map[string]int{}
		for _, j := range jobs {
			counts[j.State]++
		}
		fmt.Fprintf(b, "  scheduler: total=%d queued=%d running=%d succeeded=%d failed=%d canceled=%d\n",
			len(jobs), counts["QUEUED"], counts["RUNNING"], counts["SUCCEEDED"], counts["FAILED"], counts["CANCELED"])
	}
	return nil
}

func renderSummarySection(b *strings.Builder, path string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var s watchSummary
	if err := json.Unmarshal(raw, &s); err != nil {
		return err
	}
	fmt.Fprintf(b, "  strategy=%s iters=%d repairs=%d dups=%d\n", s.Strategy, s.IterationsRun, s.RepairTries, s.Duplicates)
	fmt.Fprintf(b, "  llm_calls=%d tps=%.2f prefix_cache=%.1f%% zero_llm=%d xover_wins=%d portfolio=%.3fx\n",
		s.Telemetry.LLMCalls, s.Telemetry.MeanTokensPerSec, s.Telemetry.PrefixCacheHitPct,
		s.Telemetry.ZeroLLMEvals, s.Telemetry.CrossoverWins, s.Portfolio.PortfolioSpeedup)
	if s.Best != nil {
		fmt.Fprintf(b, "  best=%s (%s) verdict=%s gain=%.2f%%\n", s.Best.ID, s.Best.Family, s.Best.Verdict, s.Best.SpeedupPct)
	}
	return nil
}

func renderQueueSection(b *strings.Builder, path string) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var cards []watchCard
	if err := json.Unmarshal(raw, &cards); err != nil {
		return err
	}
	counts := map[string]int{}
	var active *watchCard
	for i := range cards {
		counts[cards[i].Status]++
		if cards[i].Status == "active" && active == nil {
			active = &cards[i]
		}
	}
	fmt.Fprintf(b, "  total=%d pending=%d active=%d gain=%d no_gain=%d skipped=%d\n",
		len(cards), counts["pending"], counts["active"], counts["gain"], counts["no_gain"], counts["skipped"])
	if active != nil {
		maxA := active.MaxAttempts
		if maxA <= 0 {
			maxA = 4
		}
		fmt.Fprintf(b, "  active: %s (%d/%d) [%s] %s\n", active.ID, active.Attempts, maxA, active.Family, active.Title)
	}
	return nil
}

func renderGuardSection(b *strings.Builder, path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	var total, rejected int
	var tail []guardEntry
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var e guardEntry
		if json.Unmarshal([]byte(line), &e) != nil {
			continue
		}
		total++
		if len(e.Violations) > 0 || e.Error != "" {
			rejected++
		}
		tail = append(tail, e)
		if len(tail) > 5 {
			tail = tail[1:]
		}
	}
	fmt.Fprintf(b, "  events=%d passed=%d rejected=%d\n", total, total-rejected, rejected)
	for _, e := range tail {
		status := "PASS"
		detail := ""
		if len(e.Violations) > 0 {
			status = "REJECT"
			detail = e.Violations[0]
		} else if e.Error != "" {
			status = "ERR"
			detail = e.Error
		}
		fmt.Fprintf(b, "  [%s] card=%s it=%d r=%d %s\n", status, e.Card, e.Iteration, e.Repair, detail)
	}
	return nil
}
