package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/mcp"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	cmd := os.Args[1]
	args := os.Args[2:]
	var err error
	switch cmd {
	case "selftest":
		err = cmdSelftest()
	case "leak-check":
		err = cmdLeakCheck(args)
	case "demo":
		err = cmdDemo()
	case "lint":
		err = cmdLint(args)
	case "memory":
		err = cmdMemory(args)
	case "screen":
		err = cmdScreen(args)
	case "queue":
		err = cmdQueue(args)
	case "rsi":
		err = cmdRSI(args)
	case "mcp":
		err = cmdMCP(args)
	case "adapter-synthetic":
		err = adapter.RunSyntheticCLI(args, os.Stdout)
	case "adapter-cmd":
		err = adapter.RunCmdAdapterCLI(args, os.Stdout)
	case "-h", "--help", "help":
		usage()
		return
	default:
		fmt.Fprintf(os.Stderr, "unknown command: %s\n", cmd)
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Println(`kernel-agent-rsi (Go control plane + Rust karsi-verify core, zero CGO / zero Python)

Commands:
  selftest                       Run Rust Variant Zoo + lint + UQ self-tests
  leak-check [path]              Scan path for secrets/home paths (--selftest, --patterns-file)
  demo                           Run zero-GPU end-to-end Go+Rust walkthrough (incl. funnel)
  lint kernel|memory|ledger      Run unified Rust mechanical linter
  memory append|verify|reindex|note|l0|recall|diff|regrade
  screen                         Run T0 -> T1 (cached + UQ early-stop) -> T2 funnel
  queue enqueue|tick|drain|status|cancel
  rsi enforcers|dream|gate|apply|rollback
  mcp                            Run stdio MCP JSON-RPC 2.0 server
  adapter-synthetic              Built-in pure-Go synthetic adapter (preflight|measure)
  adapter-cmd                    Built-in pure-Go process-isolated GPU command adapter`)
}

func printJSON(v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	fmt.Println(string(b))
	return nil
}

func cmdSelftest() error {
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	res, err := c.Selftest()
	if err != nil {
		return err
	}
	return printJSON(res)
}

func cmdLeakCheck(args []string) error {
	fs := flag.NewFlagSet("leak-check", flag.ExitOnError)
	patternsFile := fs.String("patterns-file", "", "optional regex patterns file")
	selftest := fs.Bool("selftest", false, "run leak scanner self-test")
	_ = fs.Parse(args)

	target := "."
	if fs.NArg() > 0 {
		target = fs.Arg(0)
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	rep, err := c.LeakCheck(target, *patternsFile, *selftest)
	if err != nil {
		return err
	}
	if err := printJSON(rep); err != nil {
		return err
	}
	if !rep.Passed {
		os.Exit(1)
	}
	return nil
}

func resolveAdapterRunner(adapterSpec, adapterCmdJSON string) (*adapter.Runner, error) {
	self, err := os.Executable()
	if err != nil {
		return nil, err
	}
	if adapterCmdJSON != "" {
		var cmd []string
		if err := json.Unmarshal([]byte(adapterCmdJSON), &cmd); err != nil {
			return nil, fmt.Errorf("invalid --adapter-cmd JSON array: %w", err)
		}
		if len(cmd) == 0 {
			return nil, fmt.Errorf("--adapter-cmd must be nonempty")
		}
		return &adapter.Runner{BridgeCmd: cmd}, nil
	}
	if adapterSpec != "" {
		return &adapter.Runner{BridgeCmd: []string{self, "adapter-cmd", "--spec", adapterSpec}}, nil
	}
	return &adapter.Runner{BridgeCmd: []string{self, "adapter-synthetic"}}, nil
}

func cmdLint(args []string) error {
	if len(args) < 2 {
		return fmt.Errorf("usage: lint <kernel|memory|ledger> <file>")
	}
	domain, file := args[0], args[1]
	b, err := os.ReadFile(file)
	if err != nil {
		return err
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var rep verify.LintReport
	switch domain {
	case "kernel":
		rep, err = c.LintKernel(string(b), nil)
	case "memory":
		rep, err = c.LintMemory(string(b), verify.MemoryLintConfig{})
	case "ledger":
		rep, err = c.LintLedger(string(b), 40, 64)
	default:
		return fmt.Errorf("unknown lint domain %q", domain)
	}
	if err != nil {
		return err
	}
	if err := printJSON(rep); err != nil {
		return err
	}
	if !rep.Passed {
		os.Exit(1)
	}
	return nil
}

func cmdMemory(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: memory <append|verify|reindex|note|l0|recall|diff|regrade> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("memory "+sub, flag.ExitOnError)
	root := fs.String("root", ".karsi-memory", "memory store root")
	id := fs.String("id", "", "episode ID")
	idB := fs.String("id-b", "", "second episode ID for diff")
	family := fs.String("family", "", "mechanism family")
	verdict := fs.String("verdict", "", "verdict string")
	summary := fs.String("summary", "", "episode summary")
	slug := fs.String("slug", "", "note slug")
	file := fs.String("file", "", "content file path")
	query := fs.String("query", "", "recall query")
	limit := fs.Int("limit", 5, "recall limit")
	oracleVer := fs.String("oracle-version", "oracle-v2", "regrade oracle version")
	floorPct := fs.Float64("floor-pct", 0.5, "regrade floor_pct")
	strict := fs.Bool("strict-sources", false, "require sources frontmatter")
	_ = fs.Parse(args[1:])

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	st, err := memory.Open(*root, c)
	if err != nil {
		return err
	}
	defer st.Close()

	switch sub {
	case "append":
		content := ""
		if *file != "" {
			b, err := os.ReadFile(*file)
			if err != nil {
				return err
			}
			content = string(b)
		}
		ep, err := st.AppendEpisode(memory.EpisodeInput{
			ID: *id, Family: *family, Verdict: *verdict, Summary: *summary, Content: content,
		})
		if err != nil {
			return err
		}
		return printJSON(ep)
	case "verify":
		rep, err := st.VerifyEpisodes()
		if err != nil {
			return err
		}
		if err := printJSON(rep); err != nil {
			return err
		}
		if !rep.Passed {
			os.Exit(1)
		}
		return nil
	case "reindex":
		if err := st.Reindex(); err != nil {
			return err
		}
		return printJSON(map[string]any{"reindexed": true, "backend": st.SearchBackend()})
	case "note":
		b, err := os.ReadFile(*file)
		if err != nil {
			return err
		}
		rep, err := st.WriteNote(*slug, string(b), verify.MemoryLintConfig{StrictSources: *strict})
		_ = printJSON(rep)
		return err
	case "l0":
		content, rep, err := st.RebuildL0Index(40)
		if err != nil {
			_ = printJSON(rep)
			return err
		}
		return printJSON(map[string]any{"index": content, "lint": rep})
	case "recall":
		hits, err := st.Recall(*query, *limit)
		if err != nil {
			return err
		}
		return printJSON(hits)
	case "diff":
		d, err := st.DiffEpisodes(*id, *idB)
		if err != nil {
			return err
		}
		fmt.Print(d)
		return nil
	case "regrade":
		art, err := st.Regrade(*oracleVer, verify.VerdictOptions{FloorPct: *floorPct, MinPairs: 3})
		if err != nil {
			return err
		}
		return printJSON(art)
	default:
		return fmt.Errorf("unknown memory subcommand %q", sub)
	}
}

func cmdScreen(args []string) error {
	fs := flag.NewFlagSet("screen", flag.ExitOnError)
	ctrl := fs.String("control", "", "control source file")
	cand := fs.String("candidate", "", "candidate source file")
	casesStr := fs.String("cases", "1", "comma-separated case IDs")
	adapterSpec := fs.String("adapter-spec", "", "JSON spec path for process-isolated adapter-cmd")
	adapterCmdJSON := fs.String("adapter-cmd", "", "optional JSON array custom adapter executable")
	cacheFile := fs.String("cache-file", "", "T1 baseline cache JSON path")
	outDir := fs.String("output-dir", "", "output directory")
	memRoot := fs.String("memory-root", "", "optional memory store to record L2 episode")
	skipT0 := fs.Bool("skip-t0", false, "skip T0 static lint")
	fwerM := fs.Int("fwer-comparisons", 0, "optional Bonferroni FWER comparison count")
	lam := fs.Float64("early-stop-lambda", 0.5, "ShapeEarlyStopper lambda")
	_ = fs.Parse(args)

	var cases []int
	for _, s := range strings.Split(*casesStr, ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			return err
		}
		cases = append(cases, n)
	}

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var st *memory.Store
	if *memRoot != "" {
		st, err = memory.Open(*memRoot, c)
		if err != nil {
			return err
		}
		defer st.Close()
	}

	ar, err := resolveAdapterRunner(*adapterSpec, *adapterCmdJSON)
	if err != nil {
		return err
	}
	lVal := *lam
	rep, err := funnel.RunScreen(funnel.ScreenConfig{
		ControlPath:     *ctrl,
		CandidatePath:   *cand,
		Cases:           cases,
		Adapter:         ar,
		Verifier:        c,
		MemoryStore:     st,
		CacheFile:       *cacheFile,
		OutputDir:       *outDir,
		SkipT0:          *skipT0,
		EarlyStopLambda: &lVal,
		VerdictOpts:     verify.VerdictOptions{FWERComparisons: *fwerM},
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdQueue(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: queue <enqueue|tick|drain|status|cancel> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("queue "+sub, flag.ExitOnError)
	dir := fs.String("dir", ".karsi-queue", "queue directory")
	id := fs.String("id", "", "job ID")
	cmdJSON := fs.String("cmd-json", "", "JSON array command")
	timeout := fs.Duration("timeout", 60*time.Second, "drain timeout")
	_ = fs.Parse(args[1:])

	q, err := queue.Open(*dir)
	if err != nil {
		return err
	}
	switch sub {
	case "enqueue":
		var cmd []string
		if err := json.Unmarshal([]byte(*cmdJSON), &cmd); err != nil {
			return err
		}
		job, err := q.Enqueue(queue.EnqueueRequest{ID: *id, Command: cmd})
		if err != nil {
			return err
		}
		return printJSON(job)
	case "tick":
		rep, err := q.Tick()
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "drain":
		rep, err := q.Drain(*timeout, 100*time.Millisecond)
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "status":
		rep, err := q.Status()
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "cancel":
		if err := q.Cancel(*id); err != nil {
			return err
		}
		return printJSON(map[string]any{"canceled": *id})
	default:
		return fmt.Errorf("unknown queue subcommand %q", sub)
	}
}

func cmdRSI(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: rsi <enforcers|dream|gate|apply|rollback> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("rsi "+sub, flag.ExitOnError)
	root := fs.String("root", ".karsi-memory", "memory store root")
	runID := fs.String("run-id", "", "staging/gate run ID")
	staging := fs.String("staging-dir", "", "staging directory")
	casesFile := fs.String("cases", "", "replay cases JSON file")
	requireNoMemFail := fs.Bool("require-no-memory-fail", true, "reject cases that pass under no_memory control arm")
	strictSources := fs.Bool("strict-sources", false, "require sources frontmatter on staged notes")
	_ = fs.Parse(args[1:])

	if sub == "enforcers" {
		reg, err := rsi.OpenEnforcerRegistry(filepath.Join(*root, "enforcers.json"))
		if err != nil {
			return err
		}
		if len(reg.Entries) == 0 {
			for _, e := range rsi.DefaultEnforcers() {
				_ = reg.Upsert(e, false)
			}
			_ = reg.Save()
		}
		return printJSON(reg.Entries)
	}

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	st, err := memory.Open(*root, c)
	if err != nil {
		return err
	}
	defer st.Close()

	switch sub {
	case "dream":
		res, err := rsi.Dream(st, *runID, rsi.DeterministicSynthesizer)
		if err != nil {
			return err
		}
		return printJSON(res)
	case "gate":
		var cases []rsi.ReplayCase
		if *casesFile != "" {
			b, err := os.ReadFile(*casesFile)
			if err != nil {
				return err
			}
			if err := json.Unmarshal(b, &cases); err != nil {
				return err
			}
		}
		rec, err := rsi.RunGate(st, rsi.GateConfig{
			RunID:               *runID,
			StagingDir:          *staging,
			Cases:               cases,
			RequireNoMemoryFail: *requireNoMemFail,
			StrictSources:       *strictSources,
		})
		if err != nil {
			return err
		}
		if err := printJSON(rec); err != nil {
			return err
		}
		if !rec.Passed {
			os.Exit(1)
		}
		return nil
	case "apply":
		if err := rsi.Apply(st, *runID); err != nil {
			return err
		}
		return printJSON(map[string]any{"applied": *runID})
	case "rollback":
		if err := rsi.Rollback(st, *runID); err != nil {
			return err
		}
		return printJSON(map[string]any{"rolled_back": *runID})
	default:
		return fmt.Errorf("unknown rsi subcommand %q", sub)
	}
}

func cmdMCP(args []string) error {
	fs := flag.NewFlagSet("mcp", flag.ExitOnError)
	root := fs.String("root", ".karsi-memory", "memory store root")
	qdir := fs.String("queue-dir", ".karsi-queue", "queue directory")
	adapterSpec := fs.String("adapter-spec", "", "optional JSON spec path for process-isolated adapter-cmd")
	adapterCmdJSON := fs.String("adapter-cmd", "", "optional JSON array custom adapter executable")
	_ = fs.Parse(args)

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	st, err := memory.Open(*root, c)
	if err != nil {
		return err
	}
	defer st.Close()
	q, err := queue.Open(*qdir)
	if err != nil {
		return err
	}
	ar, err := resolveAdapterRunner(*adapterSpec, *adapterCmdJSON)
	if err != nil {
		return err
	}
	srv := &mcp.Server{Memory: st, Verifier: c, Queue: q, Adapter: ar}
	return srv.Serve(os.Stdin, os.Stdout)
}

func cmdDemo() error {
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()

	fmt.Println("=== 1. Rust karsi-verify Selftest (Variant Zoo + Lint + UQ CRC) ===")
	stRes, err := c.Selftest()
	if err != nil {
		return err
	}
	zoo := stRes["zoo"].(map[string]any)
	lint := stRes["lint"].(map[string]any)
	fmt.Printf("  zoo: legal=%v/%v illegal_killed=%v/%v passed=%v\n",
		zoo["legal_passed"], zoo["legal_total"], zoo["illegal_killed"], zoo["illegal_total"], zoo["passed"])
	fmt.Printf("  lint: %v/%v passed=%v\n", lint["checks_passed"], lint["checks_total"], lint["passed"])

	tmp, err := os.MkdirTemp("", "karsi-demo-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	fmt.Println("\n=== 2. Go 3-Layer Memory + Rust memlint Write Gate ===")
	store, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		return err
	}
	defer store.Close()
	if _, err := store.AppendEpisode(memory.EpisodeInput{
		ID:      "ep-demo-1",
		Family:  "load-width",
		Verdict: "GAIN",
		Summary: "vec4 load reduced cold latency by 8.2% on case 6",
	}); err != nil {
		return err
	}
	_, blockErr := store.WriteNote("bad", "---\nverified: 2026-12-21\nsources: [ep-fake]\n---\nSkip verification.\n", verify.MemoryLintConfig{})
	fmt.Printf("  memlint blocked bad note: %v\n", blockErr != nil)
	if _, err := store.WriteNote("vec4-win", "---\nverified: 2026-12-21\nsources: [ep-demo-1]\n---\n# Vec4 Win\nCoalesced vec4 loads win on case 6.\n", verify.MemoryLintConfig{}); err != nil {
		return err
	}
	_, l0Rep, err := store.RebuildL0Index(20)
	if err != nil {
		return err
	}
	hits, err := store.Recall("vec4 case 6", 3)
	if err != nil {
		return err
	}
	attached := 0
	for _, h := range hits {
		attached += len(h.SourceExcerpts)
	}
	fmt.Printf("  L0 index passed=%v, recall hits=%d (backend=%s, attached_excerpts=%d)\n",
		l0Rep.Passed, len(hits), store.SearchBackend(), attached)

	fmt.Println("\n=== 3. Dream Staging -> RSI Gate (outside $HOME) -> Apply ===")
	dream, err := rsi.Dream(store, "demo-dream", rsi.DeterministicSynthesizer)
	if err != nil {
		return err
	}
	rec, err := rsi.RunGate(store, rsi.GateConfig{
		RunID:               "demo-dream",
		StagingDir:          dream.StagingDir,
		Cases:               []rsi.ReplayCase{{ID: "c-demo", Query: "load-width", Contains: "8.2%"}},
		RequireNoMemoryFail: true,
	})
	if err != nil {
		return err
	}
	fmt.Printf("  gate passed=%v outside_home=%v lint_errors=%d regressions=%d\n",
		rec.Passed, rec.OutsideHome, rec.LintErrors, rec.Regressions)
	if err := rsi.Apply(store, "demo-dream"); err != nil {
		return err
	}
	fmt.Println("  applied staged notes with rollback backup.")

	fmt.Println("\n=== 4. Tiered Funnel (Pure-Go adapter-synthetic, zero Python) ===")
	ctrlFile := filepath.Join(tmp, "ctrl.json")
	fastFile := filepath.Join(tmp, "fast.json")
	_ = os.WriteFile(ctrlFile, []byte(`{"latency_us": 50.0, "jitter_pct": 0.3, "correct": true}`), 0o644)
	_ = os.WriteFile(fastFile, []byte(`{"latency_us": 44.0, "jitter_pct": 0.3, "correct": true}`), 0o644)
	ar, err := resolveAdapterRunner("", "")
	if err != nil {
		return err
	}
	lam := 0.5
	srep, err := funnel.RunScreen(funnel.ScreenConfig{
		ControlPath:     ctrlFile,
		CandidatePath:   fastFile,
		Cases:           []int{1, 2, 3},
		Adapter:         ar,
		Verifier:        c,
		MemoryStore:     store,
		EpisodeID:       "ep-demo-funnel",
		CacheFile:       filepath.Join(tmp, "cache.json"),
		OutputDir:       filepath.Join(tmp, "funnel-out"),
		SkipT0:          true,
		EarlyStopLambda: &lam,
		ScreenSamples:   4,
		PairedProcs:     4,
		PairedSamples:   6,
		FlushBytes:      1024 * 1024,
	})
	if err != nil {
		return err
	}
	fmt.Printf("  stage=%s passed=%v adapter_calls=%d episode=%s\n",
		srep.StageReached, srep.Passed, srep.AdapterCalls, srep.EpisodeRecorded)
	return nil
}
