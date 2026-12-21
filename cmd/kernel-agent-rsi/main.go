package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/bench"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/mcp"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/runner"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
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
	case "profile":
		err = cmdProfile(args)
	case "diag":
		err = cmdDiag(args)
	case "kb":
		err = cmdKB(args)
	case "brief":
		err = cmdBrief(args)
	case "patch":
		err = cmdPatch(args)
	case "screen":
		err = cmdScreen(args)
	case "autotune":
		err = cmdAutotune(args)
	case "optimize":
		err = cmdOptimize(args)
	case "probe":
		err = cmdProbe(args)
	case "bench":
		err = cmdBench(args)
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
  memory append|verify|reindex|note|l0|recall|diff|regrade|closed-index|mixed-effects|export-rlvr
  profile                        Run or parse official profilers (ncu|nsys|mcprofiler|rocprofv3|custom)
  diag ptxas|sanitizer|compiler|resource-diff|numerical  Parse compiler/sanitizer logs, resource diff, or numerical failure
  kb search|list                 Search read-only hardware/Kernel-Zoo knowledge base cards
  brief                          Build single-turn byte-capped context pack for slow LLMs
  patch                          Apply surgical SEARCH/REPLACE edits or --param K=V overrides
  screen                         Run T0 -> [compile-only] -> T1 -> T2 funnel
  autotune                       Hardware-pruned multi-fidelity parameter sweep
  optimize                       Autonomous search loop (slow-LLM SSE, prefetch, bandit, router)
  probe                          Run unified L0 probes (host, gpu) and optionally persist to SQLite
  bench amdahl|flashinfer-import|byte-floor|roofline|attention-roofline|router-fit|calibrate-proxy
  queue enqueue|tick|drain|status|cancel|collect|pool-status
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
	// Accept flags either before or after positional [path] (e.g. `leak-check . --patterns-file f`).
	var flagArgs, posArgs []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--patterns-file" && i+1 < len(args) {
			flagArgs = append(flagArgs, a, args[i+1])
			i++
		} else if strings.HasPrefix(a, "--patterns-file=") || a == "--selftest" || strings.HasPrefix(a, "--selftest=") {
			flagArgs = append(flagArgs, a)
		} else if strings.HasPrefix(a, "-") {
			flagArgs = append(flagArgs, a)
		} else {
			posArgs = append(posArgs, a)
		}
	}
	fs := flag.NewFlagSet("leak-check", flag.ExitOnError)
	patternsFile := fs.String("patterns-file", "", "optional regex patterns file")
	selftest := fs.Bool("selftest", false, "run leak scanner self-test")
	_ = fs.Parse(flagArgs)

	target := "."
	if len(posArgs) > 0 {
		target = posArgs[0]
	} else if fs.NArg() > 0 {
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
		supportsMulti := false
		if sb, rerr := os.ReadFile(adapterSpec); rerr == nil {
			var spec adapter.CmdAdapterSpec
			if jerr := json.Unmarshal(sb, &spec); jerr == nil {
				supportsMulti = len(spec.BenchMultiCmd) > 0 || len(spec.CheckMultiCmd) > 0
			}
		}
		return &adapter.Runner{
			BridgeCmd:         []string{self, "adapter-cmd", "--spec", adapterSpec},
			SupportsMultiCase: supportsMulti,
		}, nil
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
		return fmt.Errorf("usage: memory <append|verify|reindex|note|l0|recall|diff|regrade|closed-index|mixed-effects|export-rlvr|rewind-import> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("memory "+sub, flag.ExitOnError)
	root := fs.String("root", ".karsi-memory", "memory store root")
	dbPath := fs.String("db", ".karsi-store.db", "SQLite store path (for rewind-import)")
	campaign := fs.String("campaign", "rewind", "campaign ID (for rewind-import)")
	bottleneck := fs.String("bottleneck", "", "bottleneck tag (for rewind-import)")
	archTag := fs.String("arch", "", "architecture tag (for rewind-import)")
	waveWidth := fs.Int("wave-width", 0, "wave width 32 or 64 (for rewind-import)")
	beforeFile := fs.String("before", "", "slow kernel file (for rewind-import)")
	afterFile := fs.String("after", "", "fast kernel file (for rewind-import)")
	speedupPct := fs.Float64("speedup-pct", 0, "measured speedup pct (for rewind-import)")
	libEffPct := fs.Float64("lib-eff-pct", 0, "relative efficiency pct vs library baseline (for rewind-import)")
	rooflineRho := fs.Float64("roofline-rho", 0, "roofline utilization rho (for rewind-import)")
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
	caseFilter := fs.String("case", "", "filter by case ID (closed-index)")
	keyword := fs.String("keyword", "", "filter by keyword (closed-index)")
	closedOnly := fs.Bool("closed-only", false, "show only CLOSED_REFUTED entries")
	ledgerTSV := fs.String("ledger", "", "optional 11-column EXPERIMENTS.tsv to merge")
	bestStepOnly := fs.Bool("best-step-only", false, "export only the best GAIN step per group (anti-shortcut)")
	includeInitialFix := fs.Bool("include-initial-fix", false, "include first runnable non-GAIN fix when group has no GAIN")
	keepAntiHack := fs.Bool("keep-anti-hack", true, "retain anti-hack negatives under --best-step-only")
	splitLeakageSafe := fs.Bool("split-leakage-safe", false, "deterministic parent-hash train/val split")
	valRatio := fs.Float64("val-ratio", 0.2, "validation ratio for --split-leakage-safe")
	_ = fs.Parse(args[1:])

	if sub == "rewind-import" {
		if *bottleneck == "" || *beforeFile == "" || *afterFile == "" {
			return fmt.Errorf("--bottleneck, --before, and --after are required for memory rewind-import")
		}
		beforeRaw, err := os.ReadFile(*beforeFile)
		if err != nil {
			return err
		}
		afterRaw, err := os.ReadFile(*afterFile)
		if err != nil {
			return err
		}
		diffHunk := memory.UnifiedDiff("slow", "fast", string(beforeRaw), string(afterRaw))
		db, err := store.Open(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		pairID, admitted, reason, err := db.AdmitSlowFastPair(context.Background(), store.SlowFastPair{
			CampaignID:        *campaign,
			BottleneckTag:     *bottleneck,
			ArchTag:           *archTag,
			WaveWidth:         *waveWidth,
			BeforeSlice:       string(beforeRaw),
			AfterSlice:        string(afterRaw),
			DiffHunk:          diffHunk,
			SOLDelta:          *speedupPct / 100.0,
			SpeedupPct:        *speedupPct,
			Verified:          true,
			MonotoneAllShapes: true,
			LibEffPct:         *libEffPct,
			RooflineRho:       *rooflineRho,
		})
		if err != nil {
			return err
		}
		return printJSON(map[string]any{
			"id":       pairID,
			"admitted": admitted,
			"reason":   reason,
			"campaign": *campaign,
		})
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
	case "closed-index":
		rep, err := st.ClosedIndex(memory.ClosedIndexOptions{
			Case:       *caseFilter,
			Family:     *family,
			Keyword:    *keyword,
			ClosedOnly: *closedOnly,
			LedgerTSV:  *ledgerTSV,
		})
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "mixed-effects":
		hits, err := st.FindMixedEffects()
		if err != nil {
			return err
		}
		return printJSON(hits)
	case "export-rlvr":
		if *file == "" {
			return fmt.Errorf("--file <out.jsonl> is required for memory export-rlvr")
		}
		sum, err := st.ExportRLVR(memory.RLVRExportOptions{
			OutPath:                   *file,
			OracleVersion:             *oracleVer,
			DropZeroVarianceGroup:     *closedOnly,
			IncludeSources:            true,
			BestStepOnly:              *bestStepOnly,
			IncludeInitialCorrectness: *includeInitialFix,
			KeepAntiHackNegatives:     *keepAntiHack,
			SplitLeakageSafe:          *splitLeakageSafe,
			ValRatio:                  *valRatio,
		})
		if err != nil {
			return err
		}
		return printJSON(sum)
	default:
		return fmt.Errorf("unknown memory subcommand %q", sub)
	}
}

func cmdProfile(args []string) error {
	fs := flag.NewFlagSet("profile", flag.ExitOnError)
	backend := fs.String("backend", "", "ncu|nsys|mcprofiler|rocprofv3|custom")
	profilerBin := fs.String("profiler-bin", "", "optional explicit profiler binary path")
	parseFile := fs.String("parse-file", "", "offline report file or directory (zero GPU)")
	archSpec := fs.String("arch-spec", "", "external hardware arch spec JSON")
	configPath := fs.String("config", "", "optional profiler config path (e.g. mcprofiler --config)")
	metrics := fs.String("metrics", "", "optional comma-separated metric list (ncu)")
	kernelName := fs.String("kernel-name", "", "optional kernel name regex filter")
	launchSkip := fs.Int("launch-skip", 0, "optional launch skip count (ncu)")
	launchCount := fs.Int("launch-count", 0, "optional launch count (ncu)")
	timeoutSec := fs.Int("timeout-sec", 180, "profiler timeout in seconds")
	memRoot := fs.String("memory-root", "", "optional memory store root to archive profile episode")
	epID := fs.String("episode-id", "", "optional L2 episode ID")
	family := fs.String("family", "", "optional mechanism family tag")
	casesStr := fs.String("cases", "", "optional comma-separated case IDs")
	customCmdJSON := fs.String("custom-cmd", "", "JSON array command template for custom backend")
	_ = fs.Parse(args)

	var cases []string
	for _, s := range strings.Split(*casesStr, ",") {
		s = strings.TrimSpace(s)
		if s != "" {
			cases = append(cases, s)
		}
	}
	var customCmd []string
	if *customCmdJSON != "" {
		if err := json.Unmarshal([]byte(*customCmdJSON), &customCmd); err != nil {
			return fmt.Errorf("invalid --custom-cmd JSON: %w", err)
		}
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

	rep, err := profiler.Run(profiler.RunConfig{
		Backend:      *backend,
		ProfilerBin:  *profilerBin,
		ParseFile:    *parseFile,
		ArchSpecPath: *archSpec,
		Command:      fs.Args(),
		CustomCmd:    customCmd,
		ConfigPath:   *configPath,
		Metrics:      *metrics,
		KernelName:   *kernelName,
		LaunchSkip:   *launchSkip,
		LaunchCount:  *launchCount,
		TimeoutSec:   *timeoutSec,
		MemoryStore:  st,
		EpisodeID:    *epID,
		Family:       *family,
		Cases:        cases,
		Verifier:     c,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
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
	compileOnly := fs.Bool("compile-only", false, "run cheap preflight signature diff only (zero timing)")
	allowIdentStr := fs.String("allow-identical-cases", "", "comma-separated case IDs allowed to have identical native signatures")
	fwerM := fs.Int("fwer-comparisons", 0, "optional Bonferroni FWER comparison count")
	lam := fs.Float64("early-stop-lambda", 0.5, "ShapeEarlyStopper lambda")
	monitor := fs.String("monitor", "noop", "GPU monitor backend (noop|mock|nvidia-smi|rocm-smi|mx-smi)")
	devIdx := fs.Int("device-index", 0, "GPU device index")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "L2 flush bytes for cold timing")
	pairedProcs := fs.Int("paired-procs", 4, "T2 ABBA/BAAB pair count")
	pairedSamples := fs.Int("paired-samples", 10, "samples per T2 process")
	family := fs.String("family", "", "mechanism family tag for L2 episode")
	oracleVer := fs.String("oracle-version", "", "oracle version tag for L2 episode")
	caseSpecPath := fs.String("case-spec", "", "optional JSON map of case -> CasePhysicsSpec (ByteFloor/Roofline)")
	uqState := fs.String("uq-state", "", "optional UQ state JSON file for CRC + drift reset")
	residentCmdJSON := fs.String("resident-cmd", "", "optional JSON array persistent worker for T1 fast screening")
	sharedCacheDir := fs.String("shared-cache-dir", "", "optional shared cache root reused across screens")
	lintPolicyPath := fs.String("lint-policy", "", "optional JSON PreflightPolicy for T0 lint")
	seed := fs.Int("seed", 0, "adapter input seed base (0 = default 20260101)")
	caseWeightsStr := fs.String("case-weights", "", "optional case=weight list for the total-time objective, e.g. 1=2,3=1")
	_ = fs.Parse(args)
	policy, err := loadLintPolicy(*lintPolicyPath)
	if err != nil {
		return err
	}
	caseWeights, err := parseCaseWeights(*caseWeightsStr)
	if err != nil {
		return err
	}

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
	var allowIdent []any
	for _, s := range strings.Split(*allowIdentStr, ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			return fmt.Errorf("invalid --allow-identical-cases entry %q: %w", s, err)
		}
		allowIdent = append(allowIdent, n)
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
	var caseSpecs map[int]funnel.CasePhysicsSpec
	if *caseSpecPath != "" {
		b, rerr := os.ReadFile(*caseSpecPath)
		if rerr != nil {
			return rerr
		}
		raw := map[string]funnel.CasePhysicsSpec{}
		if jerr := json.Unmarshal(b, &raw); jerr != nil {
			return fmt.Errorf("invalid --case-spec JSON: %w", jerr)
		}
		caseSpecs = make(map[int]funnel.CasePhysicsSpec, len(raw))
		for k, v := range raw {
			if cid, perr := strconv.Atoi(k); perr == nil {
				caseSpecs[cid] = v
			}
		}
	}
	var resWorker *adapter.ResidentWorker
	if *residentCmdJSON != "" {
		var rcmd []string
		if jerr := json.Unmarshal([]byte(*residentCmdJSON), &rcmd); jerr != nil || len(rcmd) == 0 {
			return fmt.Errorf("invalid --resident-cmd JSON array")
		}
		resWorker = &adapter.ResidentWorker{Cmd: rcmd}
		defer resWorker.Close()
	}
	lVal := *lam
	rep, err := funnel.RunScreen(funnel.ScreenConfig{
		ControlPath:     *ctrl,
		CandidatePath:   *cand,
		Cases:           cases,
		Adapter:         ar,
		T1Resident:      resWorker,
		Verifier:        c,
		MemoryStore:     st,
		Family:          *family,
		OracleVersion:   *oracleVer,
		CacheFile:       *cacheFile,
		UQStateFile:     *uqState,
		CaseSpecs:       caseSpecs,
		OutputDir:       *outDir,
		SharedCacheRoot: *sharedCacheDir,
		SkipT0:          *skipT0,
		CompileOnly:     *compileOnly,
		Monitor:         *monitor,
		DeviceIndex:     *devIdx,
		TimingMode:      *timingMode,
		FlushBytes:      *flushBytes,
		PairedProcs:     *pairedProcs,
		PairedSamples:   *pairedSamples,
		EarlyStopLambda: &lVal,
		VerdictOpts:     verify.VerdictOptions{FWERComparisons: *fwerM, AllowIdenticalCases: allowIdent},
		Policy:          policy,
		Seed:            *seed,
		CaseWeights:     caseWeights,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func loadLintPolicy(path string) (*verify.PreflightPolicy, error) {
	if path == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var p verify.PreflightPolicy
	if err := json.Unmarshal(b, &p); err != nil {
		return nil, fmt.Errorf("invalid --lint-policy JSON: %w", err)
	}
	return &p, nil
}

func parseCaseWeights(s string) (map[int]float64, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	out := map[int]float64{}
	for _, kv := range strings.Split(s, ",") {
		parts := strings.SplitN(strings.TrimSpace(kv), "=", 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("invalid case weight %q (want case=weight)", kv)
		}
		cid, err := strconv.Atoi(parts[0])
		if err != nil {
			return nil, err
		}
		w, err := strconv.ParseFloat(parts[1], 64)
		if err != nil || w <= 0 {
			return nil, fmt.Errorf("invalid weight in %q", kv)
		}
		out[cid] = w
	}
	return out, nil
}

func cmdDiag(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: diag <ptxas|sanitizer|compiler|resource-diff|numerical|ir> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("diag "+sub, flag.ExitOnError)
	file := fs.String("file", "", "compiler, sanitizer, IR, or check log path")
	irFormat := fs.String("format", "auto", "IR format hint: auto|ptx|llvm|ttgir (for diag ir)")
	ctrlLog := fs.String("control-log", "", "control compiler log path (for resource-diff)")
	candLog := fs.String("candidate-log", "", "candidate compiler log path (for resource-diff)")
	archSpecPath := fs.String("arch-spec", "", "optional arch-spec JSON path (for resource-diff)")
	threads := fs.Uint64("threads", 0, "optional threads_per_block (for resource-diff occupancy)")
	gridCTAs := fs.Uint64("grid-ctas", 0, "optional grid_ctas (for resource-diff)")
	warpSize := fs.Uint64("warp-size", 0, "optional target warp size (for numerical diag)")
	_ = fs.Parse(args[1:])

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()

	if sub == "resource-diff" {
		if *ctrlLog == "" || *candLog == "" {
			return fmt.Errorf("--control-log and --candidate-log are required for diag resource-diff")
		}
		cb, err := os.ReadFile(*ctrlLog)
		if err != nil {
			return err
		}
		nb, err := os.ReadFile(*candLog)
		if err != nil {
			return err
		}
		var arch *verify.ArchSpec
		if *archSpecPath != "" {
			ab, err := os.ReadFile(*archSpecPath)
			if err != nil {
				return err
			}
			var spec verify.ArchSpec
			if err := json.Unmarshal(ab, &spec); err != nil {
				return err
			}
			arch = &spec
		}
		var tpbPtr, gridPtr *uint64
		if *threads > 0 {
			tpbPtr = threads
		}
		if *gridCTAs > 0 {
			gridPtr = gridCTAs
		}
		rep, err := c.DiffCompilerResources(string(cb), string(nb), arch, tpbPtr, gridPtr)
		if err != nil {
			return err
		}
		return printJSON(rep)
	}

	if *file == "" {
		return fmt.Errorf("--file is required")
	}
	raw, err := os.ReadFile(*file)
	if err != nil {
		return err
	}
	switch sub {
	case "ptxas":
		rep, err := c.ParsePtxas(string(raw))
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "sanitizer":
		rep, err := c.ParseSanitizer(string(raw))
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "compiler":
		rep, err := c.ParseCompilerDiag(string(raw), 8)
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "numerical":
		var wp *uint64
		if *warpSize > 0 {
			wp = warpSize
		}
		rep, err := c.DiagnoseNumerical(verify.NumericalDiagRequest{
			CheckStderr:    string(raw),
			TargetWarpSize: wp,
		})
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "ir":
		rep, err := c.DiagnoseIR(string(raw), *irFormat)
		if err != nil {
			return err
		}
		return printJSON(rep)
	default:
		return fmt.Errorf("unknown diag subcommand %q", sub)
	}
}

func cmdBrief(args []string) error {
	fs := flag.NewFlagSet("brief", flag.ExitOnError)
	memRoot := fs.String("memory-root", ".karsi-memory", "memory store root")
	kbDir := fs.String("kb-dir", "", "read-only knowledge base directory (auto-discovers KARSI_KB_DIR, ./kb, or bundle kb/)")
	profileSummary := fs.String("profile-summary", "", "latest profiler bottleneck summary")
	query := fs.String("query", "", "search query for provenance memory/KB")
	family := fs.String("family", "", "recommended mechanism family")
	parentID := fs.String("parent", "root", "active parent ID")
	casesStr := fs.String("cases", "", "comma-separated target case IDs")
	maxBytes := fs.Int("max-bytes", brief.DefaultMaxBytes, "strict max output bytes")
	allowBatch := fs.Int("allow-batch", 2, "max proposals per LLM turn")
	allowTune := fs.Bool("allow-tune-space", true, "allow tune_space sweeps in reply format")
	_ = fs.Parse(args)

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var st *memory.Store
	if *memRoot != "" {
		if _, serr := os.Stat(*memRoot); serr == nil {
			st, _ = memory.Open(*memRoot, c)
			if st != nil {
				defer st.Close()
			}
		}
	}
	var kbs *kb.Store
	if resolvedKB := kb.DiscoverDir(*kbDir); resolvedKB != "" {
		if _, serr := os.Stat(resolvedKB); serr == nil {
			kbs, _ = kb.Load(resolvedKB)
		}
	}
	cases, _ := parseCaseList(*casesStr)
	rep, err := brief.Build(brief.Config{
		MemoryStore:    st,
		KBStore:        kbs,
		Directive:      &brief.Directive{ParentID: *parentID, TargetCases: cases, Family: *family},
		ProfileSummary: *profileSummary,
		Query:          *query,
		MaxBytes:       *maxBytes,
		AllowBatch:     *allowBatch,
		AllowTuneSpace: *allowTune,
	})
	if err != nil {
		return err
	}
	fmt.Print(rep.Markdown)
	return nil
}

type stringListFlag []string

func (f *stringListFlag) String() string { return strings.Join(*f, ",") }
func (f *stringListFlag) Set(v string) error {
	*f = append(*f, v)
	return nil
}

func cmdPatch(args []string) error {
	fs := flag.NewFlagSet("patch", flag.ExitOnError)
	ctrl := fs.String("control", "", "control source path (never mutated)")
	out := fs.String("out", "", "output candidate path")
	editsFile := fs.String("edits-file", "", "optional JSON edits array or SEARCH/REPLACE text file")
	var params stringListFlag
	fs.Var(&params, "param", "parameter override K=V (repeatable)")
	_ = fs.Parse(args)
	if *ctrl == "" || *out == "" {
		return fmt.Errorf("--control and --out are required")
	}
	var edits []patch.EditOp
	if *editsFile != "" {
		raw, err := os.ReadFile(*editsFile)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(raw, &edits); err != nil {
			parsed, perr := patch.ParseSearchReplaceBlocks(string(raw))
			if perr != nil {
				return fmt.Errorf("parse --edits-file: json=%v; blocks=%v", err, perr)
			}
			edits = parsed
		}
	}
	overrides := make(map[string]string, len(params))
	for _, kv := range params {
		parts := strings.SplitN(kv, "=", 2)
		if len(parts) != 2 {
			return fmt.Errorf("invalid --param %q (expected K=V)", kv)
		}
		overrides[strings.TrimSpace(parts[0])] = strings.TrimSpace(parts[1])
	}
	if err := patch.ApplyToFile(*ctrl, *out, edits, overrides); err != nil {
		return err
	}
	return printJSON(map[string]any{"ok": true, "out": *out, "edits": len(edits), "overrides": len(overrides)})
}

func cmdKB(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: kb <search|list> [--dir kb] [--query q] [--limit 5]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("kb "+sub, flag.ExitOnError)
	dir := fs.String("dir", "", "read-only knowledge base directory (auto-discovers KARSI_KB_DIR, ./kb, or bundle kb/)")
	query := fs.String("query", "", "search query")
	limit := fs.Int("limit", 5, "max hits")
	_ = fs.Parse(args[1:])
	st, err := kb.Load(kb.DiscoverDir(*dir))
	if err != nil {
		return err
	}
	switch sub {
	case "list":
		return printJSON(st.List())
	case "search":
		return printJSON(st.Search(*query, *limit))
	default:
		return fmt.Errorf("unknown kb subcommand %q", sub)
	}
}

func parseCaseList(raw string) ([]int, error) {
	var cases []int
	for _, s := range strings.Split(raw, ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			return nil, err
		}
		cases = append(cases, n)
	}
	return cases, nil
}

func cmdAutotune(args []string) error {
	fs := flag.NewFlagSet("autotune", flag.ExitOnError)
	tmpl := fs.String("template", "", "template kernel source with {{PARAM}} placeholders")
	spaceFile := fs.String("tune-space", "", "TuneSpace JSON path")
	ctrl := fs.String("control", "", "control source file")
	casesStr := fs.String("cases", "1", "comma-separated case IDs")
	adapterSpec := fs.String("adapter-spec", "", "JSON spec path for adapter-cmd")
	adapterCmdJSON := fs.String("adapter-cmd", "", "optional JSON array custom adapter")
	outDir := fs.String("output-dir", "", "output directory")
	memRoot := fs.String("memory-root", "", "optional memory store root")
	skipT0 := fs.Bool("skip-t0", false, "skip T0 lint")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "cold flush bytes")
	archSpecPath := fs.String("arch-spec", "", "optional external hardware ArchSpec JSON for static pruning")
	multiFidelity := fs.Bool("multi-fidelity", false, "screen all feasible configs with T1 then promote top-K to T2")
	promoteTopK := fs.Int("promote-top-k", 2, "top-K distinct configs promoted to fresh T2 in multi-fidelity mode")
	threadsParam := fs.String("threads-param", "", "override TuneSpace threads_param for static pruning")
	devicesStr := fs.String("devices", "", "comma-separated GPU device indices (e.g. 0,1,2)")
	_ = fs.Parse(args)

	sb, err := os.ReadFile(*spaceFile)
	if err != nil {
		return err
	}
	var space search.TuneSpace
	if err := json.Unmarshal(sb, &space); err != nil {
		return err
	}
	if *threadsParam != "" {
		space.ThreadsParam = *threadsParam
	}
	arch, err := profiler.LoadArchSpec(*archSpecPath)
	if err != nil {
		return err
	}
	cases, err := parseCaseList(*casesStr)
	if err != nil {
		return err
	}
	var devIndices []int
	if *devicesStr != "" {
		devIndices, err = parseCaseList(*devicesStr)
		if err != nil {
			return fmt.Errorf("invalid --devices: %w", err)
		}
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
	rep, err := search.RunAutotune(search.TuneConfig{
		TemplatePath:  *tmpl,
		ControlPath:   *ctrl,
		Cases:         cases,
		Space:         space,
		Adapter:       ar,
		Verifier:      c,
		MemoryStore:   st,
		ArchSpec:      arch,
		MultiFidelity: *multiFidelity,
		PromoteTopK:   *promoteTopK,
		OutputDir:     *outDir,
		SkipT0:        *skipT0,
		TimingMode:    *timingMode,
		FlushBytes:    *flushBytes,
		DeviceIndices: devIndices,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdOptimize(args []string) error {
	fs := flag.NewFlagSet("optimize", flag.ExitOnError)
	ctrl := fs.String("control", "", "control source file")
	casesStr := fs.String("cases", "1", "comma-separated case IDs")
	strategy := fs.String("strategy", "map-elites", "hillclimb|beam|mcts|map-elites")
	budget := fs.Int("budget", 4, "outer search iterations")
	maxRepairs := fs.Int("max-repairs", 3, "bounded reflector max repair retries")
	proposerKind := fs.String("proposer", "cmd", "cmd|openai|mock")
	proposerCmdJSON := fs.String("proposer-cmd", "", "JSON array command for --proposer cmd")
	baseURL := fs.String("llm-base-url", "", "OpenAI-compatible base URL")
	model := fs.String("llm-model", "", "LLM model name")
	kbDir := fs.String("kb-dir", "", "read-only knowledge base directory (auto-discovers KARSI_KB_DIR, ./kb, or bundle kb/)")
	memRoot := fs.String("memory-root", "", "optional memory store root")
	adapterSpec := fs.String("adapter-spec", "", "JSON spec path for adapter-cmd")
	adapterCmdJSON := fs.String("adapter-cmd", "", "optional JSON array custom adapter")
	outDir := fs.String("output-dir", "", "output directory")
	skipT0 := fs.Bool("skip-t0", false, "skip T0 lint")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "cold flush bytes")
	cfgFile := fs.String("config", "", "optional JSON file with OptimizeConfig fields")
	stream := fs.Bool("stream", true, "enable SSE streaming with sliding chunk timeout for slow self-hosted LLMs")
	chunkTimeout := fs.Duration("chunk-timeout", 120*time.Second, "per-chunk SSE idle deadline")
	apiKeyEnv := fs.String("api-key-env", "KARSI_LLM_API_KEY", "env var holding LLM API key")
	allowNoKey := fs.Bool("allow-no-api-key", false, "allow key-free self-hosted endpoints")
	prefetch := fs.Int("prefetch", 0, "async LLM prefetch depth (1 overlaps slow LLM generation N+1 with GPU eval N)")
	batchSize := fs.Int("batch-size", 2, "max proposals requested per LLM turn")
	maxBriefBytes := fs.Int("max-brief-bytes", brief.DefaultMaxBytes, "strict byte cap for single-turn brief")
	archSpecPath := fs.String("arch-spec", "", "optional external hardware ArchSpec JSON")
	enableRouter := fs.Bool("enable-auto-router", false, "synthesize dispatch_router.json and dispatch_router.h")
	rsiInterval := fs.Int("rsi-dream-interval", 0, "run RSI dream->gate->apply every N episodes (0 disables)")
	stateFile := fs.String("state-file", "", "optional checkpoint path for resume")
	disableThinking := fs.Bool("disable-thinking", false, "disable reasoning tokens on all Executor turns (preserves KV cache across turns)")
	plannerDisableThinking := fs.Bool("planner-disable-thinking", false, "disable reasoning tokens on all Planner turns")
	disableThinkingOnRepair := fs.Bool("disable-thinking-on-repair", true, "disable reasoning tokens on repair turns")
	responseFormatJSON := fs.Bool("response-format-json", false, "request JSON-object response format from OpenAI-compatible endpoints")
	thinkingBudget := fs.Int("thinking-budget", 0, "optional max_tokens cap for proposal turns")
	repairThinkingBudget := fs.Int("repair-thinking-budget", 0, "optional max_tokens cap for repair turns")
	enableCrossover := fs.Bool("enable-crossover", true, "attempt zero-LLM-turn orthogonal diff crossover on winners")
	disableEarlyStop := fs.Bool("disable-early-stop", false, "disable T1 shape early stopping")
	devicesStr := fs.String("devices", "", "comma-separated GPU device indices (e.g. 0,1,2)")
	lintPolicyPath := fs.String("lint-policy", "", "optional JSON PreflightPolicy for T0 lint")
	var llmHeaders headerFlags
	fs.Var(&llmHeaders, "llm-header", "extra HTTP header 'Name: value' for --proposer openai (repeatable)")
	llmMaxTokens := fs.Int("llm-max-tokens", 0, "optional max_tokens for every LLM call")
	llmTemp := fs.Float64("llm-temperature", -1, "optional sampling temperature (default: proposer default)")
	llmExtraJSON := fs.String("llm-extra-body", "", "optional JSON object merged into the chat/completions body")
	reasoningEffort := fs.String("reasoning-effort", "", "optional reasoning_effort (low|medium|high) for Executor")
	plannerModel := fs.String("planner-model", "", "optional Planner model name enabling Plan-Execute orchestration")
	plannerBaseURL := fs.String("planner-base-url", "", "optional Planner OpenAI-compatible base URL (defaults to --llm-base-url)")
	plannerAPIKeyEnv := fs.String("planner-api-key-env", "", "optional Planner API key env var (defaults to --api-key-env)")
	plannerEffort := fs.String("planner-reasoning-effort", "", "optional Planner reasoning_effort (low|medium|high)")
	plannerThinkingBudget := fs.Int("planner-thinking-budget", 0, "optional Planner max_tokens cap")
	planHorizon := fs.Int("plan-horizon", 0, "steps per plan in Plan-Execute mode (default 3)")
	orchestratorMode := fs.String("orchestrator-mode", "auto", "auto|plan-execute|pipelined|sequential")
	prefixSession := fs.Bool("prefix-session", true, "enable append-only PrefixSession for >=97% warm KV cache hit")
	thinkingDialect := fs.String("thinking-dialect", "auto", "auto|thinking_obj|vllm_kwargs|reasoning_effort|none")
	plannerThinkingDialect := fs.String("planner-thinking-dialect", "auto", "auto|thinking_obj|vllm_kwargs|reasoning_effort|none")
	maxReasoningChars := fs.Int("max-reasoning-chars", 0, "abort runaway reasoning streams after N chars with no content (0 disables)")
	optResidentCmdJSON := fs.String("resident-cmd", "", "optional JSON array persistent T1 worker (T2 stays isolated)")
	optDBPath := fs.String("db", "", "optional SQLite store DB path for search nodes, probe_events, and scheduler_jobs")
	optCampaignID := fs.String("campaign-id", "default", "campaign ID used when --db is set")
	optSealRoot := fs.String("seal-root", "", "optional root dir to verify sealed campaign manifest before running")
	optUseToolLoop := fs.Bool("use-tool-loop", false, "enable unified L3 tool micro-loop orchestrator when using gateway client")
	autoDay0Tune := fs.Bool("auto-day0-tune", true, "run Day-0 zero-LLM knob discovery sweep before LLM Turn 0")
	day0MaxTrials := fs.Int("day0-max-trials", 12, "max trials for Day-0 zero-LLM knob sweep")
	t1PrunePct := fs.Float64("t1-prune-pct", -2.0, "T1 regression pruning threshold % (0 disables)")
	t1AuditRate := fs.Float64("t1-audit-rate", 0.10, "deterministic fraction of T1-pruned candidates audited at T2")
	adaptiveT2 := fs.Bool("adaptive-t2", true, "auto-escalate <2% gains to >=8 pairs and fast-path >=20% gains")
	hashlineEdits := fs.Bool("hashline-edits", true, "enable LINE#HASH anchors in PrefixSession for compact edits")
	guidedJSON := fs.Bool("guided-json", true, "enable json_schema -> guided_json -> json_object auto-strip cascade")
	longHorizon := fs.Bool("long-horizon", true, "enable evo Population/BehaviorGrid/PUCT & Bandit warm-start")
	_ = fs.Parse(args)

	setFlags := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })

	var ocfg search.OptimizeConfig
	if *cfgFile != "" {
		rawCfg, rerr := os.ReadFile(*cfgFile)
		if rerr != nil {
			return rerr
		}
		if jerr := json.Unmarshal(rawCfg, &ocfg); jerr != nil {
			return fmt.Errorf("parse --config: %w", jerr)
		}
	}

	cases, err := parseCaseList(*casesStr)
	if err != nil {
		return err
	}
	if setFlags["cases"] || len(ocfg.Cases) == 0 {
		ocfg.Cases = cases
	}
	var prop search.Proposer
	switch *proposerKind {
	case "cmd":
		var cmd []string
		if err := json.Unmarshal([]byte(*proposerCmdJSON), &cmd); err != nil || len(cmd) == 0 {
			return fmt.Errorf("--proposer-cmd JSON array is required for --proposer cmd")
		}
		prop = &search.CmdProposer{Cmd: cmd}
	case "openai":
		op := &search.OpenAICompatProposer{
			BaseURL:                 *baseURL,
			Model:                   *model,
			APIKeyEnv:               *apiKeyEnv,
			AllowNoAPIKey:           *allowNoKey,
			Stream:                  *stream,
			ChunkTimeout:            *chunkTimeout,
			ResponseFormatJSON:      *responseFormatJSON,
			DisableThinking:         *disableThinking,
			DisableThinkingOnRepair: *disableThinkingOnRepair,
			ReasoningEffort:         *reasoningEffort,
			ThinkingDialect:         *thinkingDialect,
			MaxReasoningChars:       *maxReasoningChars,
			ThinkingBudget:          *thinkingBudget,
			RepairThinkingBudget:    *repairThinkingBudget,
			ExtraHeaders:            llmHeaders.m,
			MaxTokens:               *llmMaxTokens,
		}
		if *llmTemp >= 0 {
			t := *llmTemp
			op.Temperature = &t
		}
		if *llmExtraJSON != "" {
			if jerr := json.Unmarshal([]byte(*llmExtraJSON), &op.ExtraBody); jerr != nil {
				return fmt.Errorf("invalid --llm-extra-body JSON: %w", jerr)
			}
		}
		prop = op
	case "mock":
		prop = &search.MockProposer{}
	default:
		return fmt.Errorf("unknown proposer %q", *proposerKind)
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
	var kbs *kb.Store
	if resolvedKB := kb.DiscoverDir(*kbDir); resolvedKB != "" {
		if _, serr := os.Stat(resolvedKB); serr == nil {
			kbs, _ = kb.Load(resolvedKB)
		}
	}
	arch, err := profiler.LoadArchSpec(*archSpecPath)
	if err != nil {
		return err
	}
	ar, err := resolveAdapterRunner(*adapterSpec, *adapterCmdJSON)
	if err != nil {
		return err
	}
	if setFlags["control"] || ocfg.ControlPath == "" {
		ocfg.ControlPath = *ctrl
	}
	if setFlags["strategy"] || ocfg.Strategy == "" {
		ocfg.Strategy = search.Strategy(*strategy)
	}
	if setFlags["budget"] || ocfg.Budget == 0 {
		ocfg.Budget = *budget
	}
	if setFlags["max-repairs"] || ocfg.MaxRepairAttempts == 0 {
		ocfg.MaxRepairAttempts = *maxRepairs
	}
	if setFlags["prefetch"] || ocfg.PrefetchDepth == 0 {
		ocfg.PrefetchDepth = *prefetch
	}
	if setFlags["batch-size"] || ocfg.BatchSize == 0 {
		ocfg.BatchSize = *batchSize
	}
	if setFlags["max-brief-bytes"] || ocfg.MaxBriefBytes == 0 {
		ocfg.MaxBriefBytes = *maxBriefBytes
	}
	if setFlags["output-dir"] || ocfg.OutputDir == "" {
		ocfg.OutputDir = *outDir
	}
	if setFlags["state-file"] || ocfg.StateFile == "" {
		ocfg.StateFile = *stateFile
	}
	if setFlags["rsi-dream-interval"] || ocfg.RSIDreamInterval == 0 {
		ocfg.RSIDreamInterval = *rsiInterval
	}
	if setFlags["enable-auto-router"] || *enableRouter {
		ocfg.EnableAutoRouter = *enableRouter
	}
	if setFlags["enable-crossover"] {
		ocfg.EnableCrossover = *enableCrossover
	} else if !ocfg.EnableCrossover {
		ocfg.EnableCrossover = *enableCrossover
	}
	if setFlags["disable-early-stop"] || *disableEarlyStop {
		ocfg.DisableEarlyStop = *disableEarlyStop
	}
	if setFlags["devices"] && *devicesStr != "" {
		devs, derr := parseCaseList(*devicesStr)
		if derr != nil {
			return fmt.Errorf("invalid --devices: %w", derr)
		}
		ocfg.DeviceIndices = devs
	}
	if arch != nil {
		ocfg.ArchSpec = arch
	}
	ocfg.Proposer = prop
	ocfg.Adapter = ar
	ocfg.Verifier = c
	ocfg.MemoryStore = st
	ocfg.KBStore = kbs
	ocfg.SkipT0 = ocfg.SkipT0 || *skipT0
	if setFlags["timing-mode"] || ocfg.TimingMode == "" {
		ocfg.TimingMode = *timingMode
	}
	if setFlags["flush-bytes"] || ocfg.FlushBytes == 0 {
		ocfg.FlushBytes = *flushBytes
	}
	if *lintPolicyPath != "" {
		pol, perr := loadLintPolicy(*lintPolicyPath)
		if perr != nil {
			return perr
		}
		ocfg.LintPolicy = pol
	}
	if setFlags["orchestrator-mode"] || ocfg.OrchestratorMode == "" {
		ocfg.OrchestratorMode = *orchestratorMode
	}
	if setFlags["prefix-session"] || ocfg.EnablePrefixSession == nil {
		ps := *prefixSession
		ocfg.EnablePrefixSession = &ps
	}
	if *plannerModel != "" || *plannerEffort != "" {
		pBase := *plannerBaseURL
		if pBase == "" {
			pBase = *baseURL
		}
		pKey := *plannerAPIKeyEnv
		if pKey == "" {
			pKey = *apiKeyEnv
		}
		pMod := *plannerModel
		if pMod == "" {
			pMod = *model
		}
		// Clone headers for Planner; append "-planner" to session header when Planner and Executor
		// will NOT share a PrefixSession so Planner never evicts Executor's KV cache slot.
		pHeaders := make(map[string]string, len(llmHeaders.m))
		for k, v := range llmHeaders.m {
			pHeaders[k] = v
		}
		sameSession := pBase == *baseURL &&
			pMod == *model &&
			strings.ToLower(strings.TrimSpace(*plannerThinkingDialect)) == strings.ToLower(strings.TrimSpace(*thinkingDialect)) &&
			strings.ToLower(strings.TrimSpace(*plannerEffort)) == strings.ToLower(strings.TrimSpace(*reasoningEffort)) &&
			*plannerDisableThinking == *disableThinking
		if !sameSession {
			for k, v := range pHeaders {
				if strings.EqualFold(k, "x-opencode-session") && v != "" && !strings.HasSuffix(v, "-planner") {
					pHeaders[k] = v + "-planner"
				}
			}
		}
		pOp := &search.OpenAICompatProposer{
			BaseURL:            pBase,
			Model:              pMod,
			APIKeyEnv:          pKey,
			AllowNoAPIKey:      *allowNoKey,
			Stream:             *stream,
			ChunkTimeout:       *chunkTimeout,
			ResponseFormatJSON: *responseFormatJSON,
			DisableThinking:    *plannerDisableThinking,
			ReasoningEffort:    *plannerEffort,
			ThinkingDialect:    *plannerThinkingDialect,
			MaxReasoningChars:  *maxReasoningChars,
			ThinkingBudget:     *plannerThinkingBudget,
			ExtraHeaders:       pHeaders,
		}
		if *llmTemp >= 0 {
			t := *llmTemp
			pOp.Temperature = &t
		}
		if *llmExtraJSON != "" {
			if jerr := json.Unmarshal([]byte(*llmExtraJSON), &pOp.ExtraBody); jerr != nil {
				return fmt.Errorf("invalid --llm-extra-body JSON: %w", jerr)
			}
		}
		ocfg.Planner = pOp
	}
	if setFlags["plan-horizon"] && *planHorizon > 0 {
		ocfg.PlanHorizon = *planHorizon
	}
	if setFlags["auto-day0-tune"] || ocfg.AutoDay0Tune == nil {
		v := *autoDay0Tune
		ocfg.AutoDay0Tune = &v
	}
	if setFlags["day0-max-trials"] || ocfg.Day0MaxTrials == 0 {
		ocfg.Day0MaxTrials = *day0MaxTrials
	}
	if setFlags["t1-prune-pct"] || ocfg.T1PruneMaxRegressionPct == 0 {
		ocfg.T1PruneMaxRegressionPct = *t1PrunePct
	}
	if setFlags["t1-audit-rate"] || ocfg.T1PruneAuditRate == 0 {
		ocfg.T1PruneAuditRate = *t1AuditRate
	}
	if setFlags["adaptive-t2"] || !ocfg.AdaptiveT2 {
		ocfg.AdaptiveT2 = *adaptiveT2
	}
	if setFlags["hashline-edits"] || !ocfg.EnableHashlineEdits {
		ocfg.EnableHashlineEdits = *hashlineEdits
	}
	if setFlags["guided-json"] || !ocfg.EnableGuidedJSON {
		ocfg.EnableGuidedJSON = *guidedJSON
	}
	if setFlags["long-horizon"] || !ocfg.EnableLongHorizon {
		ocfg.EnableLongHorizon = *longHorizon
	}
	if *optDBPath != "" {
		db, derr := store.Open(*optDBPath)
		if derr != nil {
			return derr
		}
		defer db.Close()
		if eerr := db.EnsureCampaign(context.Background(), *optCampaignID, *optCampaignID); eerr != nil {
			return fmt.Errorf("ensure campaign %q: %w", *optCampaignID, eerr)
		}
		ocfg.Store = db
		ocfg.CampaignID = *optCampaignID
		if *optSealRoot != "" {
			ocfg.SealRoot = *optSealRoot
		}
	}
	if *optUseToolLoop {
		ocfg.UseToolMicroLoop = true
		if op, ok := prop.(*search.OpenAICompatProposer); ok {
			dialect := gateway.ThinkingDialect(strings.ToLower(strings.TrimSpace(op.ThinkingDialect)))
			if dialect == "" {
				dialect = gateway.DialectAuto
			}
			strongMode := gateway.ThinkingHigh
			if op.DisableThinking {
				strongMode = gateway.ThinkingOff
			} else if op.ReasoningEffort != "" {
				strongMode = gateway.ThinkingMode(strings.ToLower(strings.TrimSpace(op.ReasoningEffort)))
			}
			repairMode := gateway.ThinkingOff
			if !op.DisableThinking && !op.DisableThinkingOnRepair {
				repairMode = strongMode
			}
			ocfg.OrchestrateClient = gateway.NewLLMClient(map[string]gateway.RoleProfile{
				"strong_proposer": {
					Name:               "strong_proposer",
					BaseURL:            op.BaseURL,
					Model:              op.Model,
					APIKeyEnv:          op.APIKeyEnv,
					AllowNoAPIKey:      op.AllowNoAPIKey,
					ThinkingDialect:    dialect,
					ThinkingMode:       strongMode,
					MaxTokens:          op.MaxTokens,
					ThinkingCharCap:    op.MaxReasoningChars,
					Concurrency:        1,
					Stream:             op.Stream,
					ChunkTimeout:       op.ChunkTimeout,
					ResponseFormatJSON: op.ResponseFormatJSON,
					ExtraHeaders:       op.ExtraHeaders,
					ExtraBody:          op.ExtraBody,
				},
				"fast_worker": {
					Name:               "fast_worker",
					BaseURL:            op.BaseURL,
					Model:              op.Model,
					APIKeyEnv:          op.APIKeyEnv,
					AllowNoAPIKey:      op.AllowNoAPIKey,
					ThinkingDialect:    dialect,
					ThinkingMode:       repairMode,
					MaxTokens:          op.MaxTokens,
					ThinkingCharCap:    op.MaxReasoningChars,
					Concurrency:        1,
					Stream:             op.Stream,
					ChunkTimeout:       op.ChunkTimeout,
					ResponseFormatJSON: op.ResponseFormatJSON,
					ExtraHeaders:       op.ExtraHeaders,
					ExtraBody:          op.ExtraBody,
				},
				"repairer": {
					Name:               "repairer",
					BaseURL:            op.BaseURL,
					Model:              op.Model,
					APIKeyEnv:          op.APIKeyEnv,
					AllowNoAPIKey:      op.AllowNoAPIKey,
					ThinkingDialect:    dialect,
					ThinkingMode:       repairMode,
					MaxTokens:          op.MaxTokens,
					ThinkingCharCap:    op.MaxReasoningChars,
					Concurrency:        1,
					Stream:             op.Stream,
					ChunkTimeout:       op.ChunkTimeout,
					ResponseFormatJSON: op.ResponseFormatJSON,
					ExtraHeaders:       op.ExtraHeaders,
					ExtraBody:          op.ExtraBody,
				},
			})
			ocfg.Proposer = nil
		}
	}
	configDir := ""
	if *cfgFile != "" {
		if absCfg, aerr := filepath.Abs(*cfgFile); aerr == nil {
			configDir = filepath.Dir(absCfg)
		}
	}
	specDir := configDir
	if *adapterSpec != "" {
		if absSpec, aerr := filepath.Abs(*adapterSpec); aerr == nil {
			specDir = filepath.Dir(absSpec)
		}
	}
	if len(ocfg.ProfileCmd) > 0 {
		ocfg.ProfileCmd = expandProfileCmdVars(ocfg.ProfileCmd, specDir, configDir)
	}
	if *optResidentCmdJSON != "" {
		var rcmd []string
		if jerr := json.Unmarshal([]byte(*optResidentCmdJSON), &rcmd); jerr != nil || len(rcmd) == 0 {
			return fmt.Errorf("invalid --resident-cmd JSON array")
		}
		ocfg.ResidentCmd = rcmd
	}
	if len(ocfg.ResidentCmd) > 0 {
		expanded := expandProfileCmdVars(ocfg.ResidentCmd, specDir, configDir)
		rw := &adapter.ResidentWorker{Cmd: expanded}
		defer rw.Close()
		ocfg.T1Resident = rw
	}
	sum, err := search.RunOptimize(context.Background(), ocfg)
	if err != nil {
		return err
	}
	return printJSON(sum)
}

func expandProfileCmdVars(cmd []string, specDir, configDir string) []string {
	out := make([]string, len(cmd))
	for i, a := range cmd {
		if specDir != "" {
			a = strings.ReplaceAll(a, "{spec_dir}", specDir)
		}
		if configDir != "" {
			a = strings.ReplaceAll(a, "{config_dir}", configDir)
		}
		out[i] = a
	}
	return out
}

func cmdBench(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: bench <amdahl|flashinfer-import|byte-floor|roofline|router-fit> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("bench "+sub, flag.ExitOnError)
	file := fs.String("file", "", "input JSON/CSV file")
	measuredUs := fs.Float64("measured-us", 0, "measured latency in us")
	flops := fs.Float64("flops", 0, "FLOPs")
	bytesVal := fs.Float64("bytes", 0, "bytes transferred")
	peakGflops := fs.Float64("peak-gflops", 0, "peak GFLOPS")
	bwGbps := fs.Float64("bandwidth-gbps", 0, "bandwidth GB/s")
	launchUs := fs.Float64("launch-us", 0, "launch floor us")
	tol := fs.Float64("tolerance", 0.05, "byte-floor tolerance")
	budget := fs.Int("budget", 2, "router fit budget")
	archSpecPath := fs.String("arch-spec", "", "external hardware ArchSpec JSON for attention-roofline")
	emitHeader := fs.String("emit-header", "", "optional output path for C/C++ dispatch_router.h")
	_ = fs.Parse(args[1:])

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	switch sub {
	case "amdahl":
		ops, err := bench.LoadAmdahlOps(*file)
		if err != nil {
			return err
		}
		rep, err := c.AmdahlRank(ops)
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "flashinfer-import":
		sum, err := bench.ImportFlashInferTrace(*file)
		if err != nil {
			return err
		}
		return printJSON(sum)
	case "byte-floor":
		res, err := c.ByteFloor(*measuredUs, uint64(*bytesVal), *bwGbps, *launchUs, *tol)
		if err != nil {
			return err
		}
		return printJSON(res)
	case "roofline":
		res, err := c.Roofline(*measuredUs, *flops, *bytesVal, *peakGflops, *bwGbps, *launchUs)
		if err != nil {
			return err
		}
		return printJSON(res)
	case "router-fit":
		raw, err := os.ReadFile(*file)
		if err != nil {
			return err
		}
		var inp struct {
			Features     [][]float64 `json:"features"`
			Latencies    [][]float64 `json:"latencies"`
			Fallback     int         `json:"fallback"`
			Strategy     string      `json:"strategy"`
			FeatureNames []string    `json:"feature_names"`
			VariantIDs   []string    `json:"variant_ids"`
		}
		if err := json.Unmarshal(raw, &inp); err != nil {
			return err
		}
		res, err := c.FitRouterReport(inp.Features, inp.Latencies, *budget, inp.Fallback, inp.Strategy)
		if err != nil {
			return err
		}
		if *emitHeader != "" {
			vids := inp.VariantIDs
			if len(vids) == 0 && len(inp.Latencies) > 0 {
				vids = make([]string, len(inp.Latencies[0]))
				for i := range vids {
					vids[i] = fmt.Sprintf("variant_%d", i)
				}
			}
			fnames := inp.FeatureNames
			if len(fnames) == 0 && len(inp.Features) > 0 {
				fnames = make([]string, len(inp.Features[0]))
				for i := range fnames {
					fnames[i] = fmt.Sprintf("f%d", i)
				}
			}
			hdr := search.RenderDispatchHeader(res, fnames, vids)
			if err := os.WriteFile(*emitHeader, []byte(hdr), 0o644); err != nil {
				return err
			}
		}
		return printJSON(res)
	case "attention-roofline":
		raw, err := os.ReadFile(*file)
		if err != nil {
			return err
		}
		arch, err := profiler.LoadArchSpec(*archSpecPath)
		if err != nil {
			return err
		}
		if arch == nil {
			return fmt.Errorf("--arch-spec is required for attention-roofline")
		}
		trimmed := strings.TrimSpace(string(raw))
		if strings.HasPrefix(trimmed, "[") {
			var items []struct {
				Name string `json:"name,omitempty"`
				verify.AttentionWorkloadSpec
			}
			if err := json.Unmarshal([]byte(trimmed), &items); err != nil {
				return err
			}
			type rankedItem struct {
				Name   string                         `json:"name,omitempty"`
				Report verify.AttentionRooflineReport `json:"report"`
			}
			results := make([]rankedItem, 0, len(items))
			for _, it := range items {
				rep, rerr := c.AttentionRoofline(it.AttentionWorkloadSpec, *arch)
				if rerr != nil {
					return fmt.Errorf("workload %q: %w", it.Name, rerr)
				}
				results = append(results, rankedItem{Name: it.Name, Report: rep})
			}
			sort.Slice(results, func(i, j int) bool {
				return results[i].Report.HeadroomUs > results[j].Report.HeadroomUs
			})
			return printJSON(results)
		}
		var w verify.AttentionWorkloadSpec
		if err := json.Unmarshal([]byte(trimmed), &w); err != nil {
			return err
		}
		rep, err := c.AttentionRoofline(w, *arch)
		if err != nil {
			return err
		}
		return printJSON(rep)
	case "calibrate-proxy":
		if *file == "" {
			return fmt.Errorf("--file <anchors.json> is required for bench calibrate-proxy")
		}
		raw, err := os.ReadFile(*file)
		if err != nil {
			return err
		}
		var anchors []bench.ProxyAnchor
		if err := json.Unmarshal(raw, &anchors); err != nil {
			return fmt.Errorf("parse calibrate-proxy anchors: %w", err)
		}
		rep, err := bench.CalibrateProxy(anchors)
		if err != nil {
			return err
		}
		if err := printJSON(rep); err != nil {
			return err
		}
		if rep.Verdict != "PASS" {
			os.Exit(1)
		}
		return nil
	default:
		return fmt.Errorf("unknown bench subcommand %q", sub)
	}
}

func cmdQueue(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: queue <enqueue|tick|drain|status|cancel|collect|pool-status> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("queue "+sub, flag.ExitOnError)
	dir := fs.String("dir", ".karsi-queue", "queue directory")
	id := fs.String("id", "", "job ID")
	cmdJSON := fs.String("cmd-json", "", "JSON array command")
	transport := fs.String("transport", "local", "local|ssh")
	sshHost := fs.String("ssh-host", "", "SSH host for remote transport")
	remoteDir := fs.String("remote-dir", "", "remote directory for SSH transport")
	slotsStr := fs.String("slots", "slot-0", "comma-separated pool slot names")
	attemptDir := fs.String("attempt-dir", "", "attempt directory for collect")
	destDir := fs.String("dest-dir", "", "destination directory for collect")
	timeout := fs.Duration("timeout", 60*time.Second, "drain timeout")
	_ = fs.Parse(args[1:])

	if sub == "collect" {
		out := *destDir
		if out == "" {
			out = filepath.Join(*attemptDir, "collected")
		}
		sum, err := runner.Collect(*attemptDir, out)
		if err != nil {
			return err
		}
		return printJSON(sum)
	}
	if sub == "pool-status" {
		slots := strings.Split(*slotsStr, ",")
		pool, err := queue.OpenPool(*dir, slots)
		if err != nil {
			return err
		}
		st, err := pool.Status()
		if err != nil {
			return err
		}
		return printJSON(st)
	}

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
		job, err := q.Enqueue(queue.EnqueueRequest{
			ID:        *id,
			Command:   cmd,
			Transport: *transport,
			SSHHost:   *sshHost,
			RemoteDir: *remoteDir,
		})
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
	kbDir := fs.String("kb-dir", "", "read-only knowledge base directory (auto-discovers KARSI_KB_DIR, ./kb, or bundle kb/)")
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
	srv := &mcp.Server{Memory: st, Verifier: c, Queue: q, Adapter: ar, KBDir: kb.DiscoverDir(*kbDir)}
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

	fmt.Println("\n=== 5. Offline Profiler Diagnosis (Zero GPU, 3-Limit Occupancy + mcProfiler Trap Guard) ===")
	demoProf := filepath.Join(tmp, "mcprof.json")
	_ = os.WriteFile(demoProf, []byte(`{"kernels":[{"name":"demo_attn","device_time_us":6.4,"grid_ctas":256,"threads_per_block":128,"registers_per_thread":96,"shared_mem_bytes":16384,"total_cycles":8210}]}`), 0o644)
	demoArch := filepath.Join(tmp, "arch.json")
	_ = os.WriteFile(demoArch, []byte(`{"name":"generic-demo-gpu","num_cus":100,"max_threads_per_cu":2048,"max_regs_per_cu":131072,"max_shared_mem_per_cu_bytes":65536,"max_blocks_per_cu":16}`), 0o644)
	prep, err := profiler.Run(profiler.RunConfig{
		Backend:      profiler.BackendMcProfiler,
		ParseFile:    demoProf,
		ArchSpecPath: demoArch,
		Verifier:     c,
	})
	if err != nil {
		return err
	}
	fmt.Printf("  coverage=%s bottleneck=%s limiting=%s single_wave=%v warnings=%d\n",
		prep.Coverage.Overall, prep.Kernels[0].Bottleneck, prep.Kernels[0].Occupancy.LimitingFactor,
		*prep.Kernels[0].Occupancy.SingleWave, len(prep.Warnings))

	fmt.Println("\n=== 6. KB Search + ptxas Spill Diag + RLVR Export ===")
	if kbs, kerr := kb.Load(kb.DiscoverDir("")); kerr == nil {
		khits := kbs.Search("register spill occupancy", 2)
		fmt.Printf("  kb cards=%d top_hit=%s\n", len(kbs.List()), khits[0].ID)
	}
	ptx, err := c.ParsePtxas("ptxas info : Compiling entry function 'demo_k'\nptxas info : Used 168 registers, 8192 bytes smem, 32 bytes lmem, 16 bytes spill stores, 16 bytes spill loads\n")
	if err != nil {
		return err
	}
	fmt.Printf("  ptxas has_spills=%v total_spill_bytes=%d\n", ptx.HasSpills, ptx.TotalSpillBytes)
	rlvr, err := store.ExportRLVR(memory.RLVRExportOptions{
		OutPath:        filepath.Join(tmp, "rlvr.jsonl"),
		IncludeSources: true,
	})
	if err != nil {
		return err
	}
	fmt.Printf("  rlvr exported=%d positive=%d anti_hack_neg=%d\n",
		rlvr.Exported, rlvr.PositiveCount, rlvr.AntiHackNegatives)
	return nil
}

func cmdProbe(args []string) error {
	fs := flag.NewFlagSet("probe", flag.ContinueOnError)
	runHost := fs.Bool("host", true, "run host resource probe")
	minFreeMem := fs.Int("min-free-mem-mb", 0, "minimum free RAM threshold in MB")
	maxRunProcs := fs.Int("max-runnable-procs", 0, "maximum runnable processes threshold")
	gpuBackend := fs.String("gpu", "noop", "GPU probe backend: noop|mock|nvidia-smi|rocm-smi|mx-smi")
	device := fs.Int("device", 0, "GPU device index")
	maxUtil := fs.Int("max-util-pct", 0, "optional max GPU utilization threshold (0 disables)")
	dbPath := fs.String("db", "", "optional SQLite DB path to persist probe_events")
	if err := fs.Parse(args); err != nil {
		return err
	}

	reg := probe.NewRegistry()
	if *dbPath != "" {
		db, err := store.Open(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		reg.WithStore(db)
	}
	if *runHost {
		reg.Register(probe.HostProbe{Config: probe.HostConfig{
			ID:               "host",
			MinFreeMemMB:     *minFreeMem,
			MaxRunnableProcs: *maxRunProcs,
		}})
	}
	if *gpuBackend != "" {
		gp, err := probe.NewGPUProbe(probe.GPUConfig{
			ID:          fmt.Sprintf("gpu-%d", *device),
			Backend:     *gpuBackend,
			DeviceIndex: *device,
			MaxUtilPct:  *maxUtil,
		})
		if err != nil {
			return err
		}
		reg.Register(gp)
	}

	reps := reg.RunAll(context.Background())
	if err := printJSON(reps); err != nil {
		return err
	}
	for _, rep := range reps {
		if !rep.Passed() {
			return fmt.Errorf("probe %q failed (%s)", rep.ProbeID, rep.Status)
		}
	}
	return nil
}
