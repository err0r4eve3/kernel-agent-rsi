package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdProfile(args []string) error {
	fs := flag.NewFlagSet("profile", flag.ExitOnError)
	backend := fs.String("backend", "", "auto|ncu|nsys|mcprofiler|mctracer|rocprofv3|custom")
	platformHint := fs.String("platform-hint", "", "optional arch/vendor hint for --backend auto (e.g. sm_80, xcore1500, gfx1100)")
	cacheDir := fs.String("cache-dir", "", "optional candidate cache dir scanned for lowered IR & cycle traces in --backend auto")
	profilerBin := fs.String("profiler-bin", "", "optional explicit profiler binary path")
	parseFile := fs.String("parse-file", "", "offline report file or directory (zero GPU)")
	stageTrace := fs.String("stage-trace", "", "optional stage/role globaltimer trace JSON for causal PM stall alignment")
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

	if strings.EqualFold(strings.TrimSpace(*backend), "auto") {
		arch, aerr := profiler.LoadArchSpec(*archSpec)
		if aerr != nil {
			return aerr
		}
		res := profiler.RunCascade(profiler.CascadeConfig{
			Base: profiler.RunConfig{
				Backend:        *backend,
				ProfilerBin:    *profilerBin,
				ParseFile:      *parseFile,
				StageTracePath: *stageTrace,
				ArchSpec:       arch,
				Command:        fs.Args(),
				CustomCmd:      customCmd,
				ConfigPath:     *configPath,
				Metrics:        *metrics,
				KernelName:     *kernelName,
				LaunchSkip:     *launchSkip,
				LaunchCount:    *launchCount,
				TimeoutSec:     *timeoutSec,
				MemoryStore:    st,
				EpisodeID:      *epID,
				Family:         *family,
				Cases:          cases,
				Verifier:       c,
			},
			ExplicitBackend: "auto",
			PlatformHint:    *platformHint,
			CacheDir:        *cacheDir,
		})
		return printJSON(res)
	}

	rep, err := profiler.Run(profiler.RunConfig{
		Backend:        *backend,
		ProfilerBin:    *profilerBin,
		ParseFile:      *parseFile,
		StageTracePath: *stageTrace,
		ArchSpecPath:   *archSpec,
		Command:        fs.Args(),
		CustomCmd:      customCmd,
		ConfigPath:     *configPath,
		Metrics:        *metrics,
		KernelName:     *kernelName,
		LaunchSkip:     *launchSkip,
		LaunchCount:    *launchCount,
		TimeoutSec:     *timeoutSec,
		MemoryStore:    st,
		EpisodeID:      *epID,
		Family:         *family,
		Cases:          cases,
		Verifier:       c,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func cmdBrief(args []string) error {
	fs := flag.NewFlagSet("brief", flag.ExitOnError)
	memRoot := fs.String("memory-root", store.MemoryDir(""), "memory store root")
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

func reorderTrailingFlags(args []string) ([]string, []string) {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		tok := args[i]
		if tok == "--" {
			pos = append(pos, args[i+1:]...)
			break
		}
		if strings.HasPrefix(tok, "-") && len(tok) > 1 {
			flags = append(flags, tok)
			if !strings.Contains(tok, "=") && i+1 < len(args) && !strings.HasPrefix(args[i+1], "-") {
				switch tok {
				case "-dir", "--dir", "-kb-dir", "--kb-dir", "-query", "--query", "-id", "--id", "-limit", "--limit", "-arch", "--arch":
					i++
					flags = append(flags, args[i])
				}
			}
			continue
		}
		pos = append(pos, tok)
	}
	return flags, pos
}

func cmdKB(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: kb <search|get|list> [query|id] [--dir kb] [--query q] [--id card_id] [--arch sm_89] [--limit 5]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("kb "+sub, flag.ExitOnError)
	dir := fs.String("dir", "", "read-only knowledge base directory (auto-discovers KARSI_KB_DIR, ./kb, or bundle kb/)")
	kbDirAlias := fs.String("kb-dir", "", "alias of --dir")
	query := fs.String("query", "", "search query")
	cardID := fs.String("id", "", "card ID for kb get")
	arch := fs.String("arch", "", "optional target architecture filter (e.g. sm_89, gfx1100, maca)")
	limit := fs.Int("limit", 5, "max hits")
	flagArgs, posArgs := reorderTrailingFlags(args[1:])
	_ = fs.Parse(flagArgs)
	posArgs = append(posArgs, fs.Args()...)
	effDir := *dir
	if effDir == "" {
		effDir = *kbDirAlias
	}
	st, err := kb.Load(kb.DiscoverDir(effDir))
	if err != nil {
		return err
	}
	switch sub {
	case "list":
		return printJSON(st.List())
	case "get":
		want := strings.TrimSpace(*cardID)
		if want == "" && len(posArgs) > 0 {
			want = strings.TrimSpace(posArgs[0])
		}
		if want == "" {
			return fmt.Errorf("kb get requires --id or a positional card ID")
		}
		c, ok := st.Get(want)
		if !ok {
			return fmt.Errorf("kb card %q not found", want)
		}
		return printJSON(c)
	case "search":
		q := strings.TrimSpace(*query)
		if q == "" && len(posArgs) > 0 {
			q = strings.TrimSpace(strings.Join(posArgs, " "))
		}
		if strings.TrimSpace(*arch) != "" {
			return printJSON(st.SearchWithOptions(q, kb.SearchOptions{
				Limit:           *limit,
				MaxSnippetRunes: kb.DefaultSnippetRunes,
				RequireArch:     strings.TrimSpace(*arch),
			}))
		}
		return printJSON(st.Search(q, *limit))
	default:
		return fmt.Errorf("unknown kb subcommand %q (want search|get|list)", sub)
	}
}

func cmdProbe(args []string) error {
	fs := flag.NewFlagSet("probe", flag.ContinueOnError)
	runHost := fs.Bool("host", true, "run host resource probe")
	runEnv := fs.Bool("env", false, "run hardware/toolchain environment fingerprint probe")
	minFreeMem := fs.Int("min-free-mem-mb", 0, "minimum free RAM threshold in MB")
	maxRunProcs := fs.Int("max-runnable-procs", 0, "maximum runnable processes threshold")
	gpuBackend := fs.String("gpu", "noop", "GPU probe backend: noop|mock|nvidia-smi|rocm-smi|mx-smi")
	device := fs.Int("device", 0, "GPU device index")
	maxUtil := fs.Int("max-util-pct", 0, "optional max GPU utilization threshold (0 disables)")
	dbPath := fs.String("db", "", "optional SQLite DB path to persist or query probe_events and scheduler_jobs")
	listEvents := fs.Bool("list-events", false, "list recent persisted probe_events from SQLite")
	listJobs := fs.Bool("list-jobs", false, "list recent persisted scheduler_jobs from SQLite")
	campaignID := fs.String("campaign", "", "optional campaign ID filter for --list-jobs")
	limit := fs.Int("limit", 20, "max rows returned for --list-events / --list-jobs")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *listEvents || *listJobs {
		db, err := openStoreDB(*dbPath)
		if err != nil {
			return err
		}
		defer db.Close()
		ctx := context.Background()
		out := map[string]any{}
		if *listEvents {
			evs, err := db.ListProbeEvents(ctx, "", *limit)
			if err != nil {
				return err
			}
			out["probe_events"] = evs
		}
		if *listJobs {
			jobs, err := db.ListSchedulerJobs(ctx, *campaignID, *limit)
			if err != nil {
				return err
			}
			out["scheduler_jobs"] = jobs
		}
		return printJSON(out)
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
	if *runEnv {
		envBackend := *gpuBackend
		if envBackend == "noop" {
			envBackend = "auto"
		}
		reg.Register(probe.EnvProbe{Config: probe.EnvProbeConfig{
			ID:          fmt.Sprintf("env-gpu-%d", *device),
			Backend:     envBackend,
			DeviceIndex: *device,
		}})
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
