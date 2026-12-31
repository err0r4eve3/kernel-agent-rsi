package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdProfile(args []string) error {
	fs := flag.NewFlagSet("profile", flag.ExitOnError)
	backend := fs.String("backend", "", "auto|ncu|nsys|mcprofiler|mctracer|rocprofv3|custom")
	cacheDir := fs.String("cache-dir", "", "optional candidate cache dir scanned for lowered IR & cycle traces in --backend auto")
	profilerBin := fs.String("profiler-bin", "", "optional explicit profiler binary path")
	parseFile := fs.String("parse-file", "", "offline report file or directory (zero GPU)")
	archSpec := fs.String("arch-spec", "", "external hardware arch spec JSON")
	configPath := fs.String("config", "", "optional profiler config path (e.g. mcprofiler --config)")
	metrics := fs.String("metrics", "", "optional comma-separated metric list (ncu)")
	kernelName := fs.String("kernel-name", "", "optional kernel name regex filter")
	timeoutSec := fs.Int("timeout-sec", 180, "profiler timeout in seconds")
	memRoot := fs.String("memory-root", "", "optional memory store root to archive profile episode")
	customCmdJSON := fs.String("custom-cmd", "", "JSON array command template for custom backend")
	_ = fs.Parse(args)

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
	cctx, hasCamp, err := resolveCLIActiveCampaign()
	if err != nil {
		return err
	}
	var st *memory.Store
	resolvedMem := *memRoot
	if !flagWasSet(fs, "memory-root") && hasCamp && cctx.scope.MemoryRoot != "" {
		resolvedMem = cctx.scope.MemoryRoot
	}
	if resolvedMem != "" && !store.IsDisabledPath(resolvedMem) {
		st, err = memory.Open(resolvedMem, c)
		if err != nil {
			observeCLIError(cctx, hasCamp, "profile_analyze", err)
			return err
		}
		defer st.Close()
	}
	campArch, resolvedParseFile, perr := resolveCLIProfileInputs(cctx, hasCamp, *archSpec, *parseFile)
	if perr != nil {
		observeCLIError(cctx, hasCamp, "profile_analyze", perr)
		return perr
	}
	devIdx := 0
	profCtx := context.Background()
	if hasCamp {
		devIdx = cctx.scope.DeviceIndex
		if resolvedParseFile == "" && cctx.scope.CampaignDBPath != "" && cctx.campaignID != "" {
			db, derr := store.Open(cctx.scope.CampaignDBPath)
			if derr != nil {
				observeCLIError(cctx, hasCamp, "profile_analyze", derr)
				return derr
			}
			defer db.Close()
			sched, pre := scheduler.NewCampaignJobScheduler(db, cctx.campaignID, devIdx)
			profCtx = profiler.WithScheduler(profCtx, sched, cctx.campaignID, pre...)
		}
	}
	runCfg := profiler.RunConfig{
		Ctx:         profCtx,
		Backend:     *backend,
		ProfilerBin: *profilerBin,
		ParseFile:   resolvedParseFile,
		ArchSpec:    campArch,
		Command:     fs.Args(),
		CustomCmd:   customCmd,
		ConfigPath:  *configPath,
		Metrics:     *metrics,
		KernelName:  *kernelName,
		TimeoutSec:  *timeoutSec,
		DeviceIndex: devIdx,
		MemoryStore: st,
		Verifier:    c,
	}
	if resolvedParseFile != "" && (strings.TrimSpace(*backend) == "" || strings.EqualFold(strings.TrimSpace(*backend), "auto")) {
		runCfg.Backend = tools.InferOfflineProfileBackend(resolvedParseFile)
	}
	if resolvedParseFile == "" && strings.EqualFold(strings.TrimSpace(*backend), "auto") {
		if *archSpec != "" {
			arch, aerr := profiler.LoadArchSpec(*archSpec)
			if aerr != nil {
				observeCLIError(cctx, hasCamp, "profile_analyze", aerr)
				return aerr
			}
			runCfg.ArchSpec = arch
		}
		res := profiler.RunCascade(profiler.CascadeConfig{
			Base:            runCfg,
			ExplicitBackend: "auto",
			CacheDir:        *cacheDir,
			SearchRoots:     fs.Args(),
		})
		observeCLIRead(cctx, hasCamp, "profile_analyze", map[string]any{"backend": *backend, "parse_file": *parseFile}, res)
		return printJSON(res)
	}

	runCfg.ArchSpecPath = *archSpec
	rep, err := profiler.Run(runCfg)
	if err != nil {
		observeCLIError(cctx, hasCamp, "profile_analyze", err)
		return err
	}
	observeCLIRead(cctx, hasCamp, "profile_analyze", map[string]any{"backend": *backend, "parse_file": *parseFile}, rep)
	return printJSON(rep)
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
				case "-dir", "--dir", "-query", "--query", "-id", "--id", "-limit", "--limit", "-arch", "--arch":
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
	query := fs.String("query", "", "search query")
	cardID := fs.String("id", "", "card ID for kb get")
	arch := fs.String("arch", "", "optional target architecture filter (e.g. sm_89, gfx1100, maca)")
	limit := fs.Int("limit", 5, "max hits")
	flagArgs, posArgs := reorderTrailingFlags(args[1:])
	_ = fs.Parse(flagArgs)
	posArgs = append(posArgs, fs.Args()...)
	cctx, hasCamp, err := resolveCLIActiveCampaign()
	if err != nil {
		return err
	}
	if !hasCamp {
		if err := guardAmbiguousHoldoutCampaign("kb " + sub); err != nil {
			return err
		}
	}
	kbDir := *dir
	if kbDir == "" && hasCamp {
		kbDir = cctx.scope.KBDir
	}
	st, err := kb.Load(kb.DiscoverDir(kbDir))
	if err != nil {
		observeCLIError(cctx, hasCamp, "kb_"+sub, err)
		return err
	}
	var scope kb.SearchOptions
	if hasCamp {
		if scope, err = cctx.svc.ActiveKBScope(context.Background(), cctx.campaignID); err != nil {
			observeCLIError(cctx, hasCamp, "kb_"+sub, err)
			return err
		}
	}
	switch sub {
	case "list":
		hidden := st.SameTaskCards(scope.HoldoutTask)
		return printJSON(slices.DeleteFunc(st.List(), func(c kb.SearchHit) bool { return slices.Contains(hidden, c.ID) }))
	case "get":
		want := strings.TrimSpace(*cardID)
		if want == "" && len(posArgs) > 0 {
			want = strings.TrimSpace(posArgs[0])
		}
		if want == "" {
			return fmt.Errorf("kb get requires --id or a positional card ID")
		}
		var memStore *memory.Store
		if strings.HasPrefix(want, "opt-") {
			memRoot := store.MemoryDir("")
			if hasCamp && strings.TrimSpace(cctx.scope.MemoryRoot) != "" {
				memRoot = cctx.scope.MemoryRoot
			}
			if !store.IsDisabledPath(memRoot) {
				if vc, verr := verify.NewClient(""); verr == nil {
					defer vc.Close()
					if opened, merr := memory.Open(memRoot, vc); merr == nil {
						memStore = opened
						defer memStore.Close()
					}
				}
			}
		}
		sopts := scope
		if len(sopts.ExcludeCardIDs) == 0 && len(sopts.RatchetMultipliers) == 0 {
			rsiRoot := defaultCampaignRoot()
			if hasCamp && cctx.svc != nil {
				rsiRoot = cctx.svc.Root
			}
			sopts.ExcludeCardIDs, sopts.RatchetMultipliers = kb.LoadRatchetFilter(store.RSIDir(rsiRoot))
		}
		if strings.TrimSpace(*arch) != "" {
			sopts.RequireArch = strings.TrimSpace(*arch)
		}
		payload, found, lerr := tools.LookupKBCardOrEpisode(st, want, sopts, cctx.campaignID, memStore, false)
		if lerr != nil {
			observeCLIError(cctx, hasCamp, "kb_get", lerr)
			return lerr
		}
		if !found {
			msg := fmt.Sprintf("kb card %q not found", want)
			if m, ok := payload.(map[string]any); ok {
				if eText, _ := m["error"].(string); eText != "" {
					msg = eText
				}
			}
			err := fmt.Errorf("%s", msg)
			observeCLIError(cctx, hasCamp, "kb_get", err)
			return err
		}
		if m, ok := payload.(map[string]any); ok {
			if ep, hasEp := m["episode"]; hasEp {
				observeCLIRead(cctx, hasCamp, "kb_get", map[string]any{"id": want}, ep)
				return printJSON(ep)
			}
		}
		observeCLIRead(cctx, hasCamp, "kb_get", map[string]any{"id": want}, payload)
		return printJSON(payload)
	case "search":
		q := strings.TrimSpace(*query)
		if q == "" && len(posArgs) > 0 {
			q = strings.TrimSpace(strings.Join(posArgs, " "))
		}
		sopts := scope
		if len(sopts.ExcludeCardIDs) == 0 && len(sopts.RatchetMultipliers) == 0 {
			rsiRoot := defaultCampaignRoot()
			if hasCamp && cctx.svc != nil {
				rsiRoot = cctx.svc.Root
			}
			sopts.ExcludeCardIDs, sopts.RatchetMultipliers = kb.LoadRatchetFilter(store.RSIDir(rsiRoot))
		}
		sopts.Limit = *limit
		sopts.MaxSnippetRunes = kb.DefaultSnippetRunes
		if strings.TrimSpace(*arch) != "" {
			sopts.RequireArch = strings.TrimSpace(*arch)
		}
		hits := st.SearchWithOptions(q, sopts)
		observeCLIRead(cctx, hasCamp, "kb_search", map[string]any{"query": q}, map[string]any{"hits": hits})
		return printJSON(hits)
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
