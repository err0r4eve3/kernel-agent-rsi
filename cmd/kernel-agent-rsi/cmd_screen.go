package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdScreen(args []string) error {
	fs := flag.NewFlagSet("screen", flag.ExitOnError)
	cfgPath := fs.String("config", "", "optional optimize-config.json (timing_mode, flush_bytes, paired_*, monitor, promotion_rule, seed, lint_policy)")
	ctrl := fs.String("control", "", "control source file")
	cand := fs.String("candidate", "", "candidate source file")
	casesStr := fs.String("cases", "1", "comma-separated case IDs")
	adapterSpec := fs.String("adapter-spec", "", "JSON spec path for process-isolated adapter-cmd")
	cacheFile := fs.String("cache-file", "", "T1 baseline cache JSON path")
	outDir := fs.String("output-dir", "", "output directory")
	memRoot := fs.String("memory-root", "", "optional memory store to record L2 episode")
	skipT0 := fs.Bool("skip-t0", false, "skip T0 static lint")
	compileOnly := fs.Bool("compile-only", false, "run cheap preflight signature diff only (zero timing)")
	devIdx := fs.Int("device-index", 0, "GPU device index")
	promotionRule := fs.String("promotion-rule", "strict", "T2 acceptance rule: strict or guardrail")
	guardrailPct := fs.Float64("guardrail-pct", 3.0, "guardrail rule: largest slowdown % that every case must exclude")
	recordFile := fs.String("record-file", "", "optional JSONL file that collects the raw samples for replay")
	_ = fs.Parse(args)

	optCfg, _, err := search.LoadOptimizeConfigFile(*cfgPath)
	if err != nil {
		return err
	}
	visited := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })
	if *cfgPath != "" {
		cfgDir := filepath.Dir(*cfgPath)
		if !visited["control"] && optCfg.ControlPath != "" {
			if !filepath.IsAbs(optCfg.ControlPath) {
				*ctrl = filepath.Join(cfgDir, optCfg.ControlPath)
			} else {
				*ctrl = optCfg.ControlPath
			}
		}
		if !visited["skip-t0"] {
			*skipT0 = optCfg.SkipT0
		}
		if !visited["cases"] && len(optCfg.Cases) > 0 {
			parts := make([]string, len(optCfg.Cases))
			for i, cid := range optCfg.Cases {
				parts[i] = strconv.Itoa(cid)
			}
			*casesStr = strings.Join(parts, ",")
		}
	}

	cases, err := parseCaseList(*casesStr)
	if err != nil {
		return err
	}

	cctx, hasCamp, cerr := resolveCLIActiveCampaign()
	if cerr != nil {
		return cerr
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var st *memory.Store
	effMemRoot := strings.TrimSpace(*memRoot)
	if effMemRoot == "" {
		effMemRoot = strings.TrimSpace(optCfg.MemoryRoot)
	}
	if effMemRoot == "" && hasCamp {
		effMemRoot = strings.TrimSpace(cctx.scope.MemoryRoot)
	}
	if effMemRoot != "" && !store.IsDisabledPath(effMemRoot) {
		st, err = memory.Open(effMemRoot, c)
		if err != nil {
			return err
		}
		defer st.Close()
	}

	ar, err := resolveCampaignLockedAdapter(*adapterSpec, "", cctx.scope, hasCamp)
	if err != nil {
		return err
	}
	policy, arch, rules, err := cliLintScope(optCfg, *cfgPath)
	if err != nil {
		return err
	}
	ctx, stop := interruptContext()
	defer stop()
	screenDefaults := func(fcfg *funnel.ScreenConfig) {
		if *cfgPath != "" {
			base := optCfg.BuildScreenConfig(ctx, *cand)
			base.ControlPath = *ctrl
			base.Cases = cases
			base.Adapter = fcfg.Adapter
			base.Verifier = fcfg.Verifier
			base.MemoryStore = fcfg.MemoryStore
			base.CampaignID = fcfg.CampaignID
			base.Task = fcfg.Task
			base.CacheFile = fcfg.CacheFile
			base.CompileOnly = fcfg.CompileOnly
			*fcfg = base
		}
		fcfg.OutputDir = *outDir
		fcfg.Policy = policy
		fcfg.ArchSpec = arch
		fcfg.EvolvedRules = rules
		fcfg.RecordFile = *recordFile
		if *cfgPath != "" || visited["skip-t0"] {
			fcfg.SkipT0 = *skipT0
		}
		if visited["device-index"] {
			fcfg.DeviceIndex = *devIdx
		}
		if visited["promotion-rule"] {
			fcfg.PromotionRule = *promotionRule
		}
		if visited["guardrail-pct"] {
			fcfg.GuardrailPct = *guardrailPct
		}
	}
	return dispatchCLITool(ctx, cctx, hasCamp, cliToolOptions{
		verifier:       c,
		memory:         st,
		adapter:        ar,
		screenDefaults: screenDefaults,
	}, "screen", map[string]any{
		"control_path":   *ctrl,
		"candidate_path": *cand,
		"cases":          cases,
		"cache_file":     *cacheFile,
		"compile_only":   *compileOnly,
	})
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

func cmdAutotune(args []string) error {
	fs := flag.NewFlagSet("autotune", flag.ExitOnError)
	cfgPath := fs.String("config", "", "optional optimize-config.json")
	tmpl := fs.String("template", "", "template kernel source with {{PARAM}} placeholders")
	spaceFile := fs.String("tune-space", "", "TuneSpace JSON path")
	ctrl := fs.String("control", "", "control source file")
	casesStr := fs.String("cases", "1", "comma-separated case IDs")
	adapterSpec := fs.String("adapter-spec", "", "JSON spec path for adapter-cmd")
	outDir := fs.String("output-dir", "", "output directory")
	archSpecPath := fs.String("arch-spec", "", "optional external hardware ArchSpec JSON for static pruning")
	multiFidelity := fs.Bool("multi-fidelity", false, "screen all feasible configs with T1 then promote top-K to T2")
	_ = fs.Parse(args)

	optCfg, _, err := search.LoadOptimizeConfigFile(*cfgPath)
	if err != nil {
		return err
	}
	visited := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })
	if *cfgPath != "" {
		cfgDir := filepath.Dir(*cfgPath)
		if !visited["control"] && optCfg.ControlPath != "" {
			if !filepath.IsAbs(optCfg.ControlPath) {
				*ctrl = filepath.Join(cfgDir, optCfg.ControlPath)
			} else {
				*ctrl = optCfg.ControlPath
			}
		}
		if !visited["cases"] && len(optCfg.Cases) > 0 {
			parts := make([]string, len(optCfg.Cases))
			for i, cid := range optCfg.Cases {
				parts[i] = strconv.Itoa(cid)
			}
			*casesStr = strings.Join(parts, ",")
		}
		if optCfg.MemoryRoot != "" && !filepath.IsAbs(optCfg.MemoryRoot) && !store.IsDisabledPath(optCfg.MemoryRoot) {
			optCfg.MemoryRoot = filepath.Join(cfgDir, optCfg.MemoryRoot)
		}
	}
	sb, err := os.ReadFile(*spaceFile)
	if err != nil {
		return err
	}
	var space search.TuneSpace
	if err := json.Unmarshal(sb, &space); err != nil {
		return err
	}
	arch, err := profiler.LoadArchSpec(*archSpecPath)
	if err != nil {
		return err
	}
	policy, scopeArch, rules, err := cliLintScope(optCfg, *cfgPath)
	if err != nil {
		return err
	}
	if arch == nil {
		arch = scopeArch
	}
	cases, err := parseCaseList(*casesStr)
	if err != nil {
		return err
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var st *memory.Store
	if optCfg.MemoryRoot != "" && !store.IsDisabledPath(optCfg.MemoryRoot) {
		st, err = memory.Open(optCfg.MemoryRoot, c)
		if err != nil {
			return err
		}
		defer st.Close()
	}
	ar, err := resolveAdapterRunner(*adapterSpec, "")
	if err != nil {
		return err
	}
	ctx, stop := interruptContext()
	defer stop()
	sharedCache, recordFile := "", ""
	if *outDir != "" {
		recordFile = filepath.Join(*outDir, "recording.jsonl")
		sharedCache = filepath.Join(*outDir, "shared-caches")
	}
	cctx, hasCamp, cerr := resolveCLIActiveCampaign()
	if cerr != nil {
		return cerr
	}
	dev := 0
	if len(optCfg.DeviceIndices) > 0 {
		dev = optCfg.DeviceIndices[0]
	} else if hasCamp {
		dev = cctx.scope.DeviceIndex
	}
	var db *store.DB
	dbPath := store.CampaignsDBPath(store.DefaultRoot())
	if hasCamp && cctx.scope.CampaignDBPath != "" {
		dbPath = cctx.scope.CampaignDBPath
	}
	if _, serr := os.Stat(dbPath); serr == nil {
		opened, derr := store.Open(dbPath)
		if derr != nil {
			return derr
		}
		defer opened.Close()
		db = opened
	}
	popts := scheduler.CampaignProbeOptions{
		CampaignID:  cctx.campaignID,
		DeviceIndex: dev,
		Monitor:     optCfg.Monitor,
		ControlPath: *ctrl,
	}
	if optCfg.HostGuard != nil {
		popts.MinFreeMemMB = optCfg.HostGuard.MinFreeMemMB
		popts.MaxRunnableProcs = optCfg.HostGuard.MaxRunnableProcs
	} else if hasCamp {
		popts = cctx.scope.ProbeOptions(dev)
		popts.ControlPath = *ctrl
		if optCfg.Monitor != "" {
			popts.Monitor = optCfg.Monitor
		}
	}
	sched, preflightIDs := scheduler.NewCampaignJobScheduler(db, popts)
	if st == nil && hasCamp && cctx.scope.MemoryRoot != "" && !store.IsDisabledPath(cctx.scope.MemoryRoot) && *cfgPath == "" {
		st, err = memory.Open(cctx.scope.MemoryRoot, c)
		if err != nil {
			return err
		}
		defer st.Close()
	}
	rep, err := search.RunAutotune(search.TuneConfig{
		Ctx:               ctx,
		TemplatePath:      *tmpl,
		ControlPath:       *ctrl,
		Cases:             cases,
		Space:             space,
		Adapter:           ar,
		Verifier:          c,
		MemoryStore:       st,
		Store:             db,
		CampaignID:        cctx.campaignID,
		StudyID:           "",
		PreflightIDs:      preflightIDs,
		ArchSpec:          arch,
		CaseSpecs:         optCfg.EffectiveCaseSpecs(),
		Policy:            policy,
		EvolvedRules:      rules,
		ObjectiveMode:     optCfg.ObjectiveMode,
		CaseWeights:       optCfg.CaseWeights,
		Seed:              optCfg.Seed,
		MultiFidelity:     *multiFidelity,
		PromoteTopK:       2,
		OutputDir:         *outDir,
		SkipT0:            optCfg.SkipT0,
		TimingMode:        optCfg.TimingMode,
		FlushBytes:        optCfg.FlushBytes,
		PairedProcs:       optCfg.PairedProcs,
		PairedSample:      optCfg.PairedSamples,
		Monitor:           optCfg.Monitor,
		DeviceIndices:     optCfg.DeviceIndices,
		SharedCacheRoot:   sharedCache,
		RecordFile:        recordFile,
		Scheduler:         sched,
		PromotionRule:     optCfg.PromotionRule,
		GuardrailPct:      optCfg.GuardrailPct,
		GuardrailMaxPairs: optCfg.GuardrailMaxPairs,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}
