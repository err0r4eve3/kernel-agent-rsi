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
		if !visited["promotion-rule"] && optCfg.PromotionRule != "" {
			*promotionRule = optCfg.PromotionRule
		}
		if !visited["guardrail-pct"] {
			*guardrailPct = optCfg.GuardrailPct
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

	ar, err := resolveAdapterRunner(*adapterSpec, "")
	if err != nil {
		return err
	}
	policy, arch, rules, err := cliLintScope(optCfg, *cfgPath)
	if err != nil {
		return err
	}
	ctx, stop := interruptContext()
	defer stop()
	sc := optCfg.BuildScreenConfig(ctx, *cand)
	sc.ControlPath = *ctrl
	sc.Cases = cases
	sc.Adapter = ar
	sc.Verifier = c
	sc.MemoryStore = st
	sc.CacheFile = *cacheFile
	sc.OutputDir = *outDir
	sc.SkipT0 = *skipT0
	sc.CompileOnly = *compileOnly
	sc.Policy = policy
	sc.ArchSpec = arch
	sc.EvolvedRules = rules
	sc.RecordFile = *recordFile
	if *cfgPath == "" && hasCamp {
		cs := cctx.scope
		if len(sc.CaseSpecs) == 0 && len(cs.CaseSpecs) > 0 {
			sc.CaseSpecs = cs.CaseSpecs
		}
		if len(sc.CaseWeights) == 0 && len(cs.CaseWeights) > 0 {
			sc.CaseWeights = cs.CaseWeights
		}
		if cs.ObjectiveMode != "" {
			sc.ObjectiveMode = cs.ObjectiveMode
		}
		if cs.Seed != 0 {
			sc.Seed = cs.Seed
		}
		if cs.TimingMode != "" {
			sc.TimingMode = cs.TimingMode
		}
		if cs.FlushBytes > 0 {
			sc.FlushBytes = cs.FlushBytes
		}
		if cs.Monitor != "" {
			sc.Monitor = cs.Monitor
		}
		if !visited["skip-t0"] {
			sc.SkipT0 = cs.SkipT0
		}
		sc.ResidentT2 = cs.ResidentT2
		sc.PairedProcs = cs.PairedProcs
		sc.PairedSamples = cs.PairedSamples
		sc.AdaptiveT2 = cs.AdaptiveT2
		if !visited["promotion-rule"] && cs.PromotionRule != "" {
			sc.PromotionRule = cs.PromotionRule
		}
		if !visited["guardrail-pct"] && cs.GuardrailPct > 0 {
			sc.GuardrailPct = cs.GuardrailPct
		}
		sc.GuardrailMaxPairs = cs.GuardrailMaxPairs
		sc.T1PruneMaxRegressionPct = cs.T1PruneMaxRegressionPct
		sc.T1PruneAuditRate = cs.T1PruneAuditRate
		sc.OracleConfig = cs.OracleConfig
		sc.DeviceIndex = cs.DeviceIndex
		if cs.DisableEarlyStop {
			sc.EarlyStopLambda = nil
		}
	}
	if visited["device-index"] {
		sc.DeviceIndex = *devIdx
	}
	if visited["promotion-rule"] {
		sc.PromotionRule = *promotionRule
	}
	if visited["guardrail-pct"] {
		sc.GuardrailPct = *guardrailPct
	}
	rep, err := funnel.RunScreen(sc)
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
	sched := scheduler.New(nil, nil)
	rep, err := search.RunAutotune(search.TuneConfig{
		Ctx:               ctx,
		TemplatePath:      *tmpl,
		ControlPath:       *ctrl,
		Cases:             cases,
		Space:             space,
		Adapter:           ar,
		Verifier:          c,
		MemoryStore:       st,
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
