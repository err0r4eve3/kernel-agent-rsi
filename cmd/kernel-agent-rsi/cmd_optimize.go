package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdOptimize(args []string) error {
	o, setFlags := parseOptimizeFlags(args)
	ocfg, err := loadOptimizeConfig(o, setFlags)
	if err != nil {
		return err
	}
	prop, err := newOptimizeProposer(o)
	if err != nil {
		return err
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	kbs := loadOptimizeKB(o.kbDir)
	arch, err := profiler.LoadArchSpec(o.archSpecPath)
	if err != nil {
		return err
	}
	ar, err := resolveAdapterRunner(o.adapterSpec, o.adapterCmdJSON)
	if err != nil {
		return err
	}
	if err := mergeSearchFlags(&ocfg, o, setFlags); err != nil {
		return err
	}
	memRoot, dbPath, rulesDir := resolvePersistentLearningPaths(&ocfg, o, setFlags)
	o.memRoot = memRoot
	o.optDBPath = dbPath
	ocfg.MemoryRoot = memRoot
	ocfg.DBPath = dbPath
	ocfg.VerifierRulesDir = rulesDir
	var st *memory.Store
	if o.memRoot != "" {
		st, err = memory.Open(o.memRoot, c)
		if err != nil {
			return err
		}
		defer st.Close()
	}
	if arch != nil {
		ocfg.ArchSpec = arch
	}
	ocfg.Proposer = prop
	ocfg.Adapter = ar
	ocfg.Verifier = c
	ocfg.MemoryStore = st
	ocfg.KBStore = kbs
	if err := mergeRuntimeFlags(&ocfg, o, setFlags); err != nil {
		return err
	}
	if o.plannerModel != "" || o.plannerEffort != "" {
		pOp, err := newOptimizePlanner(o)
		if err != nil {
			return err
		}
		ocfg.Planner = pOp
	}
	mergeAgentFlags(&ocfg, o, setFlags)
	if o.optDBPath != "" {
		db, err := attachOptimizeStore(&ocfg, o)
		if err != nil {
			return err
		}
		defer db.Close()
	}
	if o.optUseToolLoop || ocfg.UseToolMicroLoop {
		enableToolMicroLoop(&ocfg, prop)
	} else if strings.EqualFold(strings.TrimSpace(ocfg.OrchestratorMode), "agent") {
		attachGatewayClientFromProposer(&ocfg, prop)
	}
	configDir, specDir := optimizeVarDirs(o)
	if len(ocfg.CaseInfoCmd) > 0 {
		ocfg.CaseInfoCmd = expandProfileCmdVars(ocfg.CaseInfoCmd, specDir, configDir)
	}
	if len(ocfg.ProfileCmd) > 0 {
		ocfg.ProfileCmd = expandProfileCmdVars(ocfg.ProfileCmd, specDir, configDir)
	}
	rw, err := attachResidentWorker(&ocfg, o, specDir, configDir)
	if err != nil {
		return err
	}
	if rw != nil {
		defer rw.Close()
	}
	proc.MarkSecretEnv(o.apiKeyEnv)
	proc.MarkSecretEnv(o.plannerAPIKeyEnv)
	ctx, stop := interruptContext()
	defer stop()
	sum, err := search.RunOptimize(ctx, ocfg)
	if err != nil {
		if sum.StopReason != "" { // the run started, so report what it measured before it stopped
			_ = printJSON(sum)
		}
		return err
	}
	return printJSON(sum)
}

// parseOptimizeFlags returns the flag values and the set of explicitly passed flag names.
func parseOptimizeFlags(args []string) (*optimizeOptions, map[string]bool) {
	fs := flag.NewFlagSet("optimize", flag.ExitOnError)
	o := &optimizeOptions{}
	defineOptimizeFlags(fs, o)
	_ = fs.Parse(args)

	setFlags := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { setFlags[f.Name] = true })
	return o, setFlags
}

// loadOptimizeConfig reads --config (if any) and merges --cases into it.
func loadOptimizeConfig(o *optimizeOptions, setFlags map[string]bool) (search.OptimizeConfig, error) {
	var ocfg search.OptimizeConfig
	if o.cfgFile != "" {
		rawCfg, rerr := os.ReadFile(o.cfgFile)
		if rerr != nil {
			return ocfg, rerr
		}
		if jerr := json.Unmarshal(rawCfg, &ocfg); jerr != nil {
			return ocfg, fmt.Errorf("parse --config: %w", jerr)
		}
		if o.cfgKeys, rerr = configKeys(rawCfg); rerr != nil {
			return ocfg, fmt.Errorf("parse --config: %w", rerr)
		}
	}

	cases, err := parseCaseList(o.casesStr)
	if err != nil {
		return ocfg, err
	}
	if setFlags["cases"] || len(ocfg.Cases) == 0 {
		ocfg.Cases = cases
	}
	return ocfg, nil
}

// configKeys lists the keys set in a JSON object. Keys are lower-cased because encoding/json
// matches field names case-insensitively; null counts as not set.
func configKeys(raw []byte) (map[string]bool, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, err
	}
	keys := make(map[string]bool, len(fields))
	for k, v := range fields {
		if string(v) != "null" {
			keys[strings.ToLower(k)] = true
		}
	}
	return keys, nil
}

// useFlag reports whether the flag value (explicit or default) wins over the config file.
// It is for fields where false or 0 in the config file is a real setting.
func (o *optimizeOptions) useFlag(setFlags map[string]bool, flagName, cfgKey string) bool {
	return setFlags[flagName] || !o.cfgKeys[cfgKey]
}

func newOptimizeProposer(o *optimizeOptions) (search.Proposer, error) {
	var prop search.Proposer
	switch o.proposerKind {
	case "cmd":
		var cmd []string
		if err := json.Unmarshal([]byte(o.proposerCmdJSON), &cmd); err != nil || len(cmd) == 0 {
			return nil, fmt.Errorf("--proposer-cmd JSON array is required for --proposer cmd")
		}
		prop = &search.CmdProposer{Cmd: cmd}
	case "openai":
		op := &search.OpenAICompatProposer{
			BaseURL:                 o.baseURL,
			Model:                   o.model,
			APIKeyEnv:               o.apiKeyEnv,
			AllowNoAPIKey:           o.allowNoKey,
			Stream:                  o.stream,
			ChunkTimeout:            o.chunkTimeout,
			ResponseFormatJSON:      o.responseFormatJSON,
			DisableThinking:         o.disableThinking,
			DisableThinkingOnRepair: o.disableThinkingOnRepair,
			ReasoningEffort:         o.reasoningEffort,
			ThinkingDialect:         o.thinkingDialect,
			MaxReasoningChars:       o.maxReasoningChars,
			ThinkingBudget:          o.thinkingBudget,
			RepairThinkingBudget:    o.repairThinkingBudget,
			ExtraHeaders:            o.llmHeaders.m,
			MaxTokens:               o.llmMaxTokens,
		}
		if o.llmTemp >= 0 {
			t := o.llmTemp
			op.Temperature = &t
		}
		if o.llmExtraJSON != "" {
			if jerr := json.Unmarshal([]byte(o.llmExtraJSON), &op.ExtraBody); jerr != nil {
				return nil, fmt.Errorf("invalid --llm-extra-body JSON: %w", jerr)
			}
		}
		prop = op
	case "mock":
		prop = &search.MockProposer{}
	default:
		return nil, fmt.Errorf("unknown proposer %q", o.proposerKind)
	}
	return prop, nil
}

func loadOptimizeKB(kbDir string) *kb.Store {
	var kbs *kb.Store
	if resolvedKB := kb.DiscoverDir(kbDir); resolvedKB != "" {
		if _, serr := os.Stat(resolvedKB); serr == nil {
			kbs, _ = kb.Load(resolvedKB)
		}
	}
	return kbs
}

// mergeSearchFlags applies search-loop flags over the config file.
func mergeSearchFlags(ocfg *search.OptimizeConfig, o *optimizeOptions, setFlags map[string]bool) error {
	if setFlags["control"] || ocfg.ControlPath == "" {
		ocfg.ControlPath = o.ctrl
	}
	if o.useFlag(setFlags, "short-budget", "short_budget") {
		ocfg.ShortBudget = o.shortBudget
	}
	if setFlags["strategy"] || ocfg.Strategy == "" {
		if ocfg.ShortBudget && !setFlags["strategy"] && !o.cfgKeys["strategy"] {
			ocfg.Strategy = search.StrategySingleTree
		} else {
			ocfg.Strategy = search.Strategy(o.strategy)
		}
	}
	if o.useFlag(setFlags, "budget", "budget") {
		ocfg.Budget = o.budget
	}
	if o.useFlag(setFlags, "wall-budget-sec", "wall_budget_sec") {
		ocfg.WallBudgetSec = o.wallBudgetSec
	}
	if o.useFlag(setFlags, "max-repairs", "max_repair_attempts") {
		if ocfg.ShortBudget && !setFlags["max-repairs"] && !o.cfgKeys["max_repair_attempts"] {
			ocfg.MaxRepairAttempts = 1
		} else {
			ocfg.MaxRepairAttempts = o.maxRepairs
		}
	}
	if setFlags["prefetch"] || ocfg.PrefetchDepth == 0 {
		ocfg.PrefetchDepth = o.prefetch
	}
	if o.useFlag(setFlags, "batch-size", "batch_size") {
		ocfg.BatchSize = o.batchSize
	}
	if o.useFlag(setFlags, "max-brief-bytes", "max_brief_bytes") {
		ocfg.MaxBriefBytes = o.maxBriefBytes
	}
	if setFlags["output-dir"] || ocfg.OutputDir == "" {
		ocfg.OutputDir = o.outDir
	}
	if setFlags["state-file"] || ocfg.StateFile == "" {
		ocfg.StateFile = o.stateFile
	}
	if setFlags["rsi-dream-interval"] || ocfg.RSIDreamInterval == 0 {
		ocfg.RSIDreamInterval = o.rsiInterval
	}
	if setFlags["enable-auto-router"] || o.enableRouter {
		ocfg.EnableAutoRouter = o.enableRouter
	}
	if o.useFlag(setFlags, "enable-crossover", "enable_crossover") {
		if ocfg.ShortBudget && !setFlags["enable-crossover"] && !o.cfgKeys["enable_crossover"] {
			ocfg.EnableCrossover = false
		} else {
			ocfg.EnableCrossover = o.enableCrossover
		}
	}
	if setFlags["disable-early-stop"] || o.disableEarlyStop {
		ocfg.DisableEarlyStop = o.disableEarlyStop
	}
	if setFlags["devices"] && o.devicesStr != "" {
		devs, derr := parseCaseList(o.devicesStr)
		if derr != nil {
			return fmt.Errorf("invalid --devices: %w", derr)
		}
		ocfg.DeviceIndices = devs
	}
	return nil
}

// mergeRuntimeFlags applies timing, lint policy and orchestration flags.
func mergeRuntimeFlags(ocfg *search.OptimizeConfig, o *optimizeOptions, setFlags map[string]bool) error {
	if setFlags["skip-t0"] {
		ocfg.SkipT0 = o.skipT0
	}
	if setFlags["timing-mode"] || ocfg.TimingMode == "" {
		ocfg.TimingMode = o.timingMode
	}
	if o.useFlag(setFlags, "flush-bytes", "flush_bytes") {
		ocfg.FlushBytes = o.flushBytes
	}
	if o.lintPolicyPath != "" {
		pol, perr := loadLintPolicy(o.lintPolicyPath)
		if perr != nil {
			return perr
		}
		ocfg.LintPolicy = pol
	}
	if setFlags["orchestrator-mode"] || ocfg.OrchestratorMode == "" {
		ocfg.OrchestratorMode = o.orchestratorMode
	}
	if setFlags["prefix-session"] || ocfg.EnablePrefixSession == nil {
		ps := o.prefixSession
		ocfg.EnablePrefixSession = &ps
	}
	if setFlags["hardware-dir"] || ocfg.HardwareDir == "" {
		ocfg.HardwareDir = o.hardwareDir
	}
	if setFlags["hardware-profile"] || ocfg.HardwareProfileID == "" {
		ocfg.HardwareProfileID = o.hardwareProfile
	}
	return nil
}
