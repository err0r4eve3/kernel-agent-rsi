package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func newOptimizePlanner(o *optimizeOptions) (*search.OpenAICompatProposer, error) {
	pBase := o.plannerBaseURL
	if pBase == "" {
		pBase = o.baseURL
	}
	pKey := o.plannerAPIKeyEnv
	if pKey == "" {
		pKey = o.apiKeyEnv
	}
	pMod := o.plannerModel
	if pMod == "" {
		pMod = o.model
	}
	// Clone headers for Planner; append "-planner" to session header when Planner and Executor
	// will NOT share a PrefixSession so Planner never evicts Executor's KV cache slot.
	pHeaders := make(map[string]string, len(o.llmHeaders.m))
	for k, v := range o.llmHeaders.m {
		pHeaders[k] = v
	}
	sameSession := pBase == o.baseURL &&
		pMod == o.model &&
		strings.ToLower(strings.TrimSpace(o.plannerThinkingDialect)) == strings.ToLower(strings.TrimSpace(o.thinkingDialect)) &&
		strings.ToLower(strings.TrimSpace(o.plannerEffort)) == strings.ToLower(strings.TrimSpace(o.reasoningEffort)) &&
		o.plannerDisableThinking == o.disableThinking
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
		AllowNoAPIKey:      o.allowNoKey,
		Stream:             o.stream,
		ChunkTimeout:       o.chunkTimeout,
		ResponseFormatJSON: o.responseFormatJSON,
		DisableThinking:    o.plannerDisableThinking,
		ReasoningEffort:    o.plannerEffort,
		ThinkingDialect:    o.plannerThinkingDialect,
		MaxReasoningChars:  o.maxReasoningChars,
		ThinkingBudget:     o.plannerThinkingBudget,
		ExtraHeaders:       pHeaders,
	}
	if o.llmTemp >= 0 {
		t := o.llmTemp
		pOp.Temperature = &t
	}
	if o.llmExtraJSON != "" {
		if jerr := json.Unmarshal([]byte(o.llmExtraJSON), &pOp.ExtraBody); jerr != nil {
			return nil, fmt.Errorf("invalid --llm-extra-body JSON: %w", jerr)
		}
	}
	return pOp, nil
}

// mergeAgentFlags applies plan horizon, Day-0, T1/T2 gating and prompt feature flags.
func mergeAgentFlags(ocfg *search.OptimizeConfig, o *optimizeOptions, setFlags map[string]bool) {
	if setFlags["plan-horizon"] && o.planHorizon > 0 {
		ocfg.PlanHorizon = o.planHorizon
	}
	if setFlags["auto-day0-tune"] || ocfg.AutoDay0Tune == nil {
		v := o.autoDay0Tune
		ocfg.AutoDay0Tune = &v
	}
	if o.useFlag(setFlags, "day0-max-trials", "day0_max_trials") {
		ocfg.Day0MaxTrials = o.day0MaxTrials
	}
	if o.useFlag(setFlags, "t1-prune-pct", "t1_prune_max_regression_pct") {
		ocfg.T1PruneMaxRegressionPct = o.t1PrunePct
	}
	if o.useFlag(setFlags, "t1-audit-rate", "t1_prune_audit_rate") {
		ocfg.T1PruneAuditRate = o.t1AuditRate
	}
	if o.useFlag(setFlags, "adaptive-t2", "adaptive_t2") {
		ocfg.AdaptiveT2 = o.adaptiveT2
	}
	if o.useFlag(setFlags, "hashline-edits", "enable_hashline_edits") {
		ocfg.EnableHashlineEdits = o.hashlineEdits
	}
	if o.useFlag(setFlags, "guided-json", "enable_guided_json") {
		ocfg.EnableGuidedJSON = o.guidedJSON
	}
	if o.useFlag(setFlags, "long-horizon", "enable_long_horizon") {
		ocfg.EnableLongHorizon = o.longHorizon
	}
	if o.useFlag(setFlags, "use-tool-loop", "use_tool_micro_loop") {
		ocfg.UseToolMicroLoop = o.optUseToolLoop
	}
	if o.useFlag(setFlags, "max-tool-turns", "max_tool_turns") {
		ocfg.MaxToolTurns = o.maxToolTurns
	}
	if o.useFlag(setFlags, "profiler-backend", "profiler_backend") {
		ocfg.ProfilerBackend = o.profilerBackend
	}
	if o.useFlag(setFlags, "resident-t2", "search_resident_t2") {
		ocfg.SearchResidentT2 = o.searchResidentT2
	}
	if o.useFlag(setFlags, "objective-mode", "objective_mode") {
		ocfg.ObjectiveMode = o.objectiveMode
	}
	if o.useFlag(setFlags, "enable-dropout", "enable_dropout") {
		ocfg.EnableDropout = o.enableDropout
	}
	if o.useFlag(setFlags, "rsi-state-dir", "verifier_rules_dir") && o.rsiStateDir != "" {
		ocfg.VerifierRulesDir = o.rsiStateDir
	}
	if setFlags["memory-root"] && o.memRoot != "" {
		ocfg.MemoryRoot = o.memRoot
	}
	if setFlags["db"] && o.optDBPath != "" {
		ocfg.DBPath = o.optDBPath
	}
	if o.useFlag(setFlags, "promotion-rule", "promotion_rule") {
		ocfg.PromotionRule = o.promotionRule
	}
	if o.useFlag(setFlags, "guardrail-pct", "guardrail_pct") {
		ocfg.GuardrailPct = o.guardrailPct
	}
	if o.useFlag(setFlags, "guardrail-max-pairs", "guardrail_max_pairs") {
		ocfg.GuardrailMaxPairs = o.guardrailMaxPairs
	}
	if o.useFlag(setFlags, "reuse-results", "reuse_results") {
		ocfg.ReuseResults = o.reuseResults
	}
	if o.useFlag(setFlags, "parallel-compile", "parallel_compile") {
		ocfg.ParallelCompile = o.parallelCompile
	}
	if o.useFlag(setFlags, "ddmin-max-tests", "ddmin_max_tests") {
		ocfg.DdminMaxTests = o.ddminMaxTests
	}
}

// attachOptimizeStore opens --db into ocfg. The caller closes the returned DB.
func attachOptimizeStore(ocfg *search.OptimizeConfig, o *optimizeOptions) (*store.DB, error) {
	db, derr := store.Open(o.optDBPath)
	if derr != nil {
		return nil, derr
	}
	if eerr := db.EnsureCampaign(context.Background(), o.optCampaignID, o.optCampaignID); eerr != nil {
		db.Close()
		return nil, fmt.Errorf("ensure campaign %q: %w", o.optCampaignID, eerr)
	}
	ocfg.Store = db
	ocfg.CampaignID = o.optCampaignID
	if o.optSealRoot != "" {
		ocfg.SealRoot = o.optSealRoot
	}
	return db, nil
}

func isDisabledPath(v string) bool {
	s := strings.ToLower(strings.TrimSpace(v))
	return s == "none" || s == "off" || s == "false"
}

func isInsideTempDir(p string) bool {
	if p == "" {
		return false
	}
	absP, err := filepath.Abs(p)
	if err != nil {
		return false
	}
	tmp := os.TempDir()
	absTmp, err := filepath.Abs(tmp)
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(absTmp, absP)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

// resolvePersistentLearningPaths auto-enables cross-run memory, SQLite DB, and evolved verifier rules
// unless explicitly disabled via "none"/"off". Temp output dirs keep their stores inside OutputDir so
// automated tests never pollute the repo root.
func resolvePersistentLearningPaths(ocfg *search.OptimizeConfig, o *optimizeOptions, setFlags map[string]bool) (memRoot, dbPath, rulesDir string) {
	if o.useFlag(setFlags, "rsi-state-dir", "verifier_rules_dir") && o.rsiStateDir != "" {
		rulesDir = o.rsiStateDir
	} else if ocfg.VerifierRulesDir != "" {
		rulesDir = ocfg.VerifierRulesDir
	} else if env := os.Getenv("KARSI_RSI_STATE_DIR"); env != "" {
		rulesDir = env
	} else {
		rulesDir = ".karsi-rsi-state"
	}
	if isDisabledPath(rulesDir) {
		rulesDir = ""
	}

	tempOut := isInsideTempDir(ocfg.OutputDir)

	if setFlags["memory-root"] {
		memRoot = o.memRoot
	} else if ocfg.MemoryRoot != "" {
		memRoot = ocfg.MemoryRoot
	} else if env := os.Getenv("KARSI_MEMORY_ROOT"); env != "" {
		memRoot = env
	} else if tempOut {
		memRoot = filepath.Join(ocfg.OutputDir, ".karsi-memory")
	} else if rulesDir != "" {
		memRoot = filepath.Join(rulesDir, "memory")
	} else {
		memRoot = ".karsi-memory"
	}
	if isDisabledPath(memRoot) {
		memRoot = ""
	}

	if setFlags["db"] {
		dbPath = o.optDBPath
	} else if ocfg.DBPath != "" {
		dbPath = ocfg.DBPath
	} else if env := os.Getenv("KARSI_DB_PATH"); env != "" {
		dbPath = env
	} else if tempOut {
		dbPath = filepath.Join(ocfg.OutputDir, "karsi.db")
	} else if rulesDir != "" {
		dbPath = filepath.Join(rulesDir, "karsi.db")
	} else {
		dbPath = ".karsi-rsi-state/karsi.db"
	}
	if isDisabledPath(dbPath) {
		dbPath = ""
	}
	return memRoot, dbPath, rulesDir
}

// attachGatewayClientFromProposer builds a sticky-session gateway.LLMClient from an OpenAICompatProposer.
func attachGatewayClientFromProposer(ocfg *search.OptimizeConfig, prop search.Proposer) bool {
	op, ok := prop.(*search.OpenAICompatProposer)
	if !ok {
		return false
	}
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
	maxTok := op.MaxTokens
	if maxTok <= 0 {
		maxTok = op.ThinkingBudget
	}
	if maxTok <= 0 {
		maxTok = 16384
	}
	repairMaxTok := maxTok
	if op.RepairThinkingBudget > 0 {
		repairMaxTok = op.RepairThinkingBudget
	}
	var tempPtr *float64
	if op.Temperature != nil {
		t := *op.Temperature
		tempPtr = &t
	}
	sessionHeader, stickyID := "", ""
	hasExplicitSession := false
	for k, v := range op.ExtraHeaders {
		if (strings.EqualFold(k, "x-opencode-session") || strings.EqualFold(k, "x-session-id")) && strings.TrimSpace(v) != "" {
			hasExplicitSession = true
			break
		}
	}
	if !hasExplicitSession && (strings.TrimSpace(ocfg.ControlPath) != "" || strings.TrimSpace(op.Model) != "") {
		sessionHeader = "x-opencode-session"
		stickyID = deriveToolLoopStickySessionID(ocfg.ControlPath, op.Model)
	}
	cl := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"strong_proposer": {
			Name:               "strong_proposer",
			BaseURL:            op.BaseURL,
			Model:              op.Model,
			APIKeyEnv:          op.APIKeyEnv,
			AllowNoAPIKey:      op.AllowNoAPIKey,
			ThinkingDialect:    dialect,
			ThinkingMode:       strongMode,
			MaxTokens:          maxTok,
			Temperature:        tempPtr,
			ThinkingCharCap:    op.MaxReasoningChars,
			Concurrency:        4,
			Stream:             op.Stream,
			ChunkTimeout:       op.ChunkTimeout,
			Timeout:            op.Timeout,
			MaxRetries:         op.MaxRetries,
			ResponseFormatJSON: op.ResponseFormatJSON,
			SessionHeader:      sessionHeader,
			StickySessionID:    stickyID,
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
			MaxTokens:          repairMaxTok,
			Temperature:        tempPtr,
			ThinkingCharCap:    op.MaxReasoningChars,
			Concurrency:        4,
			Stream:             op.Stream,
			ChunkTimeout:       op.ChunkTimeout,
			Timeout:            op.Timeout,
			MaxRetries:         op.MaxRetries,
			ResponseFormatJSON: op.ResponseFormatJSON,
			SessionHeader:      sessionHeader,
			StickySessionID:    stickyID,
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
			MaxTokens:          repairMaxTok,
			Temperature:        tempPtr,
			ThinkingCharCap:    op.MaxReasoningChars,
			Concurrency:        4,
			Stream:             op.Stream,
			ChunkTimeout:       op.ChunkTimeout,
			Timeout:            op.Timeout,
			MaxRetries:         op.MaxRetries,
			ResponseFormatJSON: op.ResponseFormatJSON,
			SessionHeader:      sessionHeader,
			StickySessionID:    stickyID,
			ExtraHeaders:       op.ExtraHeaders,
			ExtraBody:          op.ExtraBody,
		},
	})
	if ocfg.OutputDir != "" {
		cl.TracePath = filepath.Join(ocfg.OutputDir, "llm-trace.jsonl")
	}
	ocfg.OrchestrateClient = cl
	return true
}

// enableToolMicroLoop switches to the tool micro-loop; an openai proposer is
// replaced by an OrchestrateClient built from its settings.
func enableToolMicroLoop(ocfg *search.OptimizeConfig, prop search.Proposer) {
	ocfg.UseToolMicroLoop = true
	if attachGatewayClientFromProposer(ocfg, prop) {
		ocfg.Proposer = nil
	}
}

// optimizeVarDirs returns the values for {config_dir} and {spec_dir}.
func optimizeVarDirs(o *optimizeOptions) (string, string) {
	configDir := ""
	if o.cfgFile != "" {
		if absCfg, aerr := filepath.Abs(o.cfgFile); aerr == nil {
			configDir = filepath.Dir(absCfg)
		}
	}
	specDir := configDir
	if o.adapterSpec != "" {
		if absSpec, aerr := filepath.Abs(o.adapterSpec); aerr == nil {
			specDir = filepath.Dir(absSpec)
		}
	}
	return configDir, specDir
}

// attachResidentWorker sets ocfg.T1Resident when a resident command is configured.
// The caller closes a non-nil worker.
func attachResidentWorker(ocfg *search.OptimizeConfig, o *optimizeOptions, specDir, configDir string) (*adapter.ResidentWorker, error) {
	if o.optResidentCmdJSON != "" {
		var rcmd []string
		if jerr := json.Unmarshal([]byte(o.optResidentCmdJSON), &rcmd); jerr != nil || len(rcmd) == 0 {
			return nil, fmt.Errorf("invalid --resident-cmd JSON array")
		}
		ocfg.ResidentCmd = rcmd
	}
	if len(ocfg.ResidentCmd) > 0 {
		expanded := expandProfileCmdVars(ocfg.ResidentCmd, specDir, configDir)
		rw := &adapter.ResidentWorker{Cmd: expanded}
		ocfg.T1Resident = rw
		return rw, nil
	}
	return nil, nil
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

func deriveToolLoopStickySessionID(controlPath, model string) string {
	sum := sha256.Sum256([]byte(strings.TrimSpace(controlPath) + "|" + strings.TrimSpace(model)))
	return "karsi-tl-" + hex.EncodeToString(sum[:])[:12]
}
