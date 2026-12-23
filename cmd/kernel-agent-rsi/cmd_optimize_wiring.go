package main

import (
	"context"
	"encoding/json"
	"fmt"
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

// enableToolMicroLoop switches to the tool micro-loop; an openai proposer is
// replaced by an OrchestrateClient built from its settings.
func enableToolMicroLoop(ocfg *search.OptimizeConfig, prop search.Proposer) {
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
