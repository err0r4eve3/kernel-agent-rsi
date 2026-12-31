package tools

import (
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
)

// ProbeOptions returns the canonical scheduler preflight probe options for cs on device.
func (cs CampaignScope) ProbeOptions(device int) scheduler.CampaignProbeOptions {
	return scheduler.CampaignProbeOptions{
		CampaignID:       cs.CampaignID,
		DeviceIndex:      device,
		Monitor:          cs.Monitor,
		MinFreeMemMB:     cs.HostMinFreeMemMB,
		MaxRunnableProcs: cs.HostMaxRunnableProcs,
	}
}

// ApplyToScreenConfig copies the active campaign's locked judge settings onto sc
// so standalone screen calls (CLI and MCP) evaluate under the exact same physics,
// timing, guardrail, and lint rules as the campaign worker.
func (cs CampaignScope) ApplyToScreenConfig(sc *funnel.ScreenConfig) {
	if sc == nil {
		return
	}
	if cs.CampaignID != "" && sc.CampaignID == "" {
		sc.CampaignID = cs.CampaignID
	}
	if cs.ArchSpec != nil {
		sc.ArchSpec = cs.ArchSpec
	}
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
	sc.SkipT0 = cs.SkipT0
	sc.ResidentT2 = cs.ResidentT2
	if cs.PairedProcs > 0 {
		sc.PairedProcs = cs.PairedProcs
	}
	if cs.PairedSamples > 0 {
		sc.PairedSamples = cs.PairedSamples
	}
	sc.AdaptiveT2 = cs.AdaptiveT2
	if cs.PromotionRule != "" {
		sc.PromotionRule = cs.PromotionRule
	}
	if cs.GuardrailPct > 0 {
		sc.GuardrailPct = cs.GuardrailPct
	}
	if cs.GuardrailMaxPairs > 0 {
		sc.GuardrailMaxPairs = cs.GuardrailMaxPairs
	}
	if cs.T1PruneMaxRegressionPct != 0 {
		sc.T1PruneMaxRegressionPct = cs.T1PruneMaxRegressionPct
	}
	if cs.T1PruneAuditRate != 0 {
		sc.T1PruneAuditRate = cs.T1PruneAuditRate
	}
	if len(cs.OracleConfig) > 0 {
		sc.OracleConfig = cs.OracleConfig
	}
	sc.DeviceIndex = cs.DeviceIndex
	if cs.LintPolicy != nil {
		sc.Policy = cs.LintPolicy
	}
	if len(cs.EvolvedRules) > 0 {
		sc.EvolvedRules = cs.EvolvedRules
	}
	if cs.DisableEarlyStop {
		sc.EarlyStopLambda = nil
	}
}
