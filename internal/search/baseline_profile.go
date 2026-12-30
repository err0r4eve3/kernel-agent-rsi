package search

import (
	"context"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const macaFullPMUMinBudgetMs = 300_000

func (r *optimizeRun) shouldMeterOutOfBandProfile(netProfMs int64, eff, usedBackend string, ctxErr error) bool {
	if r == nil || r.inSubmissionEval || netProfMs <= 0 || r.ledgerDB == nil || r.campaignID == "" || eff == "none" {
		return false
	}
	return usedBackend != "none" || ctxErr != nil || len(r.effectiveProfileCmd()) > 0 || r.cfg.T1Resident != nil || !r.isSyntheticAdapter()
}

func (r *optimizeRun) remainingCampaignBudgetMillis(ctx context.Context) int64 {
	if r == nil || r.ledgerDB == nil || strings.TrimSpace(r.campaignID) == "" {
		return 0
	}
	c, err := r.ledgerDB.GetCampaignContract(ctx, r.campaignID)
	if err != nil {
		return 0
	}
	u, err := r.ledgerDB.GetCampaignUsage(ctx, r.campaignID)
	if err != nil {
		return 0
	}
	rem := int64(0)
	if c.MaxGPUMillis != nil {
		rem = max(int64(1), *c.MaxGPUMillis-u.GPUMillis)
	}
	if c.MaxWallMillis != nil {
		w := max(int64(1), *c.MaxWallMillis-u.WallMillis)
		if rem == 0 || w < rem {
			rem = w
		}
	}
	return rem
}

func (r *optimizeRun) baselineAutoProfilerBackend(ctx context.Context) (override, note string) {
	eff := strings.ToLower(strings.TrimSpace(r.cfg.ProfilerBackend))
	if eff != "" && eff != "auto" {
		return "", ""
	}
	platformHint := strings.TrimSpace(campaignArchName(r.cfg) + " " + r.cfg.Monitor)
	if !isMACAPlatformHint(platformHint) {
		return "", ""
	}
	remMs := r.remainingCampaignBudgetMillis(ctx)
	if remMs > 0 && remMs < macaFullPMUMinBudgetMs {
		return "mctracer", fmt.Sprintf("profile_gate: tight MACA campaign budget (%ds < 300s) used fast mctracer+dlink-asm; pass profile=true, profiler_backend=\"mcprofiler\" on demand for multi-pass PMU", remMs/1000)
	}
	return "", ""
}

func (r *optimizeRun) profileBaseline(ctx context.Context) {
	if r.cfg.ProfileSummary == "" && r.canProfile() && len(r.cfg.Cases) > 0 {
		var prof, usedBackend string
		override, gateNote := r.baselineAutoProfilerBackend(ctx)
		r.probeReg.Register(probe.NewFuncProbe("baseline-profile", probe.KindProfiler, func(pctx context.Context) probe.Report {
			profCases := r.selectHotspotCases(r.baselineUs)
			usedBackend, prof, _ = r.runProfile(pctx, r.cfg.ControlPath, profCases, override)
			st := probe.StatusPass
			if prof == "" {
				st = probe.StatusWarn
			}
			return probe.Report{Status: st, Metrics: map[string]any{"bytes": len(prof), "cases": len(profCases), "backend": usedBackend}}
		}))
		_, _ = r.probeReg.RunOne(ctx, "baseline-profile")
		if prof != "" {
			if gateNote != "" {
				prof += "\n" + gateNote
			}
			header := "baseline (root)"
			if usedBackend != "" && usedBackend != "none" {
				header += " [" + usedBackend + "]"
			}
			r.cfg.ProfileSummary = header + ":\nprofile: " + prof
			r.sum.Telemetry.ProfileRuns++
		}
	}
}

func finalizeScoreGPUMillis(so *store.SubmissionOutcome, isZeroGPUT0 bool, preLockCPUMs int64) {
	if isZeroGPUT0 {
		so.ZeroGPUT0 = true
		so.GPUMillis = 0
		return
	}
	if preLockCPUMs > 0 && so.GPUMillis > 0 {
		so.GPUMillis = max(int64(1), so.GPUMillis-preLockCPUMs)
	}
}

func summarizeT0Warnings(rep *verify.LintReport, limit int) []string {
	if rep == nil || limit <= 0 {
		return nil
	}
	return summarizeLintWarningDiags(rep.Diagnostics, limit)
}

func summarizeLintWarningDiags(diags []verify.LintDiagnostic, limit int) []string {
	if len(diags) == 0 || limit <= 0 {
		return nil
	}
	seen := make(map[string]bool)
	var out []string
	for _, d := range diags {
		if !strings.EqualFold(d.Severity, "warning") {
			continue
		}
		key := fmt.Sprintf("%s:%d", d.RuleID, d.Line)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, fmt.Sprintf("%s line %d: %s", d.RuleID, d.Line, trimMax(strings.TrimSpace(d.Message), 160)))
		if len(out) >= limit {
			break
		}
	}
	return out
}
