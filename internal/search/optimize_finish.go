package search

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"time"
)

// finish confirms the champion, runs the optional final sweep, and writes the state and the summary.
// runErr is what stopped the search loop, if anything; finish returns it, or its own first error.
func (r *optimizeRun) finish(ctx context.Context, runErr error) error {
	budgetHit := errors.Is(runErr, errWallBudgetReached)
	if !stopsRun(ctx, runErr) {
		if err := r.confirmChampion(ctx); runErr == nil || (budgetHit && err != nil) {
			runErr = err
		}
	}
	r.sum.Best = r.best()
	// Optional autotune when the caller supplied a global TuneSpace.
	if runErr == nil && r.cfg.TuneSpace != nil && r.sum.Best != nil && r.sum.Best.ID != "root" && r.sum.TuneReport == nil {
		tc := r.tuneConfig(ctx, r.sum.Best.SourcePath, *r.cfg.TuneSpace, "autotune")
		tc.MultiFidelity = r.cfg.MultiFidelityTune
		tc.PromoteTopK = r.cfg.PromoteTopK
		tr, err := RunAutotune(tc)
		if err == nil {
			r.sum.TuneReport = &tr
			r.countSweep(tr)
		} else if stopsRun(ctx, err) {
			runErr = err
		}
	}
	r.mu.Lock()
	r.saveSearchStateLocked()
	r.mu.Unlock()
	if budgetHit && errors.Is(runErr, errWallBudgetReached) {
		r.sum.StopReason = "wall_budget_reached"
		runErr = nil
	} else if runErr != nil {
		r.sum.StopReason = runErr.Error()
	}
	r.fillTelemetry()
	r.synthesizeRouter()
	if b, err := json.MarshalIndent(r.sum, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(r.outDir, "optimize-summary.json"), append(b, '\n'), 0o644)
	}
	return runErr
}

func (r *optimizeRun) fillTelemetry() {
	u := &r.usage
	r.sum.Portfolio = r.arch.PortfolioSummary(r.baselineUs)
	r.sum.GridOccupied = r.arch.GridSize()
	r.sum.Candidates = r.arch.All
	r.sum.Pareto = ComputePareto(r.points)
	r.sum.Telemetry.PortfolioSpeedup = r.sum.Portfolio.PortfolioSpeedup
	r.sum.Telemetry.TotalInputTokens = u.totalPromptTok
	r.sum.Telemetry.TotalCachedTokens = u.totalCachedTok
	r.sum.Telemetry.UncachedInputTokens = maxInt(0, u.totalPromptTok-u.totalCachedTok)
	r.sum.Telemetry.TotalOutputTokens = u.totalOutputTok
	r.sum.Telemetry.TotalReasoningTokens = u.totalReasoningTok
	if u.totalOutputTok > 0 && u.totalReasoningTok > 0 {
		r.sum.Telemetry.ReasoningTokenPct = 100.0 * float64(u.totalReasoningTok) / float64(u.totalOutputTok)
	}
	r.sum.Telemetry.LengthTruncations = u.lengthTruncations
	r.sum.Telemetry.ThinkingStarvationRetries = u.starvationRetries
	r.sum.Telemetry.TotalLLMMs = u.totalLLMMs
	r.sum.Telemetry.TotalEvalMs = r.totalEvalMs
	r.sum.Telemetry.WallSec = math.Round(time.Since(r.runStart).Seconds()*100) / 100
	if r.sum.Best != nil && r.sum.Best.SourcePath != "" {
		if bb, berr := os.ReadFile(r.sum.Best.SourcePath); berr == nil {
			r.sum.Telemetry.BestHasDeviceKernel = hasRealDeviceKernel(string(bb))
		}
	}
	validNonRoot := 0
	for _, c := range r.arch.All {
		if c != nil && c.ID != "root" && c.Valid {
			validNonRoot++
		}
	}
	if r.execSession != nil {
		r.sum.Telemetry.EpochCompactions = r.execSession.Compactions()
		if r.sessionPath != "" {
			_ = r.execSession.Save(r.sessionPath)
		}
	}
	if validNonRoot > 0 && (u.totalPromptTok+u.totalOutputTok) > 0 {
		r.sum.Telemetry.TokensPerValidCandidate = float64(u.totalPromptTok+u.totalOutputTok) / float64(validNonRoot)
		r.sum.Telemetry.UncachedTokensPerValid = float64(r.sum.Telemetry.UncachedInputTokens+u.totalOutputTok) / float64(validNonRoot)
	}
	if r.sum.Best != nil && r.sum.Best.SpeedupPct > 0 && (r.sum.Telemetry.UncachedInputTokens+u.totalOutputTok) > 0 {
		r.sum.Telemetry.TokensPerPctGain = float64(r.sum.Telemetry.UncachedInputTokens+u.totalOutputTok) / r.sum.Best.SpeedupPct
	}
	if r.sum.Telemetry.CandidatesEvaluated > 0 {
		r.sum.Telemetry.ZeroLLMEvalPct = 100.0 * float64(r.sum.Telemetry.ZeroLLMEvals) / float64(r.sum.Telemetry.CandidatesEvaluated)
	}
	if r.firstTryAttempts > 0 {
		r.sum.Telemetry.FirstTryValidPct = 100.0 * float64(r.firstTryValid) / float64(r.firstTryAttempts)
	}
	if r.sum.Telemetry.LLMCalls > 0 {
		r.sum.Telemetry.EvaluationsPerLLMCall = float64(r.sum.Telemetry.CandidatesEvaluated) / float64(r.sum.Telemetry.LLMCalls)
	}
	if u.tpsCnt > 0 {
		r.sum.Telemetry.MeanTokensPerSec = u.tpsSum / float64(u.tpsCnt)
	}
	if u.totalPromptTok > 0 {
		r.sum.Telemetry.PrefixCacheHitPct = 100.0 * float64(u.totalCachedTok) / float64(u.totalPromptTok)
	}
	if u.warmPromptTok > 0 {
		r.sum.Telemetry.WarmPrefixCacheHitPct = 100.0 * float64(u.warmCachedTok) / float64(u.warmPromptTok)
	}
	if u.execWarmPromptTok > 0 {
		r.sum.Telemetry.ExecutorWarmCacheHitPct = 100.0 * float64(u.execWarmCachedTok) / float64(u.execWarmPromptTok)
	}
}

// synthesizeRouter writes the shape dispatch router and its C/C++ header when enabled.
func (r *optimizeRun) synthesizeRouter() {
	if r.cfg.EnableAutoRouter && r.cfg.Verifier != nil && len(r.cfg.CaseFeatures) == len(r.cfg.Cases) && len(r.cfg.Cases) > 0 {
		if art, rerr := SynthesizeDispatchRouter(r.cfg.Verifier, r.arch, r.cfg.Cases, r.cfg.CaseFeatures, r.baselineUs, len(r.cfg.Cases)*2, "interpolate"); rerr == nil {
			hdrPath := filepath.Join(r.outDir, "dispatch_router.h")
			_ = os.WriteFile(hdrPath, []byte(art.HeaderCode), 0o644)
			if rb, jerr := json.MarshalIndent(art, "", "  "); jerr == nil {
				_ = os.WriteFile(filepath.Join(r.outDir, "dispatch_router.json"), append(rb, '\n'), 0o644)
			}
			r.sum.Dispatch = &art
			r.sum.Telemetry.RouterSynthesized = true
			r.sum.Telemetry.RouterHeaderPath = hdrPath
		}
	}
}
