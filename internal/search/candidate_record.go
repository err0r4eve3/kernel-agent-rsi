package search

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// recordCandidate stores the scored candidate in the archive, store, bandit, and cost log.
func (r *optimizeRun) recordCandidate(ctx context.Context, c *candidateEval) {
	valid := c.improvedParent
	speedupRatio := 1.0
	if valid && c.gainPct < 100.0 {
		speedupRatio = 100.0 / (100.0 - c.gainPct)
	}

	c.featX = c.prop.FeatureX
	c.featY = c.prop.FeatureY
	if c.featX == 0 && c.rep.CompilerDiag != nil && c.rep.CompilerDiag.MaxRegistersPerThread != nil {
		c.featX = int(*c.rep.CompilerDiag.MaxRegistersPerThread / 32)
	}
	if c.featY == 0 && c.gainPct != 0 {
		c.featY = int(c.gainPct / 5.0)
	}

	r.mu.Lock()
	if hasRealDeviceKernel(c.src) {
		r.sum.Telemetry.RealKernelCandidates++
	}
	if c.rep.T0Lint != nil && !c.rep.T0Lint.Passed {
		r.sum.Telemetry.T0LintRejects++
	}
	if c.rep.ErrorStage == "oracle" {
		r.sum.Telemetry.OracleRejects++
	}
	if c.verdict == "CHECK_MEASUREMENT" {
		r.sum.Telemetry.CheckMeasurementCount++
	}
	if c.rep.ResourceDiff != nil && c.rep.ResourceDiff.Summary != "" {
		r.lastResourceDiffSummary = c.rep.ResourceDiff.Summary
	}
	if c.rep.NumericalDiag != nil && c.rep.NumericalDiag.Summary != "" {
		r.lastNumericalDiagSummary = c.rep.NumericalDiag.Category + ": " + c.rep.NumericalDiag.Summary
	}
	for cid, bu := range c.caseBases {
		if _, exists := r.baselineUs[cid]; !exists && bu > 0 {
			r.baselineUs[cid] = bu
		}
		if root := r.arch.byID["root"]; root != nil && bu > 0 {
			if root.CaseLatenciesUs == nil {
				root.CaseLatenciesUs = make(map[int]float64)
			}
			if root.CaseLatenciesUs[cid] <= 0 {
				root.CaseLatenciesUs[cid] = bu
			}
		}
	}
	anomalyAudit := false
	for _, v := range c.rep.Verdicts {
		if v.AnomalySpeedupAudit {
			anomalyAudit = true
			break
		}
	}
	candRegs, candSmem := 0, 0
	if c.rep.CompilerDiag != nil {
		if c.rep.CompilerDiag.MaxRegistersPerThread != nil {
			candRegs = int(*c.rep.CompilerDiag.MaxRegistersPerThread)
		}
		for _, gr := range c.rep.CompilerDiag.GenericResources {
			if int(gr.SmemBytes) > candSmem {
				candSmem = int(gr.SmemBytes)
			}
		}
	}
	if candRegs == 0 && c.rep.NRegs != nil && *c.rep.NRegs > 0 {
		candRegs = *c.rep.NRegs
	}
	if candSmem == 0 && c.rep.SharedBytes != nil && *c.rep.SharedBytes > 0 {
		candSmem = int(*c.rep.SharedBytes)
	}
	candRec := Candidate{
		ID:              c.id,
		ParentID:        c.snap.parentID,
		Family:          c.fam,
		EpisodeID:       c.rep.EpisodeRecorded,
		SourcePath:      c.path,
		SourceHash:      hashContent(c.src),
		Verdict:         c.verdict,
		SpeedupPct:      c.gainPct,
		ParentDeltaPct:  c.parentDeltaPct,
		CaseLatenciesUs: c.caseLats,
		CaseVerdicts:    c.caseVerds,
		FeatureX:        c.featX,
		FeatureY:        c.featY,
		Island:          c.snap.iter % maxInt(1, r.arch.NumIslands),
		Valid:           valid,
		AnomalyAudit:    anomalyAudit,
		LibEffPct:       r.libEffPct(c.caseLats),
		RooflineRho:     r.cfg.RooflineRho,
		RegsPerThread:   candRegs,
		SMemBytes:       candSmem,
		HasExplicitRefs: len(c.prop.EvidenceRefs) > 0,
	}
	r.arch.Record(candRec, c.src)
	if r.lh != nil {
		r.learn(ctx, func(ctx context.Context) {
			r.lh.Observe(ctx, candRec, c.snap.parentSource, c.src, c.rep.ErrorStage, c.rep.CompilerDiag, &r.sum)
		})
	}
	r.storeNodeLocked(ctx, candRec, len(c.src))
	r.updateStagingLocked(c)
	r.arch.PruneExpiredStaged()
	if !valid && (c.verdict == "NOISY" || c.verdict == "INCONCLUSIVE" || c.verdict == "CONTROL_ONLY") {
		r.bandit.ObserveNeutral(c.fam)
	} else {
		r.bandit.Observe(c.fam, c.parentDeltaPct, valid && c.parentDeltaPct > 0)
	}
	r.saveSearchStateLocked()
	r.mu.Unlock()

	r.points = append(r.points, CostPoint{
		ID:           c.id,
		Speedup:      speedupRatio,
		TotalCostUSD: c.prop.CostUSD + c.wallSec*r.cfg.GPUCostPerSecUSD,
		GPUSec:       c.wallSec,
		WallSec:      c.wallSec,
		InputTokens:  c.prop.InputTokens,
		OutputTokens: c.prop.OutputTokens,
		Valid:        valid,
	})
	r.recordScreenAttribution(ctx, c, candRec, speedupRatio)
}

func (r *optimizeRun) recordScreenAttribution(ctx context.Context, c *candidateEval, candRec Candidate, speedupRatio float64) {
	hunks, added, removed := countSourceDiffStats(c.snap.parentSource, c.src)
	var parentLats map[int]float64
	r.mu.Lock()
	if p := r.arch.byID[c.snap.parentID]; p != nil && len(p.CaseLatenciesUs) > 0 {
		parentLats = make(map[int]float64, len(p.CaseLatenciesUs))
		for k, v := range p.CaseLatenciesUs {
			parentLats[k] = v
		}
	}
	rootLats := make(map[int]float64, len(r.baselineUs))
	for k, v := range r.baselineUs {
		rootLats[k] = v
	}
	r.mu.Unlock()
	for k, v := range c.caseBases {
		if rootLats[k] <= 0 && v > 0 {
			rootLats[k] = v
		}
	}
	buckets, overallSOL, tailRegs := ComputeBucketPerf(r.cfg.Cases, rootLats, parentLats, c.caseLats, r.solFloorsUs(), r.cfg.CaseWeights)
	var deltaVGPR int
	var deltaLDS, deltaSpill int64
	if rd := c.rep.ResourceDiff; rd != nil {
		if rd.DeltaRegs != nil {
			deltaVGPR = int(*rd.DeltaRegs)
		}
		deltaLDS = rd.DeltaSmemBytes
		deltaSpill = rd.DeltaSpillBytes
	}
	var isaHash string
	var isaNoOp bool
	if ig := c.rep.ISAGate; ig != nil {
		isaHash = ig.CanonicalHash
		isaNoOp = ig.NoOp
	}
	blockedBy := ""
	if c.rep.T0Lint != nil && !c.rep.T0Lint.Passed && len(c.rep.T0Lint.Diagnostics) > 0 {
		blockedBy = "T0:" + c.rep.T0Lint.Diagnostics[0].RuleID
	} else if c.rep.ErrorStage != "" {
		blockedBy = c.rep.ErrorStage
	}
	vsParentRatio := 0.0
	if c.parentDeltaPct < 100.0 && c.parentDeltaPct != 0 {
		vsParentRatio = round3(100.0 / (100.0 - c.parentDeltaPct))
	} else if c.rep.Passed {
		vsParentRatio = 1.0
	}
	r.appendAttribution(ctx, AttributionRecord{
		Kind:                "screen",
		StepID:              c.id,
		Iteration:           c.snap.iter,
		ParentID:            c.snap.parentID,
		MechanismTag:        c.fam,
		Hypothesis:          c.prop.Hypothesis,
		EvidenceRefs:        c.prop.EvidenceRefs,
		CanonicalCodeHash:   CanonicalCodeHash(c.src),
		HunkCount:           hunks,
		LinesAdded:          added,
		LinesRemoved:        removed,
		ISACanonicalHash:    isaHash,
		ISANoOp:             isaNoOp,
		DeltaVGPR:           deltaVGPR,
		DeltaLDSBytes:       deltaLDS,
		DeltaSpillBytes:     deltaSpill,
		AutofixCount:        c.autofixCount,
		Verdict:             c.verdict,
		Valid:               candRec.Valid,
		GainVsRootPct:       round3(c.gainPct),
		DeltaVsParentPct:    round3(c.parentDeltaPct),
		SpeedupVsRoot:       round3(speedupRatio),
		SpeedupVsParent:     vsParentRatio,
		WeightedSOL:         overallSOL,
		Buckets:             buckets,
		TailRegressionCases: tailRegs,
		LLMThinkMs:          c.prop.TotalMs,
		GPUEvalMs:           int64(c.wallSec * 1000),
		InputTokens:         c.prop.InputTokens,
		OutputTokens:        c.prop.OutputTokens,
		ReasoningTokens:     c.prop.ReasoningTokens,
		GateBlockedBy:       blockedBy,
	})
}

// storeNodeLocked writes the candidate's search node when a campaign store is attached.
func (r *optimizeRun) storeNodeLocked(ctx context.Context, cand Candidate, codeLen int) {
	if r.cfg.Store == nil {
		return
	}
	if err := r.cfg.Store.UpsertSearchNode(context.WithoutCancel(ctx), store.SearchNodeRecord{
		CampaignID: r.campaignID,
		NodeID:     cand.ID,
		ParentID:   cand.ParentID,
		IslandID:   cand.Island,
		Family:     cand.Family,
		Strategy:   string(r.arch.Strategy),
		CodeHash:   cand.SourceHash,
		CodeLen:    codeLen,
		SpeedupPct: cand.SpeedupPct,
		Valid:      cand.Valid,
	}); err != nil {
		_, _, _ = r.cfg.Store.RecordFriction(context.WithoutCancel(ctx), store.Friction{
			CampaignID: r.campaignID,
			Source:     store.FrictionEngine,
			Kind:       "tool-failure",
			Signature:  "store:upsert_search_node_failed",
			Tool:       "search_nodes",
			Text:       fmt.Sprintf("failed to persist search node %s: %v", cand.ID, err),
		})
	}
}

// libEffPct compares the candidate with the vendor library baseline over the shared cases.
func (r *optimizeRun) libEffPct(caseLats map[int]float64) float64 {
	var baseSum, candSum float64
	for cid, lat := range caseLats {
		if b, ok := r.cfg.LibEffBaselineUs[cid]; ok && b > 0 && lat > 0 {
			baseSum += b
			candSum += lat
		}
	}
	if baseSum > 0 && candSum > 0 {
		return (baseSum / candSum) * 100.0
	}
	return 0
}

// updateStagingLocked promotes a staged parent on a gain, or keeps a near-miss alive for a follow-up step.
func (r *optimizeRun) updateStagingLocked(c *candidateEval) {
	if c.improvedParent && c.parentDeltaPct > 0 && r.arch.PromoteStagedParent(c.snap.parentID) {
		r.sum.Telemetry.StagedPromotions++
	} else if !c.improvedParent && c.stagingTTL > 0 && trustedTiming(c.rep) && isStageableVerdict(c.verdict) {
		maxReg := r.cfg.MaxStagingRegressionPct
		if maxReg <= 0 {
			maxReg = 10.0
		}
		if c.gainPct >= -maxReg {
			resOK, resImproved := checkStagingResourceExpect(c.rep.ResourceDiff, c.expectRes)
			if resOK {
				if r.arch.StageCandidate(c.id, c.stagingTTL, c.verdict, resImproved) {
					r.sum.Telemetry.StagedCandidates++
					c.outcome.staged = true
				}
			}
		}
	}
}

// maybeDream runs the periodic memory self-evolution: dream -> gate (outside $HOME, real replay cases) -> apply.
func (r *optimizeRun) maybeDream() {
	r.episodesSinceDream++
	if r.cfg.MemoryStore != nil && r.cfg.RSIDreamInterval > 0 && r.episodesSinceDream >= r.cfg.RSIDreamInterval {
		r.episodesSinceDream = 0
		runID := fmt.Sprintf("auto-%d", time.Now().UTC().UnixNano())
		if dr, derr := rsi.Dream(r.cfg.MemoryStore, runID, rsi.DeterministicSynthesizer); derr == nil {
			eps, _ := r.cfg.MemoryStore.ListEpisodes()
			cases := rsi.BuildAutoReplayCases(memory.EffectiveEpisodes(eps))
			if gr, gerr := rsi.RunGate(r.cfg.MemoryStore, rsi.GateConfig{
				RunID:               runID,
				StagingDir:          dr.StagingDir,
				Cases:               cases,
				RequireNoMemoryFail: len(cases) > 0,
				StrictSources:       len(eps) > 0,
			}); gerr == nil && gr.Passed {
				if aerr := rsi.Apply(r.cfg.MemoryStore, runID); aerr == nil {
					r.sum.Telemetry.RSIGatesPassed++
				}
			}
		}
	}
}

// diagnoseFailure prepares the diagnostic for a repair, or ends the proposal when none is needed.
func (r *optimizeRun) diagnoseFailure(c *candidateEval) attemptResult {
	if c.rep.T0Lint != nil && !c.rep.T0Lint.Passed {
		// A lint rejection costs no GPU time and names the exact rule, so it is worth a repair.
		c.brokenSrc = c.src
		c.diagTrace, c.errorLines = describeLint(c.rep.T0Lint)
		r.recordFailureDigest(c.id + " " + c.diagTrace)
		return attemptRepair
	}
	if c.rep.ErrorStage == "compile" || c.rep.ErrorStage == "sanitizer" || c.rep.ErrorStage == "check" || c.rep.ErrorStage == "oracle" {
		c.brokenSrc = c.src
		raw := c.rep.DiagnosticTrace
		if raw == "" {
			raw = c.rep.Reason
		}
		var eLines []int
		c.diagTrace, eLines = r.compressDiag(raw)
		c.errorLines = eLines
		if c.rep.NumericalDiag != nil && c.rep.NumericalDiag.Summary != "" {
			c.diagTrace += "\nnumerical_diag[" + c.rep.NumericalDiag.Category + "]: " + c.rep.NumericalDiag.Summary
			if len(c.rep.NumericalDiag.Hints) > 0 {
				c.diagTrace += "\nhint: " + c.rep.NumericalDiag.Hints[0]
			}
		}
		if c.rep.ResourceDiff != nil && c.rep.ResourceDiff.Summary != "" {
			c.diagTrace += "\nresource_diff: " + c.rep.ResourceDiff.Summary
		}
		r.recordFailureDigest(c.rep.ErrorStage + ": " + c.diagTrace)
		return attemptRepair
	}
	return attemptDone
}

// describeLint lists the violated T0 rules for the model, together with their source lines and excerpts.
func describeLint(rep *verify.LintReport) (string, []int) {
	var msgs []string
	var lines []int
	for _, d := range rep.Diagnostics {
		if !strings.EqualFold(d.Severity, "error") {
			continue
		}
		if len(msgs) < 6 {
			entry := fmt.Sprintf("line %d %s: %s", d.Line, d.RuleID, trimMax(d.Message, 160))
			if ex := strings.TrimSpace(d.Excerpt); ex != "" {
				entry += " | " + trimMax(ex, 120)
			}
			msgs = append(msgs, entry)
		}
		if d.Line > 0 {
			lines = append(lines, int(d.Line))
		}
	}
	return "T0 lint rejected: " + strings.Join(msgs, "; "), lines
}
