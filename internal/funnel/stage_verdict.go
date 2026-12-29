package funnel

import (
	"fmt"
	"math"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// judge runs the Rust verdict on the paired rows, topping up an undecided fast-path run.
func (s *screenRun) judge() (Aggregate, error) {
	cfg, rep := &s.cfg, &s.rep
	rows := s.rows
	opts := cfg.VerdictOpts
	if opts.FloorPct <= 0 {
		opts.FloorPct = 0.5
	}
	if opts.MinPairs <= 0 {
		opts.MinPairs = 3
	}
	// Bonferroni across the cases of one candidate is on by default (review P1-statistics).
	// A negative value disables it explicitly.
	if opts.FWERComparisons == 0 && len(cfg.Cases) > 1 {
		opts.FWERComparisons = len(cfg.Cases)
	} else if opts.FWERComparisons < 0 {
		opts.FWERComparisons = 0
	}
	if cfg.TimingMode == "cold" && opts.ExpectedFlushBytes == nil {
		fb := cfg.FlushBytes
		opts.ExpectedFlushBytes = &fb
	}

	if cfg.PromotionRule == RuleGuardrail {
		return s.judgeGuardrail(opts)
	}
	s.usedOpts = opts
	fwerDisabled := cfg.VerdictOpts.FWERComparisons < 0

	vres, err := cfg.Verifier.Verdict(rows, opts)
	if err != nil {
		return Aggregate{}, err
	}
	rep.StageReached = "T2"
	rep.T2Rows = rows
	rep.Verdicts = vres.Verdicts

	verdictsMutated := false
	if s.residentT2 {
		downgradeResidentEnvJitterToNoisy(s.rows, vres.Verdicts)
		verdictsMutated = true
	}
	agg := AggregateVerdictsWithMode(vres.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode)
	applyOrderBiasGuard(vres.Verdicts, s.schedule, opts.FloorPct)
	verdictsMutated = true
	agg = AggregateVerdictsWithMode(vres.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode)
	nUncertain := countUncertainVerdicts(vres.Verdicts)
	if cfg.Confirmation && s.confirmFullProcs > s.effectiveProcs && !agg.HasBad && !unanimousHugeConfirmGain(vres.Verdicts, agg) {
		extraProcs := s.confirmFullProcs - s.effectiveProcs
		extraSched := BalancedOrderOffset(extraProcs, len(s.schedule))
		rep.PromotionStats.T2ProcsSaved = 0
		rep.PromotionStats.T2ProcsExecuted += len(extraSched)
		if err := s.timeExtra(extraSched); err != nil {
			return Aggregate{}, err
		}
		s.effectiveProcs = s.confirmFullProcs
		s.schedule = append(s.schedule, extraSched...)
		s.buildRows()
		rep.T2Rows = s.rows
		if !fwerDisabled {
			opts.FWERComparisons = TopUpFWERComparisons(opts.FWERComparisons, len(cfg.Cases))
			s.usedOpts = opts
		}
		vres, err = cfg.Verifier.Verdict(s.rows, opts)
		if err != nil {
			return Aggregate{}, err
		}
		applyOrderBiasGuard(vres.Verdicts, s.schedule, opts.FloorPct)
		if s.residentT2 {
			downgradeResidentEnvJitterToNoisy(s.rows, vres.Verdicts)
		}
		rep.Verdicts = vres.Verdicts
		agg = AggregateVerdictsWithMode(vres.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode)
		nUncertain = countUncertainVerdicts(vres.Verdicts)
	}
	// Adaptive T2 top-up: run extra pairs up to max(PairedProcs, 8) selectively on INCONCLUSIVE/NOISY
	// subset cases when either (a) the initial window did not pass due to NOISY/INCONCLUSIVE without a
	// clear regression, or (b) on a multi-shape fast-path window (>=6 cases) half or more of the shapes
	// remain INCONCLUSIVE/NOISY so a single lucky shape cannot promote before majority convergence.
	majorityUncertainMulti := s.fastPathHuge && len(cfg.Cases) >= 6 && len(vres.Verdicts) > 0 && nUncertain*2 >= len(vres.Verdicts)
	canSalvage := !agg.HasBad && !agg.HasRegression && agg.GainPct > -0.5 && (!agg.Pass() || majorityUncertainMulti)
	confirmMinorityNoiseSalvage := cfg.Confirmation && canSalvage && agg.HasGain && agg.GainPct > 2.0 &&
		(agg.HasNoisy || agg.WorstVerdict == "INCONCLUSIVE") && nUncertain > 0 && nUncertain <= max(2, len(cfg.Cases)/4) && s.effectiveProcs < 12
	shouldTopUp := confirmMinorityNoiseSalvage || (canSalvage && s.effectiveProcs < 8 && nUncertain > 0 &&
		((s.fastPathHuge && (majorityUncertainMulti || agg.HasNoisy || agg.WorstVerdict == "INCONCLUSIVE" || agg.WorstVerdict == "NOISY")) ||
			(agg.HasGain && agg.GainPct > 0 && (agg.HasNoisy || agg.WorstVerdict == "INCONCLUSIVE"))))
	if shouldTopUp {
		vres, agg, err = s.topUpT2(opts, vres, agg)
		if err != nil {
			return Aggregate{}, err
		}
	} else if !agg.HasBad && !agg.HasRegression && s.effectiveProcs < 8 {
		if domCases := varianceDominantCheapCases(s.rows, vres.Verdicts); len(domCases) > 0 {
			target := min(8, s.effectiveProcs+3)
			vres, agg, err = s.topUpT2Cases(opts, vres, agg, domCases, target)
			if err != nil {
				return Aggregate{}, err
			}
		}
	}
	if verdictsMutated {
		vres.Markdown = renderVerdictMarkdown(vres.Verdicts, "VERDICT")
	}
	rep.Verdicts = vres.Verdicts
	s.vres = vres
	return agg, nil
}

func countUncertainVerdicts(verdicts []verify.VerdictResult) int {
	n := 0
	for _, v := range verdicts {
		if v.Verdict == "INCONCLUSIVE" || v.Verdict == "NOISY" {
			n++
		}
	}
	return n
}

func unanimousHugeConfirmGain(verdicts []verify.VerdictResult, agg Aggregate) bool {
	if len(verdicts) == 0 || agg.HasBad || agg.HasRegression || agg.HasNoisy || !agg.Pass() || agg.GainPct < 50.0 {
		return false
	}
	for _, v := range verdicts {
		if v.Verdict != "GAIN" || v.MeanReductionPct == nil || *v.MeanReductionPct < 50.0 {
			return false
		}
	}
	return true
}

func verdictCaseInt(raw any) (int, bool) {
	switch c := raw.(type) {
	case int:
		return c, true
	case int64:
		return int(c), true
	case float64:
		return int(c), true
	default:
		return 0, false
	}
}

func uncertainTopUpCases(allCases []int, verdicts []verify.VerdictResult) []int {
	if len(allCases) <= 1 || len(verdicts) == 0 {
		return allCases
	}
	var subset []int
	seen := make(map[int]bool, len(verdicts))
	for _, v := range verdicts {
		cid, ok := verdictCaseInt(v.Case)
		if ok && (v.Verdict == "INCONCLUSIVE" || v.Verdict == "NOISY") && !seen[cid] {
			seen[cid] = true
			subset = append(subset, cid)
		}
	}
	if len(subset) == 0 {
		return allCases
	}
	return subset
}

// topUpT2 runs extra pairs up to max(PairedProcs, 8) (or +4 pairs up to 12 for confirmation
// minority-noise salvage) selectively on undecided cases.
func (s *screenRun) topUpT2(opts verify.VerdictOptions, vres verify.VerdictResponse, agg Aggregate) (verify.VerdictResponse, Aggregate, error) {
	cfg := &s.cfg
	effectiveProcs := s.effectiveProcs
	targetProcs := cfg.PairedProcs
	if targetProcs < 8 {
		targetProcs = 8
	}
	if cfg.Confirmation && targetProcs <= effectiveProcs && effectiveProcs < 12 {
		targetProcs = min(12, effectiveProcs+4)
	}
	if targetProcs <= effectiveProcs {
		return vres, agg, nil
	}
	subsetCases := uncertainTopUpCases(cfg.Cases, vres.Verdicts)
	return s.topUpT2Cases(opts, vres, agg, subsetCases, targetProcs)
}

// TopUpFWERComparisons returns the Bonferroni comparison count after re-measuring
// toppedUpCases uncertain cases on an additional look.
func TopUpFWERComparisons(baseFWER, toppedUpCases int) int {
	if toppedUpCases <= 0 {
		return baseFWER
	}
	if baseFWER <= 0 {
		return max(2, 1+toppedUpCases)
	}
	return baseFWER + toppedUpCases
}

func (s *screenRun) topUpT2Cases(opts verify.VerdictOptions, vres verify.VerdictResponse, agg Aggregate, subsetCases []int, targetProcs int) (verify.VerdictResponse, Aggregate, error) {
	rep := &s.rep
	effectiveProcs := s.effectiveProcs
	if targetProcs <= effectiveProcs || len(subsetCases) == 0 {
		return vres, agg, nil
	}
	extraProcs := targetProcs - effectiveProcs
	extraSched := BalancedOrderOffset(extraProcs, len(s.schedule))
	rep.PromotionStats.T2ProcsSaved = 0
	rep.PromotionStats.T2ProcsExecuted += len(extraSched)
	rep.PromotionStats.T2AdaptiveEscalated = true
	if err := s.timeExtraSubset(extraSched, subsetCases); err != nil {
		return vres, agg, err
	}
	s.effectiveProcs = targetProcs
	s.schedule = append(s.schedule, extraSched...)
	s.buildRows()
	rep.T2Rows = s.rows
	// Account only for the additional second-look comparisons actually re-measured.
	topUpOpts := opts
	if s.cfg.VerdictOpts.FWERComparisons >= 0 {
		topUpOpts.FWERComparisons = TopUpFWERComparisons(topUpOpts.FWERComparisons, len(subsetCases))
	} else {
		topUpOpts.FWERComparisons = 0
	}
	s.usedOpts = topUpOpts
	vres, err := s.cfg.Verifier.Verdict(s.rows, topUpOpts)
	if err != nil {
		return vres, agg, err
	}
	if s.residentT2 {
		downgradeResidentEnvJitterToNoisy(s.rows, vres.Verdicts)
	}
	applyOrderBiasGuard(vres.Verdicts, s.schedule, topUpOpts.FloorPct)
	rep.Verdicts = vres.Verdicts
	agg = AggregateVerdictsWithMode(vres.Verdicts, s.cfg.CaseWeights, s.cfg.ObjectiveMode)
	return vres, agg, nil
}

// varianceDominantCheapCases implements KernelForge's sigma-dominance detector:
// when a short/cheap INCONCLUSIVE or NOISY case contributes >50% of total suite variance
// while accounting for <min(25%, 1/N) of suite wall time, re-measure only that case.
func varianceDominantCheapCases(rows []map[string]any, verdicts []verify.VerdictResult) []int {
	if len(rows) < 2 || len(verdicts) == 0 {
		return nil
	}
	uncertain := make(map[int]bool, len(verdicts))
	for _, v := range verdicts {
		if cid, ok := verdictCaseInt(v.Case); ok && (v.Verdict == "INCONCLUSIVE" || v.Verdict == "NOISY") {
			uncertain[cid] = true
		}
	}
	if len(uncertain) == 0 {
		return nil
	}
	type stat struct {
		cid      int
		meanUs   float64
		variance float64
	}
	var stats []stat
	var totalMeanUs, totalVar float64
	for _, row := range rows {
		cid, ok := verdictCaseInt(row["case"])
		if !ok {
			continue
		}
		pairs, ok := row["pairs_us"].([][]float64)
		if !ok || len(pairs) < 3 {
			continue
		}
		var logRatios []float64
		var sumUs float64
		for _, p := range pairs {
			if len(p) >= 2 && p[0] > 0 && p[1] > 0 {
				sumUs += (p[0] + p[1]) * 0.5
				logRatios = append(logRatios, math.Log(p[0]/p[1]))
			}
		}
		if len(logRatios) < 3 {
			continue
		}
		meanUs := sumUs / float64(len(logRatios))
		var meanLR float64
		for _, lr := range logRatios {
			meanLR += lr
		}
		meanLR /= float64(len(logRatios))
		var ss float64
		for _, lr := range logRatios {
			d := lr - meanLR
			ss += d * d
		}
		variance := ss / float64(len(logRatios)-1)
		stats = append(stats, stat{cid: cid, meanUs: meanUs, variance: variance})
		totalMeanUs += meanUs
		totalVar += variance
	}
	if len(stats) < 2 || totalMeanUs <= 0 || totalVar <= 0 {
		return nil
	}
	wallCap := math.Min(0.25, 1.0/float64(len(stats)))
	var out []int
	for _, st := range stats {
		if !uncertain[st.cid] {
			continue
		}
		if st.variance/totalVar > 0.50 && st.meanUs/totalMeanUs < wallCap {
			out = append(out, st.cid)
		}
	}
	return out
}

func isResidentEnvJitterReason(reason string) bool {
	return strings.Contains(reason, "foreign compute process") ||
		strings.Contains(reason, "SM clock drift exceeded") ||
		strings.Contains(reason, "cross-slot SM clock drift") ||
		strings.Contains(reason, "GPU throttling detected") ||
		strings.Contains(reason, "external physical GPU activity")
}

// downgradeResidentEnvJitterToNoisy converts CHECK_MEASUREMENT verdicts caused purely by
// transient GPU frequency drift, throttling, or external compute-process intrusion during
// resident T2 evaluation — as well as GAIN/REGRESSION verdicts tainted by >10% cross-slot
// ABBA SM clock drift — into NOISY (preventing false REGRESSION/HasBad attribution while
// keeping structural measurement errors fail-closed as CHECK_MEASUREMENT).
func downgradeResidentEnvJitterToNoisy(rows []map[string]any, verdicts []verify.VerdictResult) {
	for i := range verdicts {
		v := &verdicts[i]
		if v.Verdict == "CHECK_MEASUREMENT" && len(v.Reasons) > 0 {
			envHits := 0
			structuralFault := false
			for _, r := range v.Reasons {
				if strings.HasPrefix(r, "FWER Bonferroni") {
					continue
				}
				if isResidentEnvJitterReason(r) {
					envHits++
				} else {
					structuralFault = true
					break
				}
			}
			if envHits > 0 && !structuralFault {
				v.Verdict = "NOISY"
			}
		}
		if i < len(rows) && (v.Verdict == "GAIN" || v.Verdict == "REGRESSION") {
			if minClk, maxClk, drifted := rowCrossSlotClockDrift(rows[i]); drifted {
				v.Verdict = "NOISY"
				v.Reasons = append(v.Reasons, fmt.Sprintf(
					"cross-slot SM clock drift exceeded 10%% during resident T2 (%.0f..%.0f MHz, %.1f%%)",
					minClk, maxClk, 100.0*(maxClk-minClk)/maxClk,
				))
			}
		}
	}
}

func rowCrossSlotClockDrift(row map[string]any) (minClk, maxClk float64, drifted bool) {
	envMap, ok := row["environment_protocols"].(map[string]any)
	if !ok {
		return 0, 0, false
	}
	for _, side := range []string{"control", "candidate"} {
		var protos []map[string]any
		switch raw := envMap[side].(type) {
		case []any:
			for _, item := range raw {
				if p, ok := item.(map[string]any); ok {
					protos = append(protos, p)
				}
			}
		case []map[string]any:
			protos = raw
		default:
			continue
		}
		for _, p := range protos {
			for _, k := range []string{"sm_clock_mhz_before", "sm_clock_mhz_after", "sm_clock_mhz_idle_before", "sm_clock_mhz_idle_after"} {
				var clk float64
				switch val := p[k].(type) {
				case int:
					clk = float64(val)
				case int64:
					clk = float64(val)
				case float64:
					clk = val
				}
				if clk > 0 {
					if minClk == 0 || clk < minClk {
						minClk = clk
					}
					if clk > maxClk {
						maxClk = clk
					}
				}
			}
		}
	}
	if minClk > 0 && maxClk > 0 && (maxClk-minClk)/maxClk > 0.10 {
		return minClk, maxClk, true
	}
	return minClk, maxClk, false
}

// applyOrderBiasGuard downgrades GAIN/REGRESSION to NOISY when AB pairs and BA pairs
// show opposing average reductions exceeding floorPct (active from >=3 pairs = 6 runs, 1 AB + 2 BA).
func applyOrderBiasGuard(verdicts []verify.VerdictResult, schedule []int, floorPct float64) {
	if len(schedule) < 6 || floorPct <= 0 {
		return
	}
	// Classify each pair by whether control ran first (AB: 0,1) or candidate ran first (BA: 1,0).
	nPairs := len(schedule) / 2
	pairIsAB := make([]bool, nPairs)
	for p := 0; p < nPairs; p++ {
		pairIsAB[p] = schedule[2*p] == 0
	}
	for i := range verdicts {
		v := &verdicts[i]
		if v.Verdict != "GAIN" && v.Verdict != "REGRESSION" {
			continue
		}
		if len(v.PairReductionsPct) < 3 || len(v.PairReductionsPct) > len(pairIsAB) {
			continue
		}
		var abSum, baSum float64
		var abN, baN int
		for p, red := range v.PairReductionsPct {
			if pairIsAB[p] {
				abSum += red
				abN++
			} else {
				baSum += red
				baN++
			}
		}
		if abN < 1 || baN < 1 {
			continue
		}
		abMean := abSum / float64(abN)
		baMean := baSum / float64(baN)
		if (abMean > floorPct && baMean < -floorPct) || (abMean < -floorPct && baMean > floorPct) {
			v.Verdict = "NOISY"
			v.Reasons = append(v.Reasons, fmt.Sprintf("AB/BA order bias: AB mean %+.2f%% opposes BA mean %+.2f%%", abMean, baMean))
		}
	}
}

// timeExtra appends more timing runs to every case.
func (s *screenRun) timeExtra(schedule []int) error {
	return s.timeExtraSubset(schedule, s.cfg.Cases)
}

// timeExtraSubset appends more timing runs selectively to targetCases.
func (s *screenRun) timeExtraSubset(schedule []int, targetCases []int) error {
	if len(targetCases) == 0 {
		return nil
	}
	if s.residentT2 {
		return s.timeResidentMultiCase(schedule, targetCases)
	}
	if s.multiT2 {
		return s.timeMultiCase(schedule, targetCases)
	}
	want := make(map[int]bool, len(targetCases))
	for _, cid := range targetCases {
		want[cid] = true
	}
	for _, p := range s.paired {
		if !want[p.caseID] {
			continue
		}
		if err := s.timeCase(p, schedule); err != nil {
			return err
		}
	}
	return nil
}

func (s *screenRun) applyAggregate(agg Aggregate) (hasGain, hasBad bool) {
	rep := &s.rep
	rep.Aggregate = &agg
	hasGain = agg.HasGain
	hasBad = agg.HasBad || agg.HasNoisy || agg.HasRegression || agg.GainPct <= 0
	rep.Passed = agg.Pass()
	if agg.Guardrail != nil {
		hasGain, hasBad = rep.Passed, !rep.Passed
		if hasBad {
			rep.Reason = "guardrail: " + agg.Guardrail.Reason
		}
	}
	if agg.Guardrail == nil && !rep.Passed && agg.HasGain {
		switch {
		case agg.HasBad:
			rep.Reason = "GAIN on some case but another case is INCORRECT or CHECK_MEASUREMENT"
		case agg.HasNoisy:
			rep.Reason = "GAIN on some case but another case is NOISY"
		case agg.HasRegression:
			rep.Reason = "GAIN on some case but another case REGRESSED"
		default:
			rep.Reason = fmt.Sprintf("GAIN on some case but weighted total time did not improve (%.2f%%)", agg.GainPct)
		}
	}
	if s.t1Rejected && hasGain && !hasBad {
		rep.PromotionStats.AuditFalseNegatives = 1
	}
	for _, v := range rep.Verdicts {
		if v.Verdict == "INCORRECT" {
			for _, r := range v.Reasons {
				matchedStage := ""
				for _, st := range []string{StatefulIntegrityStage, "storage_overlap", "output_layout", "dtype_mismatch", "candidate_oom", "post_bench_replay"} {
					if strings.Contains(r, st) {
						matchedStage = st
						break
					}
				}
				if matchedStage != "" {
					rep.ErrorStage = matchedStage
					if rep.DiagnosticTrace == "" {
						rep.DiagnosticTrace = r
					}
					if rep.Reason == "" {
						rep.Reason = fmt.Sprintf("case %v failed %s: %s", v.Case, matchedStage, r)
					}
					break
				}
			}
		}
	}
	return hasGain, hasBad
}
