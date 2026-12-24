package funnel

import (
	"fmt"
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

	vres, err := cfg.Verifier.Verdict(rows, opts)
	if err != nil {
		return Aggregate{}, err
	}
	rep.StageReached = "T2"
	rep.T2Rows = rows
	rep.Verdicts = vres.Verdicts

	if s.residentT2 {
		downgradeResidentEnvJitterToNoisy(s.rows, vres.Verdicts)
	}
	agg := AggregateVerdictsWithMode(vres.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode)
	applyOrderBiasGuard(vres.Verdicts, s.schedule, opts.FloorPct)
	agg = AggregateVerdictsWithMode(vres.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode)
	// Adaptive T2 top-up: run extra pairs up to max(PairedProcs, 8) when either the huge-gain
	// fast path was inconclusive, or a majority-GAIN candidate hit NOISY/INCONCLUSIVE under jitter.
	shouldTopUp := (s.fastPathHuge && (agg.WorstVerdict == "INCONCLUSIVE" || agg.WorstVerdict == "NOISY")) ||
		(agg.HasGain && !agg.HasBad && !agg.HasRegression && agg.GainPct > 0 && (agg.HasNoisy || agg.WorstVerdict == "INCONCLUSIVE") && s.effectiveProcs < 8)
	if shouldTopUp {
		vres, agg, err = s.topUpT2(opts, vres, agg)
		if err != nil {
			return Aggregate{}, err
		}
	}
	s.vres = vres
	return agg, nil
}

// topUpT2 runs extra pairs up to max(PairedProcs, 8) when the huge-gain fast path was inconclusive.
func (s *screenRun) topUpT2(opts verify.VerdictOptions, vres verify.VerdictResponse, agg Aggregate) (verify.VerdictResponse, Aggregate, error) {
	cfg, rep := &s.cfg, &s.rep
	effectiveProcs := s.effectiveProcs
	targetProcs := cfg.PairedProcs
	if targetProcs < 8 {
		targetProcs = 8
	}
	if targetProcs <= effectiveProcs {
		return vres, agg, nil
	}
	extraProcs := targetProcs - effectiveProcs
	extraSched := BalancedOrderOffset(extraProcs, len(s.schedule))
	rep.PromotionStats.T2ProcsSaved = 0
	rep.PromotionStats.T2ProcsExecuted += len(extraSched)
	rep.PromotionStats.T2AdaptiveEscalated = true
	if err := s.timeExtra(extraSched); err != nil {
		return vres, agg, err
	}
	s.schedule = append(s.schedule, extraSched...)
	s.buildRows()
	rep.T2Rows = s.rows
	// Account for the additional look when topping up from the AdaptiveT2 fast path.
	topUpOpts := opts
	if topUpOpts.FWERComparisons <= 0 {
		topUpOpts.FWERComparisons = 2
	} else {
		topUpOpts.FWERComparisons *= 2
	}
	s.usedOpts = topUpOpts
	vres, err := cfg.Verifier.Verdict(s.rows, topUpOpts)
	if err != nil {
		return vres, agg, err
	}
	if s.residentT2 {
		downgradeResidentEnvJitterToNoisy(s.rows, vres.Verdicts)
	}
	applyOrderBiasGuard(vres.Verdicts, s.schedule, topUpOpts.FloorPct)
	rep.Verdicts = vres.Verdicts
	agg = AggregateVerdictsWithMode(vres.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode)
	return vres, agg, nil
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
				if strings.Contains(r, "foreign compute process") ||
					strings.Contains(r, "SM clock drift exceeded") ||
					strings.Contains(r, "GPU throttling detected") ||
					strings.Contains(r, "external physical GPU activity") {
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
		protos, ok := envMap[side].([]any)
		if !ok {
			continue
		}
		for _, item := range protos {
			p, ok := item.(map[string]any)
			if !ok {
				continue
			}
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
// show opposing average reductions exceeding floorPct.
func applyOrderBiasGuard(verdicts []verify.VerdictResult, schedule []int, floorPct float64) {
	if len(schedule) < 8 || floorPct <= 0 {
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
		if len(v.PairReductionsPct) < 4 || len(v.PairReductionsPct) > len(pairIsAB) {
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
		if abN < 2 || baN < 2 {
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
	if s.residentT2 {
		return s.timeResidentMultiCase(schedule)
	}
	if s.multiT2 {
		return s.timeMultiCase(schedule)
	}
	for _, p := range s.paired {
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
				if strings.Contains(r, StatefulIntegrityStage) {
					rep.ErrorStage = StatefulIntegrityStage
					if rep.DiagnosticTrace == "" {
						rep.DiagnosticTrace = r
					}
					if rep.Reason == "" {
						rep.Reason = fmt.Sprintf("case %v failed %s: %s", v.Case, StatefulIntegrityStage, r)
					}
					break
				}
				if strings.Contains(r, "post_bench_replay") {
					rep.ErrorStage = "post_bench_replay"
					if rep.DiagnosticTrace == "" {
						rep.DiagnosticTrace = r
					}
					if rep.Reason == "" {
						rep.Reason = fmt.Sprintf("case %v failed post_bench_replay: %s", v.Case, r)
					}
					break
				}
			}
		}
	}
	return hasGain, hasBad
}
