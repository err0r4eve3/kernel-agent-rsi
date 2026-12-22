package funnel

import (
	"fmt"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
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

	vres, err := cfg.Verifier.Verdict(rows, opts)
	if err != nil {
		return Aggregate{}, err
	}
	rep.StageReached = "T2"
	rep.T2Rows = rows
	rep.Verdicts = vres.Verdicts

	agg := AggregateVerdicts(vres.Verdicts, cfg.CaseWeights)
	// Adaptive T2 top-up: if huge-gain fast path returned INCONCLUSIVE/NOISY, run extra pairs up to max(PairedProcs, 8).
	if s.fastPathHuge && (agg.WorstVerdict == "INCONCLUSIVE" || agg.WorstVerdict == "NOISY") {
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
	rows, effectiveProcs := s.rows, s.effectiveProcs
	targetProcs := cfg.PairedProcs
	if targetProcs < 8 {
		targetProcs = 8
	}
	if targetProcs <= effectiveProcs {
		return vres, agg, nil
	}
	extraProcs := targetProcs - effectiveProcs
	extraSched := BalancedOrder(extraProcs)
	rep.PromotionStats.T2ProcsSaved = 0
	rep.PromotionStats.T2ProcsExecuted += len(extraSched)
	rep.PromotionStats.T2AdaptiveEscalated = true
	topUp := s.topUpPerCase
	if cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1 {
		topUp = s.topUpMultiCase
	}
	err := topUp(extraSched)
	if err != nil {
		return vres, agg, err
	}
	vres, err = cfg.Verifier.Verdict(rows, opts)
	if err != nil {
		return vres, agg, err
	}
	rep.Verdicts = vres.Verdicts
	agg = AggregateVerdicts(vres.Verdicts, cfg.CaseWeights)
	return vres, agg, nil
}

func (s *screenRun) topUpMultiCase(extraSched []int) error {
	cfg, rep := &s.cfg, &s.rep
	sources, rows, cacheRoot := s.sources(), s.rows, s.cacheRoot
	var extraMulti [2][]map[int]adapter.MeasureResult
	for _, side := range extraSched {
		rep.AdapterCalls++
		mres, merr := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
			SourcePath:  sources[side],
			Cases:       cfg.Cases,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed,
			Samples:     cfg.PairedSamples,
			TimingMode:  cfg.TimingMode,
			FlushBytes:  cfg.FlushBytes,
			Monitor:     cfg.Monitor,
			DeviceIndex: cfg.DeviceIndex,
			CacheRoot:   cacheRoot,
		})
		if merr != nil {
			return merr
		}
		extraMulti[side] = append(extraMulti[side], mres)
	}
	for i, row := range rows {
		cid, _ := caseIDOf(row["case"])
		prevPairs, _ := row["pairs_us"].([][]float64)
		for j := 0; j < len(extraMulti[0]) && j < len(extraMulti[1]); j++ {
			r0, r1 := extraMulti[0][j][cid], extraMulti[1][j][cid]
			if r0.MedianUs != nil && r1.MedianUs != nil {
				prevPairs = append(prevPairs, []float64{*r0.MedianUs, *r1.MedianUs})
			}
		}
		rows[i]["pairs_us"] = prevPairs
		if prevSched, ok := row["schedule"].([]int); ok {
			rows[i]["schedule"] = append(prevSched, extraSched...)
		}
	}
	return nil
}

func (s *screenRun) topUpPerCase(extraSched []int) error {
	cfg, rep := &s.cfg, &s.rep
	sources, rows, cacheRoot := s.sources(), s.rows, s.cacheRoot
	for i, row := range rows {
		cid, _ := caseIDOf(row["case"])
		var extraRuns [2][]adapter.MeasureResult
		for _, side := range extraSched {
			rep.AdapterCalls++
			r, rerr := cfg.Adapter.Measure(adapter.MeasureRequest{
				SourcePath:  sources[side],
				Case:        cid,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed + cid,
				Samples:     cfg.PairedSamples,
				TimingMode:  cfg.TimingMode,
				FlushBytes:  cfg.FlushBytes,
				Monitor:     cfg.Monitor,
				DeviceIndex: cfg.DeviceIndex,
				CacheRoot:   cacheRoot,
			})
			if rerr != nil {
				return rerr
			}
			extraRuns[side] = append(extraRuns[side], r)
		}
		prevPairs, _ := row["pairs_us"].([][]float64)
		for j := 0; j < len(extraRuns[0]) && j < len(extraRuns[1]); j++ {
			if extraRuns[0][j].MedianUs != nil && extraRuns[1][j].MedianUs != nil {
				prevPairs = append(prevPairs, []float64{*extraRuns[0][j].MedianUs, *extraRuns[1][j].MedianUs})
			}
		}
		rows[i]["pairs_us"] = prevPairs
		if prevSched, ok := row["schedule"].([]int); ok {
			rows[i]["schedule"] = append(prevSched, extraSched...)
		}
	}
	return nil
}

func (s *screenRun) applyAggregate(agg Aggregate) (hasGain, hasBad bool) {
	rep := &s.rep
	rep.Aggregate = &agg
	hasGain = agg.HasGain
	hasBad = agg.HasBad || agg.HasRegression || agg.GainPct <= 0
	rep.Passed = agg.Pass()
	if !rep.Passed && agg.HasGain {
		switch {
		case agg.HasBad:
			rep.Reason = "GAIN on some case but another case is INCORRECT or CHECK_MEASUREMENT"
		case agg.HasRegression:
			rep.Reason = "GAIN on some case but another case REGRESSED"
		default:
			rep.Reason = fmt.Sprintf("GAIN on some case but weighted total time did not improve (%.2f%%)", agg.GainPct)
		}
	}
	if s.t1Rejected && hasGain && !hasBad {
		rep.PromotionStats.AuditFalseNegatives = 1
	}
	return hasGain, hasBad
}
