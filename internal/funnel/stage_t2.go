package funnel

import (
	"math"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// BalancedOrder generates an ABBA/BAAB schedule for `procs` pairs (0=control, 1=candidate).
func BalancedOrder(procs int) []int {
	if procs < 2 {
		procs = 2
	}
	pat := []int{0, 1, 1, 0, 1, 0, 0, 1}
	out := make([]int, 0, 2*procs)
	for len(out) < 2*procs {
		out = append(out, pat...)
	}
	return out[:2*procs]
}

// benchmarkT2 is the fresh process-isolated ABBA/BAAB paired benchmark (no cached baseline).
func (s *screenRun) benchmarkT2() (bool, error) {
	cfg := &s.cfg
	s.planT2()
	measure := s.pairedPerCase
	if cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1 {
		measure = s.pairedMultiCase
	}
	if err := measure(); err != nil {
		return false, err
	}
	agg, err := s.judge()
	if err != nil {
		return false, err
	}
	hasGain, hasBad := s.applyAggregate(agg)
	s.checkPhysics()
	s.updateUQ(hasGain, hasBad)
	s.writeVerdict()
	return true, nil
}

// planT2 sizes the paired schedule, adapting it to the T1 gain when AdaptiveT2 is set.
func (s *screenRun) planT2() {
	cfg, rep := &s.cfg, &s.rep
	if s.t1Rejected {
		rep.PromotionStats.AuditPromoted = 1
	} else {
		rep.PromotionStats.T2Promoted = 1
	}
	effectiveProcs := cfg.PairedProcs
	fastPathHuge := false
	if cfg.AdaptiveT2 && !s.t1Rejected && len(rep.T1Summary) > 0 {
		t1Gain := weightedT1GainPct(rep.T1Summary, cfg.CaseWeights)
		if math.Abs(t1Gain) < 2.0 && effectiveProcs < 8 {
			effectiveProcs = 8
			rep.PromotionStats.T2AdaptiveEscalated = true
		} else if t1Gain >= 20.0 && effectiveProcs > 3 {
			rep.PromotionStats.T2ProcsSaved += 2 * (effectiveProcs - 3)
			effectiveProcs = 3
			fastPathHuge = true
		}
	}
	schedule := BalancedOrder(effectiveProcs)
	rep.PromotionStats.T2ProcsExecuted = len(schedule)
	s.effectiveProcs, s.fastPathHuge, s.schedule = effectiveProcs, fastPathHuge, schedule
}

func (s *screenRun) pairedMultiCase() error {
	cfg, rep := &s.cfg, &s.rep
	sources, schedule, cacheRoot := s.sources(), s.schedule, s.cacheRoot
	var rows []map[string]any

	var preMulti [2]map[int]adapter.MeasureResult
	for side := 0; side < 2; side++ {
		rep.AdapterCalls++
		mres, err := cfg.Adapter.PreflightMulti(adapter.MultiMeasureRequest{
			SourcePath: sources[side],
			Cases:      cfg.Cases,
			Mode:       cfg.Mode,
			Seed:       cfg.Seed,
			CacheRoot:  cacheRoot,
		})
		if err != nil {
			return err
		}
		preMulti[side] = mres
	}
	runsMulti := make([][]map[int]adapter.MeasureResult, 2)
	for _, side := range schedule {
		rep.AdapterCalls++
		mres, err := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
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
		if err != nil {
			return err
		}
		runsMulti[side] = append(runsMulti[side], mres)
	}
	for _, caseID := range cfg.Cases {
		pre0 := preMulti[0][caseID]
		pre1 := preMulti[1][caseID]
		nativeDrifted := false
		allCorrect := pre0.Correct && pre1.Correct
		var r0, r1 []adapter.MeasureResult
		for _, m := range runsMulti[0] {
			r := m[caseID]
			r0 = append(r0, r)
			if !r.Correct {
				allCorrect = false
			}
			if !strPtrEq(r.NativeSignature, pre0.NativeSignature) {
				nativeDrifted = true
			}
		}
		for _, m := range runsMulti[1] {
			r := m[caseID]
			r1 = append(r1, r)
			if !r.Correct {
				allCorrect = false
			}
			if !strPtrEq(r.NativeSignature, pre1.NativeSignature) {
				nativeDrifted = true
			}
		}
		pairsUs := make([][]float64, 0, cfg.PairedProcs)
		for i := 0; i < len(r0) && i < len(r1); i++ {
			if r0[i].MedianUs != nil && r1[i].MedianUs != nil {
				pairsUs = append(pairsUs, []float64{*r0[i].MedianUs, *r1[i].MedianUs})
			}
		}
		coldCtrl := make([]any, 0, len(r0))
		coldCand := make([]any, 0, len(r1))
		envCtrl := make([]any, 0, len(r0))
		envCand := make([]any, 0, len(r1))
		for _, r := range r0 {
			coldCtrl = append(coldCtrl, r.ColdProtocol)
			envCtrl = append(envCtrl, r.EnvironmentProtocol)
		}
		for _, r := range r1 {
			coldCand = append(coldCand, r.ColdProtocol)
			envCand = append(envCand, r.EnvironmentProtocol)
		}
		rows = append(rows, map[string]any{
			"case":                       caseID,
			"mode":                       cfg.Mode,
			"timing_mode":                cfg.TimingMode,
			"evidence_schema":            "kernel-agent-rsi-paired/v1",
			"control_source_sha256":      pre0.SourceSHA256,
			"candidate_source_sha256":    pre1.SourceSHA256,
			"control_cache_dir":          pre0.CacheDir,
			"candidate_cache_dir":        pre1.CacheDir,
			"control_native_signature":   pre0.NativeSignature,
			"candidate_native_signature": pre1.NativeSignature,
			"native_changed_between_preflight_and_timing": nativeDrifted,
			"native_preflight_passed":                     true,
			"correct":                                     allCorrect,
			"schedule":                                    schedule,
			"pairs_us":                                    pairsUs,
			"cold_protocols":                              map[string]any{"control": coldCtrl, "candidate": coldCand},
			"environment_protocols":                       map[string]any{"control": envCtrl, "candidate": envCand},
		})
	}
	s.rows = rows
	return nil
}

func (s *screenRun) pairedPerCase() error {
	cfg, rep := &s.cfg, &s.rep
	sources, schedule, cacheRoot := s.sources(), s.schedule, s.cacheRoot
	var rows []map[string]any

	for _, caseID := range cfg.Cases {
		var pre [2]adapter.MeasureResult
		for side := 0; side < 2; side++ {
			rep.AdapterCalls++
			r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
				SourcePath: sources[side],
				Case:       caseID,
				Mode:       cfg.Mode,
				Seed:       cfg.Seed + caseID,
				CacheRoot:  cacheRoot,
			})
			if err != nil {
				return err
			}
			pre[side] = r
		}

		var runs [2][]adapter.MeasureResult
		for _, side := range schedule {
			rep.AdapterCalls++
			r, err := cfg.Adapter.Measure(adapter.MeasureRequest{
				SourcePath:  sources[side],
				Case:        caseID,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed + caseID,
				Samples:     cfg.PairedSamples,
				TimingMode:  cfg.TimingMode,
				FlushBytes:  cfg.FlushBytes,
				Monitor:     cfg.Monitor,
				DeviceIndex: cfg.DeviceIndex,
				CacheRoot:   cacheRoot,
			})
			if err != nil {
				return err
			}
			runs[side] = append(runs[side], r)
		}

		nativeDrifted := false
		allCorrect := pre[0].Correct && pre[1].Correct
		for side := 0; side < 2; side++ {
			for _, r := range runs[side] {
				if !r.Correct {
					allCorrect = false
				}
				if !strPtrEq(r.NativeSignature, pre[side].NativeSignature) {
					nativeDrifted = true
				}
			}
		}

		pairsUs := make([][]float64, 0, cfg.PairedProcs)
		for i := 0; i < len(runs[0]) && i < len(runs[1]); i++ {
			if runs[0][i].MedianUs != nil && runs[1][i].MedianUs != nil {
				pairsUs = append(pairsUs, []float64{*runs[0][i].MedianUs, *runs[1][i].MedianUs})
			}
		}

		coldCtrl := make([]any, 0, len(runs[0]))
		coldCand := make([]any, 0, len(runs[1]))
		envCtrl := make([]any, 0, len(runs[0]))
		envCand := make([]any, 0, len(runs[1]))
		for _, r := range runs[0] {
			coldCtrl = append(coldCtrl, r.ColdProtocol)
			envCtrl = append(envCtrl, r.EnvironmentProtocol)
		}
		for _, r := range runs[1] {
			coldCand = append(coldCand, r.ColdProtocol)
			envCand = append(envCand, r.EnvironmentProtocol)
		}

		rows = append(rows, map[string]any{
			"case":                       caseID,
			"mode":                       cfg.Mode,
			"timing_mode":                cfg.TimingMode,
			"evidence_schema":            "kernel-agent-rsi-paired/v1",
			"control_source_sha256":      pre[0].SourceSHA256,
			"candidate_source_sha256":    pre[1].SourceSHA256,
			"control_cache_dir":          pre[0].CacheDir,
			"candidate_cache_dir":        pre[1].CacheDir,
			"control_native_signature":   pre[0].NativeSignature,
			"candidate_native_signature": pre[1].NativeSignature,
			"native_changed_between_preflight_and_timing": nativeDrifted,
			"native_preflight_passed":                     true,
			"correct":                                     allCorrect,
			"schedule":                                    schedule,
			"pairs_us":                                    pairsUs,
			"cold_protocols":                              map[string]any{"control": coldCtrl, "candidate": coldCand},
			"environment_protocols":                       map[string]any{"control": envCtrl, "candidate": envCand},
		})
	}
	s.rows = rows
	return nil
}

func strPtrEq(a, b *string) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	return *a == *b
}
