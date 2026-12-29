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
	return BalancedOrderOffset(procs, 0)
}

// BalancedOrderOffset continues the ABBA/BAAB schedule starting from `offset` individual runs
// so topped-up schedules preserve 50/50 AB vs BA balance.
func BalancedOrderOffset(procs, offset int) []int {
	if procs <= 0 {
		return nil
	}
	pat := []int{0, 1, 1, 0, 1, 0, 0, 1}
	out := make([]int, 0, 2*procs)
	for i := 0; i < 2*procs; i++ {
		out = append(out, pat[(offset+i)%len(pat)])
	}
	return out
}

// benchmarkT2 runs paired T2 timing. Search phase may opt into ResidentT2 when T1Resident
// is set; confirmChampion always disables ResidentT2 so final confirmation is fresh-process isolated.
func (s *screenRun) benchmarkT2() (bool, error) {
	cfg := &s.cfg
	s.planT2()
	measure := s.pairedPerCase
	// ResidentWorker probes GPU telemetry before/after each slot via internal/probe while excluding
	// its own worker PGID, so ResidentT2 works cleanly with real SMI monitors as well as noop.
	s.residentT2 = cfg.ResidentT2 && cfg.T1Resident != nil && len(cfg.Cases) > 0
	s.multiT2 = cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1
	if s.residentT2 {
		measure = s.pairedResidentMultiCase
	} else {
		// Release T1Resident GPU memory before spawning isolated T2 subprocesses on the same device.
		if cfg.T1Resident != nil {
			_ = cfg.T1Resident.Close()
		}
		if s.multiT2 {
			measure = s.pairedMultiCase
		}
	}
	if err := measure(); err != nil {
		return false, err
	}
	s.buildRows()
	agg, err := s.judge()
	if err != nil {
		return false, err
	}
	hasGain, hasBad := s.applyAggregate(agg)
	if s.checkPhysics() {
		physicsReason := s.rep.Reason
		s.vres.Verdicts = append(s.vres.Verdicts[:0], s.rep.Verdicts...)
		newAgg := AggregateVerdictsWithMode(s.rep.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode)
		if agg.Guardrail != nil {
			g := *agg.Guardrail
			g.Passed = false
			if physicsReason != "" {
				g.Reason = physicsReason
			}
			newAgg.Guardrail = &g
		}
		s.rep.PromotionStats.AuditFalseNegatives = 0
		s.vres.Markdown = renderVerdictMarkdown(s.rep.Verdicts, "VERDICT")
		hasGain, hasBad = s.applyAggregate(newAgg)
		if physicsReason != "" {
			s.rep.Reason = physicsReason
		}
	}
	s.updateUQ(hasGain, hasBad)
	if err := s.writeVerdict(); err != nil {
		return false, err
	}
	s.storeResult()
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
	if cfg.Confirmation && !s.t1Rejected && effectiveProcs >= 8 {
		// Two-stage sequential confirmation: start with 4 fresh-seed isolated ABBA/BAAB pairs
		// (8 processes). Unanimous >=2.0x (GainPct >= 50%) clean GAINs stop immediately; any
		// <2.0x marginal gain or uncertain shape completes the full confirmFullProcs (8 pairs = 16 procs)
		// in judge() without losing statistical power.
		s.confirmFullProcs = effectiveProcs
		initial := max(4, effectiveProcs/2)
		rep.PromotionStats.T2ProcsSaved += 2 * (effectiveProcs - initial)
		effectiveProcs = initial
	} else if cfg.AdaptiveT2 && !s.t1Rejected && len(rep.T1Summary) > 0 {
		t1Gain := WeightedT1GainPctWithMode(rep.T1Summary, cfg.CaseWeights, cfg.ObjectiveMode)
		if len(cfg.Cases) >= 6 {
			// Multi-shape operators (>=6 shapes): always start with a minimal 3-pair balanced window across all
			// shapes, then selectively top up only INCONCLUSIVE/NOISY cases in judge() instead of running 16 slots
			// across every already-decided shape.
			if effectiveProcs > 3 {
				rep.PromotionStats.T2ProcsSaved += 2 * (effectiveProcs - 3)
				effectiveProcs = 3
			}
			fastPathHuge = true
		} else if math.Abs(t1Gain) < 2.0 && effectiveProcs < 8 {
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

// pairedCase holds every T2 run of one case, so that a top-up is judged by the same rules as the
// first round. Index 0 is the control, 1 is the candidate.
type pairedCase struct {
	caseID int
	pre    [2]adapter.MeasureResult
	runs   [2][]adapter.MeasureResult
}

// row renders the evidence that the Rust verdict checks.
func (p *pairedCase) row(cfg *ScreenConfig, schedule []int) map[string]any {
	nativeDrifted := false
	_, ocPre0 := p.pre[0].OutputContractViolation()
	ocStage1, ocPre1 := p.pre[1].OutputContractViolation()
	allCorrect := p.pre[0].Correct && p.pre[1].Correct &&
		checkStatefulIntegrity(p.pre[0]) == "" && checkStatefulIntegrity(p.pre[1]) == "" &&
		ocPre0 == "" && ocPre1 == ""
	correctnessReason := ""
	if sf := checkStatefulIntegrity(p.pre[1]); sf != "" {
		correctnessReason = StatefulIntegrityStage + ": " + sf
	} else if ocStage1 != "" {
		correctnessReason = ocPre1
	} else if !p.pre[1].Correct && p.pre[1].CheckStderr != "" {
		correctnessReason = p.pre[1].CheckStderr
	}
	var cold, env [2][]any
	for side := 0; side < 2; side++ {
		cold[side] = make([]any, 0, len(p.runs[side]))
		env[side] = make([]any, 0, len(p.runs[side]))
		for _, r := range p.runs[side] {
			sf := checkStatefulIntegrity(r)
			ocSt, ocRs := r.OutputContractViolation()
			if !r.Correct || sf != "" || ocSt != "" {
				allCorrect = false
				if side == 1 && correctnessReason == "" {
					if sf != "" {
						correctnessReason = StatefulIntegrityStage + ": " + sf
					} else if ocSt != "" {
						correctnessReason = ocRs
					} else if r.ErrorStage == "post_bench_replay" && r.CheckStderr == "" {
						correctnessReason = "post_bench_replay: untimed post-benchmark replay check failed"
					} else if r.CheckStderr != "" {
						correctnessReason = r.CheckStderr
					}
				}
			}
			if !strPtrEq(r.NativeSignature, p.pre[side].NativeSignature) {
				nativeDrifted = true
			}
			cold[side] = append(cold[side], r.ColdProtocol)
			env[side] = append(env[side], r.EnvironmentProtocol)
		}
	}
	pairsUs := make([][]float64, 0, len(p.runs[0]))
	wallPairsUs := make([][]float64, 0, len(p.runs[0]))
	allWallPresent := true
	for i := 0; i < len(p.runs[0]) && i < len(p.runs[1]); i++ {
		if p.runs[0][i].MedianUs != nil && p.runs[1][i].MedianUs != nil {
			pairsUs = append(pairsUs, []float64{*p.runs[0][i].MedianUs, *p.runs[1][i].MedianUs})
			if p.runs[0][i].WallUs != nil && p.runs[1][i].WallUs != nil &&
				!math.IsNaN(*p.runs[0][i].WallUs) && !math.IsInf(*p.runs[0][i].WallUs, 0) && *p.runs[0][i].WallUs > 0 &&
				!math.IsNaN(*p.runs[1][i].WallUs) && !math.IsInf(*p.runs[1][i].WallUs, 0) && *p.runs[1][i].WallUs > 0 {
				wallPairsUs = append(wallPairsUs, []float64{*p.runs[0][i].WallUs, *p.runs[1][i].WallUs})
			} else {
				allWallPresent = false
			}
		}
	}
	out := map[string]any{
		"case":                       p.caseID,
		"mode":                       cfg.Mode,
		"timing_mode":                cfg.TimingMode,
		"evidence_schema":            "kernel-agent-rsi-paired/v1",
		"control_source_sha256":      p.pre[0].SourceSHA256,
		"candidate_source_sha256":    p.pre[1].SourceSHA256,
		"control_cache_dir":          p.pre[0].CacheDir,
		"candidate_cache_dir":        p.pre[1].CacheDir,
		"control_native_signature":   p.pre[0].NativeSignature,
		"candidate_native_signature": p.pre[1].NativeSignature,
		"native_changed_between_preflight_and_timing": nativeDrifted,
		"native_preflight_passed":                     true,
		"correct":                                     allCorrect,
		"schedule":                                    schedule,
		"pairs_us":                                    pairsUs,
		"cold_protocols":                              map[string]any{"control": cold[0], "candidate": cold[1]},
		"environment_protocols":                       map[string]any{"control": env[0], "candidate": env[1]},
	}
	if allWallPresent && len(wallPairsUs) == len(pairsUs) && len(wallPairsUs) > 0 {
		out["wall_pairs_us"] = wallPairsUs
	}
	if correctnessReason != "" {
		out["correctness_reason"] = correctnessReason
	}
	return out
}

// buildRows refreshes the verdict rows from all runs measured so far.
func (s *screenRun) buildRows() {
	s.rows = make([]map[string]any, 0, len(s.paired))
	for _, p := range s.paired {
		// A case that got fewer top-ups than others used a prefix of the common schedule.
		s.rows = append(s.rows, p.row(&s.cfg, s.schedule[:min(len(s.schedule), 2*len(p.runs[0]))]))
	}
}

func (s *screenRun) pairedResidentMultiCase() error {
	cfg, rep := &s.cfg, &s.rep
	sources := s.sources()
	var pre [2]map[int]adapter.MeasureResult
	for side := 0; side < 2; side++ {
		rep.AdapterCalls++
		mres, err := cfg.T1Resident.MeasureMulti(adapter.MultiMeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  sources[side],
			Cases:       cfg.Cases,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed,
			Samples:     2,
			TimingMode:  cfg.TimingMode,
			FlushBytes:  cfg.FlushBytes,
			Monitor:     cfg.Monitor,
			CacheRoot:   s.cacheRoot,
		})
		if err != nil {
			// Seamless fallback to fresh-process isolated T2 if resident worker fails or lacks MeasureMulti:
			// close T1Resident first so its cached GPU tensors are freed before subprocess T2 starts.
			_ = cfg.T1Resident.Close()
			s.paired, s.residentT2 = nil, false
			if cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1 {
				return s.pairedMultiCase()
			}
			return s.pairedPerCase()
		}
		if side == 0 {
			for i := 0; err == nil && i < len(cfg.Cases); i++ {
				err = controlFault(cfg.Cases[i], mres[cfg.Cases[i]])
			}
			if err != nil {
				return s.controlCall(err)
			}
		}
		pre[side] = mres
	}
	for _, caseID := range cfg.Cases {
		s.paired = append(s.paired, &pairedCase{
			caseID: caseID,
			pre:    [2]adapter.MeasureResult{pre[0][caseID], pre[1][caseID]},
		})
	}
	return s.timeResidentMultiCase(s.schedule, cfg.Cases)
}

func (s *screenRun) timeResidentMultiCase(schedule []int, targetCases []int) error {
	cfg := &s.cfg
	if len(targetCases) == 0 {
		return nil
	}
	want := make(map[int]bool, len(targetCases))
	for _, cid := range targetCases {
		want[cid] = true
	}
	sources := s.sources()
	for _, side := range schedule {
		s.rep.AdapterCalls++
		mres, err := cfg.T1Resident.MeasureMulti(adapter.MultiMeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  sources[side],
			Cases:       targetCases,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed,
			Samples:     cfg.PairedSamples,
			TimingMode:  cfg.TimingMode,
			FlushBytes:  cfg.FlushBytes,
			Monitor:     cfg.Monitor,
			CacheRoot:   s.cacheRoot,
		})
		if side == 0 {
			err = s.controlCall(err)
			for i := 0; err == nil && i < len(targetCases); i++ {
				err = controlFault(targetCases[i], mres[targetCases[i]])
			}
		}
		if err != nil {
			return err
		}
		for _, p := range s.paired {
			if want[p.caseID] {
				p.runs[side] = append(p.runs[side], mres[p.caseID])
			}
		}
	}
	return nil
}

func (s *screenRun) pairedMultiCase() error {
	cfg, rep := &s.cfg, &s.rep
	sources := s.sources()
	var pre [2]map[int]adapter.MeasureResult
	for side := 0; side < 2; side++ {
		rep.AdapterCalls++
		mres, err := cfg.Adapter.PreflightMulti(adapter.MultiMeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  sources[side],
			Cases:       cfg.Cases,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed,
			CacheRoot:   s.cacheRoot,
		})
		if side == 0 {
			err = s.controlCall(err)
			for i := 0; err == nil && i < len(cfg.Cases); i++ {
				err = controlFault(cfg.Cases[i], mres[cfg.Cases[i]])
			}
		}
		if err != nil {
			return err
		}
		pre[side] = mres
	}
	for _, caseID := range cfg.Cases {
		s.paired = append(s.paired, &pairedCase{
			caseID: caseID,
			pre:    [2]adapter.MeasureResult{pre[0][caseID], pre[1][caseID]},
		})
	}
	return s.timeMultiCase(s.schedule, cfg.Cases)
}

// timeMultiCase runs one fresh process per schedule slot, covering targetCases.
func (s *screenRun) timeMultiCase(schedule []int, targetCases []int) error {
	cfg := &s.cfg
	if len(targetCases) == 0 {
		return nil
	}
	want := make(map[int]bool, len(targetCases))
	for _, cid := range targetCases {
		want[cid] = true
	}
	sources := s.sources()
	for _, side := range schedule {
		s.rep.AdapterCalls++
		mres, err := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  sources[side],
			Cases:       targetCases,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed,
			Samples:     cfg.PairedSamples,
			TimingMode:  cfg.TimingMode,
			FlushBytes:  cfg.FlushBytes,
			Monitor:     cfg.Monitor,
			CacheRoot:   s.cacheRoot,
		})
		if side == 0 {
			err = s.controlCall(err)
			for i := 0; err == nil && i < len(targetCases); i++ {
				err = controlFault(targetCases[i], mres[targetCases[i]])
			}
		}
		if err != nil {
			return err
		}
		for _, p := range s.paired {
			if want[p.caseID] {
				p.runs[side] = append(p.runs[side], mres[p.caseID])
			}
		}
	}
	return nil
}

func (s *screenRun) pairedPerCase() error {
	cfg, rep := &s.cfg, &s.rep
	sources := s.sources()
	for _, caseID := range cfg.Cases {
		p := &pairedCase{caseID: caseID}
		for side := 0; side < 2; side++ {
			rep.AdapterCalls++
			r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
				Ctx:         cfg.Ctx,
				DeviceIndex: cfg.DeviceIndex,
				SourcePath:  sources[side],
				Case:        caseID,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed + caseID,
				CacheRoot:   s.cacheRoot,
			})
			if side == 0 {
				if err = s.controlCall(err); err == nil {
					err = controlFault(caseID, r)
				}
			}
			if err != nil {
				return err
			}
			p.pre[side] = r
		}
		if err := s.timeCase(p, s.schedule); err != nil {
			return err
		}
		s.paired = append(s.paired, p)
	}
	return nil
}

// timeCase runs one fresh process per schedule slot for a single case.
func (s *screenRun) timeCase(p *pairedCase, schedule []int) error {
	cfg := &s.cfg
	sources := s.sources()
	for _, side := range schedule {
		s.rep.AdapterCalls++
		r, err := cfg.Adapter.Measure(adapter.MeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  sources[side],
			Case:        p.caseID,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed + p.caseID,
			Samples:     cfg.PairedSamples,
			TimingMode:  cfg.TimingMode,
			FlushBytes:  cfg.FlushBytes,
			Monitor:     cfg.Monitor,
			CacheRoot:   s.cacheRoot,
		})
		if side == 0 {
			if err = s.controlCall(err); err == nil {
				err = controlFault(p.caseID, r)
			}
		}
		if err != nil {
			return err
		}
		p.runs[side] = append(p.runs[side], r)
	}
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
