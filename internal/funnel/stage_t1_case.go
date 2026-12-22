package funnel

import (
	"fmt"
	"math"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// t1Baseline is the control side of one T1 case.
type t1Baseline struct {
	us        float64
	nativeSig *string
	hit       bool
}

func (s *screenRun) t1Case(t *t1Loop, caseID int, ctrlBatch, candBatch map[int]adapter.MeasureResult) (bool, error) {
	ctrl, done, err := s.t1Control(t, caseID, ctrlBatch)
	if done || err != nil {
		return done, err
	}
	candRes, err := s.t1Candidate(caseID, candBatch)
	if err != nil {
		return false, err
	}
	s.t1Diagnose(candRes, t.ctrlCompileLog)
	s.t1CheckCandidate(caseID, candRes)
	if s.t1Rejected {
		return false, nil
	}
	if candRes.MedianUs == nil || *candRes.MedianUs <= 0 {
		return false, fmt.Errorf("T1 candidate returned invalid median_us for case=%d", caseID)
	}
	candUs := *candRes.MedianUs
	return false, s.t1Record(t, caseID, ctrl, candRes, candUs)
}

func (s *screenRun) t1Control(t *t1Loop, caseID int, ctrlBatch map[int]adapter.MeasureResult) (b t1Baseline, done bool, err error) {
	cfg, rep := &s.cfg, &s.rep
	cache, ctrlSHA, envFP, cacheRoot := s.cache, s.ctrlSHA, s.envFP, s.cacheRoot
	ctrlBytes, candBytes := s.ctrlBytes, s.candBytes
	key := CacheKey(ctrlSHA, caseID, cfg.Mode, cfg.Seed+caseID, cfg.TimingMode, cfg.FlushBytes, envFP)
	if ent, ok := cache.Entries[key]; ok {
		b.us = ent.MedianUs
		b.nativeSig = ent.NativeSignature
		b.hit = true
		rep.PromotionStats.CacheHits++
	} else {
		rep.PromotionStats.CacheMisses++
		var res adapter.MeasureResult
		if br, ok := ctrlBatch[caseID]; ok {
			res = br
		} else {
			rep.AdapterCalls++
			var rerr error
			res, rerr = s.measureT1(adapter.MeasureRequest{
				SourcePath:  cfg.ControlPath,
				Case:        caseID,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed + caseID,
				Samples:     cfg.ScreenSamples,
				TimingMode:  cfg.TimingMode,
				FlushBytes:  cfg.FlushBytes,
				Monitor:     cfg.Monitor,
				DeviceIndex: cfg.DeviceIndex,
				CacheRoot:   cacheRoot,
			})
			if rerr != nil {
				return b, false, rerr
			}
		}
		if res.PtxasRaw != "" {
			t.ctrlCompileLog = res.PtxasRaw
		} else if res.CompileStderr != "" {
			t.ctrlCompileLog = res.CompileStderr
		}
		if res.CompileOK != nil && !*res.CompileOK {
			rep.StageReached = "T1"
			rep.ErrorStage = "compile"
			rep.DiagnosticTrace = res.CompileStderr
			rep.Reason = fmt.Sprintf("T1 control compile failed on case=%d", caseID)
			if res.PtxasRaw != "" {
				if pr, perr := cfg.Verifier.ParsePtxas(res.PtxasRaw); perr == nil {
					rep.PtxasReport = &pr
				}
			}
			recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
			return b, true, nil
		}
		if res.MedianUs == nil || *res.MedianUs <= 0 {
			return b, false, fmt.Errorf("T1 control returned invalid median_us for case=%d", caseID)
		}
		b.us = *res.MedianUs
		b.nativeSig = res.NativeSignature
		cache.Entries[key] = BaselineEntry{
			MedianUs:        b.us,
			NativeSignature: res.NativeSignature,
			Correct:         res.Correct,
			Timestamp:       time.Now().UTC().Format(time.RFC3339),
		}
	}
	return b, false, nil
}

func (s *screenRun) t1Candidate(caseID int, candBatch map[int]adapter.MeasureResult) (adapter.MeasureResult, error) {
	cfg, rep := &s.cfg, &s.rep
	cacheRoot := s.cacheRoot
	var candRes adapter.MeasureResult
	if br, ok := candBatch[caseID]; ok {
		candRes = br
	} else {
		rep.AdapterCalls++
		var rerr error
		candRes, rerr = s.measureT1(adapter.MeasureRequest{
			SourcePath:  cfg.CandidatePath,
			Case:        caseID,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed + caseID,
			Samples:     cfg.ScreenSamples,
			TimingMode:  cfg.TimingMode,
			FlushBytes:  cfg.FlushBytes,
			Monitor:     cfg.Monitor,
			DeviceIndex: cfg.DeviceIndex,
			CacheRoot:   cacheRoot,
		})
		if rerr != nil {
			return candRes, rerr
		}
	}
	return candRes, nil
}

func (s *screenRun) t1Diagnose(candRes adapter.MeasureResult, ctrlLog string) {
	cfg, rep := &s.cfg, &s.rep
	if candRes.PtxasRaw != "" {
		if pr, perr := cfg.Verifier.ParsePtxas(candRes.PtxasRaw); perr == nil {
			rep.PtxasReport = &pr
		}
	}
	candCompileLog := candRes.PtxasRaw
	if candCompileLog == "" {
		candCompileLog = candRes.CompileStderr
	}
	if candCompileLog != "" {
		if cd, derr := cfg.Verifier.ParseCompilerDiag(candCompileLog, 8); derr == nil {
			rep.CompilerDiag = &cd
		}
		if ctrlLog != "" {
			if rd, rerr := cfg.Verifier.DiffCompilerResources(ctrlLog, candCompileLog, cfg.ArchSpec, nil, nil); rerr == nil {
				rep.ResourceDiff = &rd
			}
		}
	}
}

// t1CheckCandidate applies the compile, sanitizer, correctness and oracle rejections in order.
func (s *screenRun) t1CheckCandidate(caseID int, candRes adapter.MeasureResult) {
	cfg, rep := &s.cfg, &s.rep
	if candRes.CompileOK != nil && !*candRes.CompileOK {
		s.t1Rejected = true
		rep.ErrorStage = "compile"
		rep.DiagnosticTrace = candRes.CompileStderr
		rep.PromotionStats.T1Incorrect = 1
		s.t1RejectReason = fmt.Sprintf("T1 compile failed on case=%d", caseID)
		return
	}
	if candRes.SanitizerPassed != nil && !*candRes.SanitizerPassed {
		s.t1Rejected = true
		rep.ErrorStage = "sanitizer"
		rep.DiagnosticTrace = candRes.SanitizerStderr
		rep.PromotionStats.T1Incorrect = 1
		s.t1RejectReason = fmt.Sprintf("T1 sanitizer failed on case=%d", caseID)
		return
	}
	if !candRes.Correct {
		s.t1Rejected = true
		rep.ErrorStage = "check"
		rep.DiagnosticTrace = candRes.CheckStderr
		if candRes.CheckStderr != "" {
			var warpPtr *uint64
			if cfg.ArchSpec != nil && cfg.ArchSpec.WarpSize != nil && *cfg.ArchSpec.WarpSize > 0 {
				w := *cfg.ArchSpec.WarpSize
				warpPtr = &w
			}
			if nd, nerr := cfg.Verifier.DiagnoseNumerical(verify.NumericalDiagRequest{
				CheckStderr:    candRes.CheckStderr,
				TargetWarpSize: warpPtr,
			}); nerr == nil {
				rep.NumericalDiag = &nd
			}
		}
		rep.PromotionStats.T1Incorrect = 1
		s.t1RejectReason = fmt.Sprintf("T1 correctness failed on case=%d", caseID)
		return
	}
	if candRes.OracleOutPath != "" && cfg.Verifier != nil {
		oa, oerr := AuditOracleSample(cfg.Verifier, candRes.OracleOutPath, cfg.OracleConfig)
		if oerr != nil {
			oa = OracleAuditResult{Reasons: []string{"oracle sample unreadable: " + oerr.Error()}}
		}
		if rep.OracleAudits == nil {
			rep.OracleAudits = map[int]OracleAuditResult{}
		}
		rep.OracleAudits[caseID] = oa
		if !oa.Passed {
			s.t1Rejected = true
			rep.ErrorStage = "oracle"
			rep.DiagnosticTrace = joinReasons(oa.Reasons)
			rep.PromotionStats.T1Incorrect = 1
			s.t1RejectReason = fmt.Sprintf("T1 framework oracle rejected case=%d: %s", caseID, joinReasons(oa.Reasons))
			return
		}
	}
}

func (s *screenRun) t1Record(t *t1Loop, caseID int, ctrl t1Baseline, candRes adapter.MeasureResult, candUs float64) error {
	cfg, rep := &s.cfg, &s.rep
	if t.allSameNativeSig {
		if candRes.SourceSHA256 == s.ctrlSHA || ctrl.nativeSig == nil || candRes.NativeSignature == nil || *ctrl.nativeSig == "" || *ctrl.nativeSig != *candRes.NativeSignature {
			t.allSameNativeSig = false
		} else {
			t.lastIdenticalSig = *ctrl.nativeSig
		}
	}
	logSp := math.Log(ctrl.us / candUs)
	rep.T1Summary = append(rep.T1Summary, T1CaseResult{
		Case:         caseID,
		ControlUs:    ctrl.us,
		CandidateUs:  candUs,
		ControlCache: ctrl.hit,
		Correct:      candRes.Correct,
		LogSpeedup:   logSp,
	})

	zero := 0.0
	t.pairs = append(t.pairs, [2]*float64{&logSp, &zero})
	if cfg.EarlyStopLambda != nil {
		es, err := cfg.Verifier.EarlyStop(cfg.EarlyStopLambda, cfg.EarlyStopKMin, cfg.EarlyStopDelta, "t", nil, t.pairs)
		if err != nil {
			return err
		}
		if es.Stopped {
			s.t1Rejected = true
			rep.T1StoppedAt = es.StopAt
			rep.PromotionStats.T1EarlyStopped = 1
			s.t1RejectReason = fmt.Sprintf("T1 early-stopped at shape %d", *es.StopAt)
		}
	}
	return nil
}
