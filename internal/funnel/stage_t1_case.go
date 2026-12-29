package funnel

import (
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// t1Baseline is the control side of one T1 case.
type t1Baseline struct {
	us            float64
	nativeSig     *string
	hotPathAllocs int
	hit           bool
}

func (s *screenRun) t1Case(t *t1Loop, caseID int, ctrlBatch, candBatch map[int]adapter.MeasureResult) (bool, error) {
	ctrl, err := s.t1Control(t, caseID, ctrlBatch)
	if err != nil {
		return false, err
	}
	candRes, err := s.t1Candidate(caseID, candBatch)
	if err != nil {
		return false, err
	}
	s.t1Diagnose(candRes, t.ctrlCompileLog)
	s.t1CheckCandidate(caseID, candRes, ctrl.hotPathAllocs)
	if s.t1Rejected {
		return false, nil
	}
	if candRes.MedianUs == nil || *candRes.MedianUs <= 0 {
		return false, fmt.Errorf("T1 candidate returned invalid median_us for case=%d", caseID)
	}
	candUs := *candRes.MedianUs
	return false, s.t1Record(t, caseID, ctrl, candRes, candUs)
}

func (s *screenRun) t1Control(t *t1Loop, caseID int, ctrlBatch map[int]adapter.MeasureResult) (b t1Baseline, err error) {
	cfg, rep := &s.cfg, &s.rep
	cache, ctrlSHA, envFP, cacheRoot := s.cache, s.ctrlSHA, s.envFP, s.cacheRoot
	key := CacheKey(ctrlSHA, caseID, cfg.Mode, cfg.Seed+caseID, cfg.TimingMode, cfg.FlushBytes, envFP)
	if ent, ok := cache.Entries[key]; ok {
		b.us = ent.MedianUs
		b.nativeSig = ent.NativeSignature
		if ent.HotPathAllocs != nil && *ent.HotPathAllocs > 0 {
			b.hotPathAllocs = *ent.HotPathAllocs
		}
		b.hit = true
		if t.ctrlCompileLog == "" && ent.CompileLog != "" {
			t.ctrlCompileLog = ent.CompileLog
		}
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
				Ctx:         cfg.Ctx,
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
				return b, s.controlCall(rerr)
			}
		}
		if res.PtxasRaw != "" {
			t.ctrlCompileLog = res.PtxasRaw
		} else if res.CompileStderr != "" {
			t.ctrlCompileLog = res.CompileStderr
		}
		if err := controlFault(caseID, res); err != nil {
			return b, err // before the cache write: a broken control is no baseline
		}
		if res.MedianUs == nil || *res.MedianUs <= 0 {
			return b, fmt.Errorf("%w: T1 control returned invalid median_us for case=%d", adapter.ErrInfra, caseID)
		}
		b.us = *res.MedianUs
		b.nativeSig = res.NativeSignature
		if res.HotPathAllocs != nil && *res.HotPathAllocs > 0 {
			b.hotPathAllocs = *res.HotPathAllocs
		}
		if res.Correct {
			cache.Entries[key] = BaselineEntry{
				MedianUs:        b.us,
				NativeSignature: res.NativeSignature,
				CompileLog:      t.ctrlCompileLog,
				HotPathAllocs:   res.HotPathAllocs,
				Correct:         res.Correct,
				Timestamp:       time.Now().UTC().Format(time.RFC3339),
			}
		}
	}
	return b, nil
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
			Ctx:         cfg.Ctx,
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
	if candRes.NRegs != nil {
		if rep.NRegs == nil || *candRes.NRegs > *rep.NRegs {
			v := *candRes.NRegs
			rep.NRegs = &v
		}
	}
	if candRes.NSpills != nil {
		if rep.NSpills == nil || *candRes.NSpills > *rep.NSpills {
			v := *candRes.NSpills
			rep.NSpills = &v
		}
	}
	if candRes.SharedBytes != nil {
		if rep.SharedBytes == nil || *candRes.SharedBytes > *rep.SharedBytes {
			v := *candRes.SharedBytes
			rep.SharedBytes = &v
		}
	}
	if cliff := FormatOccupancyCliff(cfg.ArchSpec, rep.NRegs, rep.SharedBytes, rep.NSpills); cliff != "" {
		rep.OccupancyCliff = cliff
	}
	if candRes.CornerChecksPassed != nil {
		if rep.CornerChecksPassed == nil {
			v := *candRes.CornerChecksPassed
			rep.CornerChecksPassed = &v
		} else if !*candRes.CornerChecksPassed {
			v := false
			rep.CornerChecksPassed = &v
		}
	}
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
			tpb := InferThreadsPerBlock(string(s.candBytes), candCompileLog, cfg.ArchSpec, cfg.ISAGate.ThreadsPerBlock)
			if rd, rerr := cfg.Verifier.DiffCompilerResources(ctrlLog, candCompileLog, cfg.ArchSpec, tpb, nil); rerr == nil {
				rep.ResourceDiff = &rd
			}
		}
	}
}

// t1CheckCandidate applies the compile, sanitizer, correctness and oracle rejections in order.
func (s *screenRun) t1CheckCandidate(caseID int, candRes adapter.MeasureResult, ctrlHotPathAllocs ...int) {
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
		reason := fmt.Sprintf("T1 sanitizer failed on case=%d", caseID)
		sr, summary := SummarizeSanitizer(cfg.Verifier, candRes.SanitizerStderr)
		rep.SanitizerReport = sr
		if summary != "" {
			reason += ": " + summary
			if len(rep.DiagnosticTrace) > 400 && !strings.Contains(rep.DiagnosticTrace[:400], summary) {
				rep.DiagnosticTrace = summary + "\n" + rep.DiagnosticTrace
			}
		}
		s.t1RejectReason = reason
		return
	}
	allocLimit := 0
	if len(ctrlHotPathAllocs) > 0 && ctrlHotPathAllocs[0] > 0 {
		allocLimit = ctrlHotPathAllocs[0]
	}
	if candRes.HotPathAllocs != nil && *candRes.HotPathAllocs > allocLimit {
		s.t1Rejected = true
		rep.ErrorStage = "check"
		rep.T1FailedCase = &caseID
		msg := fmt.Sprintf("Graph-unsafe hot path: allocated %d device buffer(s) per forward call; preallocate workspaces outside hot call", *candRes.HotPathAllocs)
		rep.DiagnosticTrace = msg
		rep.PromotionStats.T1Incorrect = 1
		s.t1RejectReason = fmt.Sprintf("T1 graph-safe allocation check failed on case=%d: %s", caseID, msg)
		return
	}
	if candRes.CornerChecksPassed != nil && !*candRes.CornerChecksPassed {
		s.t1Rejected = true
		rep.ErrorStage = "corner_check"
		rep.T1FailedCase = &caseID
		diag := candRes.CornerError
		if diag == "" {
			diag = candRes.CheckStderr
		}
		rep.DiagnosticTrace = diag
		rep.PromotionStats.T1Incorrect = 1
		s.t1RejectReason = fmt.Sprintf("T1 parameter corner check failed on case=%d: %s", caseID, diag)
		return
	}
	if sfDiag := checkStatefulIntegrity(candRes); sfDiag != "" {
		s.t1Rejected = true
		rep.ErrorStage = StatefulIntegrityStage
		rep.T1FailedCase = &caseID
		rep.DiagnosticTrace = sfDiag
		rep.PromotionStats.T1Incorrect = 1
		s.t1RejectReason = fmt.Sprintf("T1 stateful integrity check failed on case=%d: %s", caseID, sfDiag)
		return
	}
	if ocStage, ocDiag := candRes.OutputContractViolation(); ocStage != "" {
		s.t1Rejected = true
		rep.ErrorStage = ocStage
		rep.T1FailedCase = &caseID
		if candRes.CheckStderr != "" {
			ocDiag = candRes.CheckStderr
		}
		rep.DiagnosticTrace = ocDiag
		rep.PromotionStats.T1Incorrect = 1
		s.t1RejectReason = fmt.Sprintf("T1 %s check failed on case=%d: %s", ocStage, caseID, ocDiag)
		return
	}
	if !candRes.Correct {
		s.t1Rejected = true
		stage := "check"
		switch candRes.ErrorStage {
		case "post_bench_replay", "corner_check", "storage_overlap", "output_layout", "dtype_mismatch", "candidate_oom", "graph_capture":
			stage = candRes.ErrorStage
		}
		rep.ErrorStage = stage
		rep.T1FailedCase = &caseID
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
		if stage == "post_bench_replay" {
			s.t1RejectReason = fmt.Sprintf("T1 post_bench_replay correctness failed on case=%d: %s", caseID, candRes.CheckStderr)
		} else {
			s.t1RejectReason = fmt.Sprintf("T1 correctness failed on case=%d", caseID)
		}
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
	if candRes.NativeSignature != nil {
		if s.candSigs == nil {
			s.candSigs = map[int]string{}
		}
		s.candSigs[caseID] = *candRes.NativeSignature
	}
	if t.allSameNativeSig {
		if candRes.SourceSHA256 == s.ctrlSHA || ctrl.nativeSig == nil || candRes.NativeSignature == nil || *ctrl.nativeSig == "" || *ctrl.nativeSig != *candRes.NativeSignature {
			t.allSameNativeSig = false
		} else {
			t.lastIdenticalSig = *ctrl.nativeSig
		}
	}
	if ctrl.us <= 0 || candUs <= 0 || math.IsNaN(ctrl.us) || math.IsNaN(candUs) {
		return fmt.Errorf("invalid T1 latency pair for case=%d (ctrl=%v cand=%v)", caseID, ctrl.us, candUs)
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

// SummarizeSanitizer parses sanitizer output into a report and one line with the hazard categories and the
// first finding. Both are empty when there is no output or no verifier.
func SummarizeSanitizer(v *verify.Client, stderr string) (*verify.SanitizerReport, string) {
	if v == nil || strings.TrimSpace(stderr) == "" {
		return nil, ""
	}
	sr, err := v.ParseSanitizer(stderr)
	if err != nil {
		return nil, ""
	}
	var parts []string
	if len(sr.HazardCategories) > 0 {
		parts = append(parts, "categories=["+strings.Join(sr.HazardCategories, ",")+"]")
	}
	if len(sr.Excerpts) > 0 {
		parts = append(parts, "excerpt="+sr.Excerpts[0])
	}
	return &sr, strings.Join(parts, " ")
}
