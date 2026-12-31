package funnel

import (
	"fmt"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// t1Loop is the state carried between cases of one T1 pass.
type t1Loop struct {
	pairs            [][2]*float64
	ctrlCompileLog   string
	allSameNativeSig bool
	lastIdenticalSig string
}

func (s *screenRun) ensureT1Transport() *adapter.Transport {
	if s.t1Trans == nil {
		s.t1Trans = adapter.NewTransport(s.cfg.Adapter, s.cfg.T1Resident, s.cfg.T1Resident != nil)
	}
	return s.t1Trans
}

// screenT1 is the fast screen: baseline memoization, multi-case batching and UQ early stop.
func (s *screenRun) screenT1() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes := s.ctrlBytes, s.candBytes
	cache := s.cache
	tr := s.ensureT1Transport()
	var t *t1Loop
	for attempt := range 2 {
		startedResident := tr.ResidentActive()
		t = &t1Loop{
			allSameNativeSig: !cfg.DisableIdenticalBinaryShortCircuit && len(cfg.Cases) > 0,
		}
		useT1Multi := tr.SupportsBatch(len(cfg.Cases))
		chunkSize := len(cfg.Cases)
		if useT1Multi && cfg.EarlyStopLambda != nil && len(cfg.Cases) > 8 {
			chunkSize = max(4, cfg.EarlyStopKMin)
		}
		if chunkSize <= 0 {
			chunkSize = 1
		}

		restarted := false
		for startIdx := 0; startIdx < len(cfg.Cases) && !s.t1Rejected; startIdx += chunkSize {
			endIdx := min(startIdx+chunkSize, len(cfg.Cases))
			chunk := cfg.Cases[startIdx:endIdx]

			ctrlBatch, candBatch, err := s.t1Batches(tr, chunk, useT1Multi)
			if err != nil {
				return false, err
			}
			if attempt == 0 && startedResident && !tr.ResidentActive() {
				restarted = true
				break
			}

			for _, caseID := range chunk {
				if err := s.t1Case(t, caseID, ctrlBatch, candBatch); err != nil {
					return false, err
				}
				if attempt == 0 && startedResident && !tr.ResidentActive() {
					restarted = true
					break
				}
				if s.t1Rejected {
					break
				}
			}
			if restarted {
				break
			}
		}
		if restarted {
			rep.T1Summary = nil
			rep.T1StoppedAt = nil
			rep.T1FailedCase = nil
			rep.ErrorStage = ""
			rep.DiagnosticTrace = ""
			rep.PromotionStats.T1Incorrect = 0
			rep.PromotionStats.T1EarlyStopped = 0
			s.t1Rejected = false
			s.t1RejectReason = ""
			s.candSigs = nil
			continue
		}
		break
	}

	if err := cache.Save(); err != nil {
		return false, err
	}

	if t.allSameNativeSig && !s.t1Rejected && len(rep.T1Summary) == len(cfg.Cases) {
		sig := t.lastIdenticalSig
		if len(sig) > 12 {
			sig = sig[:12]
		}
		rep.StageReached = "PREFLIGHT"
		rep.ErrorStage = "identical_binary"
		rep.Reason = fmt.Sprintf("candidate source differs but compiles to the same native binary as control (sig %s) on all %d case(s); T2 timing skipped", sig, len(cfg.Cases))
		rep.DiagnosticTrace = "identical native binary: the edit did not change generated code (comment, dead code, or a no-op parameter). Change the kernel's actual instructions."
		recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
		return true, nil
	}
	return false, nil
}

func (s *screenRun) measureT1(req adapter.MeasureRequest) (adapter.MeasureResult, error) {
	return s.ensureT1Transport().MeasureOne(req)
}

func (s *screenRun) batchReq(source string, cases []int, samples int) adapter.MultiMeasureRequest {
	cfg := &s.cfg
	return adapter.MultiMeasureRequest{
		Ctx:         cfg.Ctx,
		SourcePath:  source,
		Cases:       cases,
		Mode:        cfg.Mode,
		Seed:        cfg.Seed,
		Samples:     samples,
		TimingMode:  cfg.TimingMode,
		FlushBytes:  cfg.FlushBytes,
		Monitor:     cfg.Monitor,
		DeviceIndex: cfg.DeviceIndex,
		CacheRoot:   s.cacheRoot,
	}
}

// t1Batches measures one chunk in a single adapter call per side via the unified Transport.
// A case missing from the returned map is measured on its own by t1Case.
func (s *screenRun) t1Batches(tr *adapter.Transport, chunk []int, useT1Multi bool) (ctrlBatch, candBatch map[int]adapter.MeasureResult, err error) {
	cfg, rep := &s.cfg, &s.rep
	if !useT1Multi || len(chunk) <= 1 {
		return nil, nil, nil
	}
	envFP := s.t1EnvFP()
	var uncachedCtrl []int
	for _, cid := range chunk {
		key := CacheKey(s.ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, envFP)
		if _, ok := s.cache.Entries[key]; !ok {
			uncachedCtrl = append(uncachedCtrl, cid)
		}
	}
	if len(uncachedCtrl) > 0 {
		wasRes := tr.ResidentActive()
		mres, calls, batches, merr := tr.TryBatchMeasure(s.batchReq(cfg.ControlPath, uncachedCtrl, cfg.ScreenSamples))
		if merr != nil {
			return nil, nil, s.controlCall(merr)
		}
		if wasRes && !tr.ResidentActive() {
			return nil, nil, nil
		}
		ctrlBatch = mres
		rep.AdapterCalls += calls
		rep.PromotionStats.T1MultiBatches += batches
	}
	wasRes := tr.ResidentActive()
	mres, calls, batches, merr := tr.TryBatchMeasure(s.batchReq(cfg.CandidatePath, chunk, cfg.ScreenSamples))
	if merr != nil {
		return nil, nil, merr
	}
	if wasRes && !tr.ResidentActive() {
		return nil, nil, nil
	}
	candBatch = mres
	rep.AdapterCalls += calls
	rep.PromotionStats.T1MultiBatches += batches
	return ctrlBatch, candBatch, nil
}
