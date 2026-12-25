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

// screenT1 is the fast screen: baseline memoization, multi-case batching and UQ early stop.
func (s *screenRun) screenT1() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes := s.ctrlBytes, s.candBytes
	cache := s.cache
	t := &t1Loop{
		allSameNativeSig: !cfg.DisableIdenticalBinaryShortCircuit && cfg.T1Resident != nil && len(cfg.Cases) > 0,
	}

	// Build case chunks for T1 multi-case batching when supported by the adapter.
	useT1Multi := len(cfg.Cases) > 1 && (cfg.Adapter.SupportsMultiCase || cfg.T1Resident != nil)
	chunkSize := len(cfg.Cases)
	if useT1Multi && cfg.EarlyStopLambda != nil && len(cfg.Cases) > 8 {
		chunkSize = cfg.EarlyStopKMin
		if chunkSize < 4 {
			chunkSize = 4
		}
	}
	if chunkSize <= 0 {
		chunkSize = 1
	}

	for startIdx := 0; startIdx < len(cfg.Cases) && !s.t1Rejected; startIdx += chunkSize {
		endIdx := startIdx + chunkSize
		if endIdx > len(cfg.Cases) {
			endIdx = len(cfg.Cases)
		}
		chunk := cfg.Cases[startIdx:endIdx]

		ctrlBatch, candBatch, err := s.t1Batches(chunk, useT1Multi)
		if err != nil {
			return false, err
		}

		for _, caseID := range chunk {
			if done, err := s.t1Case(t, caseID, ctrlBatch, candBatch); done || err != nil {
				return done, err
			}
			if s.t1Rejected {
				break
			}
		}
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
	cfg := &s.cfg

	if cfg.T1Resident != nil {
		r, rerr := cfg.T1Resident.Measure(req)
		if rerr == nil || cfg.Ctx.Err() != nil {
			return r, rerr
		}
		// Graceful fallback to isolated Runner if resident worker crashes or errors:
		// close T1Resident first so its cached GPU tensors & allocator blocks are freed.
		_ = cfg.T1Resident.Close()
	}
	return cfg.Adapter.Measure(req)
}

// t1Batches measures one chunk in a single adapter call per side when supported.
// A case missing from the returned map is measured on its own by the caller.
func (s *screenRun) t1Batches(chunk []int, useT1Multi bool) (ctrlBatch, candBatch map[int]adapter.MeasureResult, err error) {
	cfg, rep := &s.cfg, &s.rep
	cache, ctrlSHA, envFP, cacheRoot := s.cache, s.ctrlSHA, s.envFP, s.cacheRoot
	if useT1Multi && len(chunk) > 1 {
		var uncachedCtrl []int
		for _, cid := range chunk {
			key := CacheKey(ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, envFP)
			if _, ok := cache.Entries[key]; !ok {
				uncachedCtrl = append(uncachedCtrl, cid)
			}
		}
		if len(uncachedCtrl) > 0 {
			if cfg.T1Resident != nil {
				if mres, merr := cfg.T1Resident.MeasureMulti(adapter.MultiMeasureRequest{
					Ctx:         cfg.Ctx,
					SourcePath:  cfg.ControlPath,
					Cases:       uncachedCtrl,
					Mode:        cfg.Mode,
					Seed:        cfg.Seed,
					Samples:     cfg.ScreenSamples,
					TimingMode:  cfg.TimingMode,
					FlushBytes:  cfg.FlushBytes,
					Monitor:     cfg.Monitor,
					DeviceIndex: cfg.DeviceIndex,
					CacheRoot:   cacheRoot,
				}); merr == nil {
					ctrlBatch = mres
					rep.AdapterCalls++
					rep.PromotionStats.T1MultiBatches++
				} else {
					_ = cfg.T1Resident.Close()
				}
			} else if cfg.Adapter.SupportsMultiCase {
				mres, merr := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
					Ctx:         cfg.Ctx,
					SourcePath:  cfg.ControlPath,
					Cases:       uncachedCtrl,
					Mode:        cfg.Mode,
					Seed:        cfg.Seed,
					Samples:     cfg.ScreenSamples,
					TimingMode:  cfg.TimingMode,
					FlushBytes:  cfg.FlushBytes,
					Monitor:     cfg.Monitor,
					DeviceIndex: cfg.DeviceIndex,
					CacheRoot:   cacheRoot,
				})
				if merr != nil {
					return nil, nil, s.controlCall(merr)
				}
				ctrlBatch = mres
				rep.AdapterCalls++
				rep.PromotionStats.T1MultiBatches++
			}
		}
		// Only run candidate batch if control cases succeeded or were cached.
		if cfg.T1Resident != nil {
			if mres, merr := cfg.T1Resident.MeasureMulti(adapter.MultiMeasureRequest{
				Ctx:         cfg.Ctx,
				SourcePath:  cfg.CandidatePath,
				Cases:       chunk,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed,
				Samples:     cfg.ScreenSamples,
				TimingMode:  cfg.TimingMode,
				FlushBytes:  cfg.FlushBytes,
				Monitor:     cfg.Monitor,
				DeviceIndex: cfg.DeviceIndex,
				CacheRoot:   cacheRoot,
			}); merr == nil {
				candBatch = mres
				rep.AdapterCalls++
				rep.PromotionStats.T1MultiBatches++
			} else {
				_ = cfg.T1Resident.Close()
			}
		} else if cfg.Adapter.SupportsMultiCase {
			mres, merr := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
				Ctx:         cfg.Ctx,
				SourcePath:  cfg.CandidatePath,
				Cases:       chunk,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed,
				Samples:     cfg.ScreenSamples,
				TimingMode:  cfg.TimingMode,
				FlushBytes:  cfg.FlushBytes,
				Monitor:     cfg.Monitor,
				DeviceIndex: cfg.DeviceIndex,
				CacheRoot:   cacheRoot,
			})
			if merr != nil {
				return nil, nil, merr
			}
			candBatch = mres
			rep.AdapterCalls++
			rep.PromotionStats.T1MultiBatches++
		}
	}
	return ctrlBatch, candBatch, nil
}
