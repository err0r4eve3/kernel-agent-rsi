package funnel

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// loadBaseline loads the T1 BaselineCache early so preflight and T1 batching can skip cached controls.
func (s *screenRun) loadBaseline() (bool, error) {
	cfg := &s.cfg
	cache, err := LoadBaselineCache(cfg.CacheFile)
	if err != nil {
		return false, err
	}
	ctrlSHA, err := adapter.SHA256File(cfg.ControlPath)
	if err != nil {
		return false, err
	}
	envFP := cfg.EnvFingerprint
	if envFP == "" {
		envFP = cfg.Monitor + ":" + strconv.Itoa(cfg.DeviceIndex)
	}
	// Baselines from another adapter spec, harness or worker are different measurements.
	protocol, err := cfg.Adapter.Fingerprint()
	if err != nil {
		return false, err
	}
	envFP += "|" + protocol
	if cfg.T1Resident != nil {
		envFP += "|" + strings.Join(cfg.T1Resident.Cmd, "\x00")
	}
	s.cache, s.ctrlSHA, s.envFP = cache, ctrlSHA, envFP
	return false, nil
}

// shortCircuitIdentical stops with zero GPU timing when the candidate's native binary equals
// the control's: it cannot change latency, and timing it only produces noise and a
// CHECK_MEASUREMENT verdict 2*paired_procs processes later.
func (s *screenRun) shortCircuitIdentical() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes := s.ctrlBytes, s.candBytes
	ctrlSHA := s.ctrlSHA
	if cfg.DisableIdenticalBinaryShortCircuit || cfg.T1Resident != nil {
		return false, nil
	}
	ds, _ := adapter.SHA256File(cfg.CandidatePath)
	if ctrlSHA == "" || ctrlSHA == ds {
		return false, nil
	}
	identical := s.identicalPerCase
	if cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1 {
		identical = s.identicalMultiCase
	}
	allSame, sig, err := identical()
	if err != nil {
		return false, err
	}
	if !allSame {
		return false, nil
	}
	if len(sig) > 12 {
		sig = sig[:12]
	}
	rep.StageReached = "PREFLIGHT"
	rep.ErrorStage = "identical_binary"
	rep.Reason = fmt.Sprintf("candidate source differs but compiles to the same native binary as control (sig %s) on all %d case(s); timing skipped", sig, len(cfg.Cases))
	rep.DiagnosticTrace = "identical native binary: the edit did not change generated code (comment, dead code, or a no-op parameter). Change the kernel's actual instructions."
	recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
	return true, nil
}

func (s *screenRun) identicalMultiCase() (allSame bool, sig string, err error) {
	cfg, rep := &s.cfg, &s.rep
	cache, ctrlSHA, envFP, cacheRoot := s.cache, s.ctrlSHA, s.envFP, s.cacheRoot
	allSame = len(cfg.Cases) > 0
	var uncachedCtrl []int
	ctrlSigs := make(map[int]*string, len(cfg.Cases))
	for _, cid := range cfg.Cases {
		key := CacheKey(ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, envFP)
		if ent, ok := cache.Entries[key]; ok && ent.NativeSignature != nil && *ent.NativeSignature != "" {
			s := *ent.NativeSignature
			ctrlSigs[cid] = &s
		} else {
			uncachedCtrl = append(uncachedCtrl, cid)
		}
	}
	if len(uncachedCtrl) > 0 {
		rep.AdapterCalls++
		rep.PromotionStats.T1MultiBatches++
		cRes, cerr := cfg.Adapter.PreflightMulti(adapter.MultiMeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  cfg.ControlPath,
			Cases:       uncachedCtrl,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed,
			CacheRoot:   cacheRoot,
		})
		if cerr != nil {
			return false, "", s.controlCall(cerr)
		}
		for _, cid := range uncachedCtrl {
			if err := controlFault(cid, cRes[cid]); err != nil {
				return false, "", err
			}
		}
		for cid, r := range cRes {
			ctrlSigs[cid] = r.NativeSignature
		}
	}
	rep.AdapterCalls++
	rep.PromotionStats.T1MultiBatches++
	dRes, derr := cfg.Adapter.PreflightMulti(adapter.MultiMeasureRequest{
		Ctx:         cfg.Ctx,
		DeviceIndex: cfg.DeviceIndex,
		SourcePath:  cfg.CandidatePath,
		Cases:       cfg.Cases,
		Mode:        cfg.Mode,
		Seed:        cfg.Seed,
		CacheRoot:   cacheRoot,
	})
	if derr != nil {
		return false, "", derr
	}
	for _, cid := range cfg.Cases {
		a := ctrlSigs[cid]
		b := dRes[cid].NativeSignature
		if a == nil || b == nil || *a == "" || *a != *b {
			allSame = false
			break
		}
		sig = *a
	}
	return allSame, sig, nil
}

func (s *screenRun) identicalPerCase() (allSame bool, sig string, err error) {
	cfg, rep := &s.cfg, &s.rep
	cache, ctrlSHA, envFP, cacheRoot := s.cache, s.ctrlSHA, s.envFP, s.cacheRoot
	allSame = len(cfg.Cases) > 0
	for _, caseID := range cfg.Cases {
		var a, b *string
		key := CacheKey(ctrlSHA, caseID, cfg.Mode, cfg.Seed+caseID, cfg.TimingMode, cfg.FlushBytes, envFP)
		if ent, ok := cache.Entries[key]; ok && ent.NativeSignature != nil && *ent.NativeSignature != "" {
			s := *ent.NativeSignature
			a = &s
		} else {
			rep.AdapterCalls++
			r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
				Ctx:         cfg.Ctx,
				DeviceIndex: cfg.DeviceIndex,
				SourcePath:  cfg.ControlPath,
				Case:        caseID,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed + caseID,
				CacheRoot:   cacheRoot,
			})
			if err != nil {
				return false, "", s.controlCall(err)
			}
			if err := controlFault(caseID, r); err != nil {
				return false, "", err
			}
			a = r.NativeSignature
		}
		rep.AdapterCalls++
		r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  cfg.CandidatePath,
			Case:        caseID,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed + caseID,
			CacheRoot:   cacheRoot,
		})
		if err != nil {
			return false, "", err
		}
		b = r.NativeSignature
		if a == nil || b == nil || *a == "" || *a != *b {
			allSame = false
			break
		}
		sig = *a
	}
	return allSame, sig, nil
}
