package funnel

import (
	"fmt"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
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
	baseFP := cfg.EnvFingerprint
	if baseFP == "" {
		baseFP = cfg.Monitor + ":" + strconv.Itoa(cfg.DeviceIndex)
	}
	// Baselines from another adapter spec, harness or worker are different measurements.
	protocol, err := cfg.Adapter.ExecutionFingerprint()
	if err != nil {
		return false, err
	}
	baseFP += "|" + protocol
	envFP := baseFP
	if cfg.T1Resident != nil {
		envFP += "|" + strings.Join(cfg.T1Resident.Cmd, "\x00")
	}
	s.cache, s.ctrlSHA, s.baseEnvFP, s.envFP = cache, ctrlSHA, baseFP, envFP
	return false, nil
}

// t1EnvFP returns the T1 baseline cache fingerprint matching the transport route currently active,
// so falling back from a crashed ResidentWorker to isolated subprocesses never mixes timing routes.
func (s *screenRun) t1EnvFP() string {
	if s.ensureT1Transport().ResidentActive() && s.cfg.T1Resident != nil {
		base := s.baseEnvFP
		if base == "" {
			return s.envFP
		}
		return base + "|" + strings.Join(s.cfg.T1Resident.Cmd, "\x00")
	}
	if s.baseEnvFP != "" {
		return s.baseEnvFP
	}
	return s.envFP
}

// precompileBeforeLock runs pure CPU compilation outside the exclusive GPU device lock when the
// adapter exposes a standalone compile_cmd, so concurrent campaigns compile in parallel on CPU
// and broken candidates fail fast with zero GPU lock acquisition.
func (s *screenRun) precompileBeforeLock() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	if cfg.CompileOnly || cfg.T1Resident != nil || cfg.Adapter == nil || !cfg.Adapter.CanPrecompileUnlocked() || len(cfg.Cases) == 0 {
		return false, nil
	}
	var uncachedCtrl []int
	for _, cid := range cfg.Cases {
		key := CacheKey(s.ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, s.envFP)
		if ent, ok := s.cache.Entries[key]; !ok || ent.NativeSignature == nil || *ent.NativeSignature == "" {
			uncachedCtrl = append(uncachedCtrl, cid)
		}
	}
	if len(uncachedCtrl) > 0 {
		cRes, calls, cerr := cfg.Adapter.CompileResults(adapter.MultiMeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  cfg.ControlPath,
			Cases:       uncachedCtrl,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed,
			CacheRoot:   s.cacheRoot,
		})
		rep.AdapterCalls += calls
		if cerr != nil {
			return false, s.controlCall(cerr)
		}
		for _, cid := range uncachedCtrl {
			cr := cRes[cid]
			if cr.CompileOK != nil && !*cr.CompileOK {
				return false, fmt.Errorf("%w: control failed compile on case=%d: %s", adapter.ErrInfra, cid, cr.CompileStderr)
			}
		}
		s.precompiledCtrl = cRes
	}
	dRes, calls, derr := cfg.Adapter.CompileResults(adapter.MultiMeasureRequest{
		Ctx:         cfg.Ctx,
		DeviceIndex: cfg.DeviceIndex,
		SourcePath:  cfg.CandidatePath,
		Cases:       cfg.Cases,
		Mode:        cfg.Mode,
		Seed:        cfg.Seed,
		CacheRoot:   s.cacheRoot,
	})
	rep.AdapterCalls += calls
	if derr != nil {
		return false, derr
	}
	for _, cid := range cfg.Cases {
		dr, ok := dRes[cid]
		if !ok {
			continue
		}
		if (dr.CompileOK != nil && !*dr.CompileOK) || dr.ErrorStage == "candidate_oom" {
			var ctrlLog string
			key := CacheKey(s.ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, s.envFP)
			if ent, ok := s.cache.Entries[key]; ok {
				ctrlLog = ent.CompileLog
			} else if cr, ok := s.precompiledCtrl[cid]; ok {
				ctrlLog = firstCompilerLog(cr)
			}
			s.t1Diagnose(dr, ctrlLog)
			if dr.ErrorStage == "candidate_oom" {
				s.t1Rejected = true
				rep.ErrorStage = "candidate_oom"
				rep.DiagnosticTrace = dr.CompileStderr
				if rep.DiagnosticTrace == "" {
					rep.DiagnosticTrace = dr.CheckStderr
				}
				rep.PromotionStats.T1Incorrect = 1
				s.t1RejectReason = fmt.Sprintf("T1 compile OOM on case=%d", cid)
			} else {
				s.t1CheckCandidate(cid, dr)
			}
			if s.t1Rejected && !cfg.AuditAllRejected {
				rep.StageReached = "T1"
				rep.Reason = s.t1RejectReason
				recordEpisodeIfEnabled(cfg, rep, string(s.ctrlBytes), string(s.candBytes), nil)
				return true, nil
			}
			return false, nil
		}
	}
	s.precompiledCand = dRes
	return false, nil
}

// shortCircuitIdentical stops with zero GPU timing when the candidate's native binary or canonical ISA
// equals the control's, or when compiler resource diagnostics show a hard spill/SMEM cliff.
func (s *screenRun) shortCircuitIdentical() (bool, error) {
	cfg, rep := &s.cfg, &s.rep
	ctrlBytes, candBytes := s.ctrlBytes, s.candBytes
	ctrlSHA := s.ctrlSHA
	if cfg.DisableIdenticalBinaryShortCircuit || cfg.T1Resident != nil {
		return false, nil
	}
	ds, err := adapter.SHA256File(cfg.CandidatePath)
	if err != nil {
		return false, err
	}
	if ctrlSHA == "" || ctrlSHA == ds {
		return false, nil
	}
	check := s.identicalPerCase
	if s.precompiledCand != nil {
		check = s.identicalFromPrecompiled
	} else if cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1 {
		check = s.identicalMultiCase
	}
	res, err := check()
	if err != nil {
		return false, err
	}
	if res.allBinarySame {
		sig := res.sig
		if len(sig) > 12 {
			sig = sig[:12]
		}
		rep.StageReached = "PREFLIGHT"
		rep.ErrorStage = "identical_binary"
		rep.ISAGate = &ISAGateReport{
			NoOp:          true,
			Method:        "native_signature",
			CanonicalHash: res.sig,
			Action:        "block",
			Blocked:       true,
			Cases:         res.isaRows,
		}
		rep.Reason = fmt.Sprintf("candidate source differs but compiles to the same native binary as control (sig %s) on all %d case(s); timing skipped", sig, len(cfg.Cases))
		rep.DiagnosticTrace = "identical native binary: the edit did not change generated code (comment, dead code, or a no-op parameter). Change the kernel's actual instructions."
		recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
		return true, nil
	}
	if res.allISASame {
		shortHash := res.isaHash
		if len(shortHash) > 12 {
			shortHash = shortHash[:12]
		}
		reason := fmt.Sprintf("candidate compiles to identical canonical ISA (%s hash %s) as control on all %d case(s) despite differing binary bytes; GPU timing skipped", res.isaMethod, shortHash, len(cfg.Cases))
		rep.StageReached = "PREFLIGHT"
		rep.ErrorStage = "isa_noop"
		rep.ISAGate = &ISAGateReport{
			NoOp:          true,
			Method:        res.isaMethod,
			CanonicalHash: res.isaHash,
			Action:        "block",
			Blocked:       true,
			Summary:       reason,
			Cases:         res.isaRows,
		}
		rep.Reason = reason
		rep.DiagnosticTrace = "canonical no-op: the edit altered only non-instruction bytes (comment, debug info, UUID, metadata, dead data, or equivalent lowering). Change the kernel's actual instructions."
		recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
		return true, nil
	}
	if res.compileOKBoth && !cfg.DisableISAGate && cfg.Verifier != nil {
		var worstRD *verify.ResourceDiffReport
		var worstGate *ISAGateReport
		for _, cid := range cfg.Cases {
			candLog := res.candLogs[cid]
			if candLog == "" {
				continue
			}
			ctrlLog := res.ctrlLogs[cid]
			if ctrlLog == "" {
				rep.AdapterCalls++
				if cr, cerr := cfg.Adapter.Preflight(adapter.MeasureRequest{
					Ctx:         cfg.Ctx,
					DeviceIndex: cfg.DeviceIndex,
					SourcePath:  cfg.ControlPath,
					Case:        cid,
					Mode:        cfg.Mode,
					Seed:        cfg.Seed + cid,
					CacheRoot:   s.cacheRoot,
				}); cerr == nil {
					ctrlLog = firstCompilerLog(cr)
					if ctrlLog != "" {
						res.ctrlLogs[cid] = ctrlLog
					}
				}
			}
			if ctrlLog == "" {
				continue
			}
			tpb := InferThreadsPerBlock(string(candBytes), candLog, cfg.ArchSpec, cfg.ISAGate.ThreadsPerBlock)
			rd, rerr := cfg.Verifier.DiffCompilerResources(ctrlLog, candLog, cfg.ArchSpec, tpb, nil)
			if rerr != nil {
				continue
			}
			gateRep := EvaluateResourceCliff(&rd, cfg.ArchSpec, cfg.ISAGate)
			gateRep.Cases = res.isaRows
			if len(res.isaRows) > 0 {
				gateRep.Method = res.isaRows[len(res.isaRows)-1].Method
				gateRep.CanonicalHash = res.isaRows[len(res.isaRows)-1].CandidateHash
			}
			if gateRep.Blocked {
				rep.ResourceDiff = &rd
				rep.ISAGate = &gateRep
				rep.StageReached = "PREFLIGHT"
				rep.ErrorStage = "resource_cliff"
				rep.Reason = "resource cliff pre-gate blocked candidate: " + gateRep.Summary
				rep.DiagnosticTrace = strings.Join(gateRep.Reasons(), "; ")
				recordEpisodeIfEnabled(cfg, rep, string(ctrlBytes), string(candBytes), nil)
				return true, nil
			}
			if worstGate == nil || (worstGate.Action != "warn" && gateRep.Action == "warn") {
				rdCopy := rd
				gateCopy := gateRep
				worstRD = &rdCopy
				worstGate = &gateCopy
			}
		}
		if worstGate != nil {
			rep.ResourceDiff = worstRD
			rep.ISAGate = worstGate
			return false, nil
		}
	}
	if len(res.isaRows) > 0 && !cfg.DisableISAGate {
		last := res.isaRows[len(res.isaRows)-1]
		rep.ISAGate = &ISAGateReport{
			Action:        "pass",
			Method:        last.Method,
			CanonicalHash: last.CandidateHash,
			Cases:         res.isaRows,
		}
	}
	return false, nil
}

type preflightCompare struct {
	allBinarySame bool
	allISASame    bool
	compileOKBoth bool
	sig           string
	isaHash       string
	isaMethod     string
	ctrlLogs      map[int]string
	candLogs      map[int]string
	isaRows       []ISACaseCheck
}

func firstCompilerLog(r adapter.MeasureResult) string {
	if r.PtxasRaw != "" {
		return r.PtxasRaw
	}
	return r.CompileStderr
}

func (s *screenRun) newPreflightCompare() preflightCompare {
	cfg := &s.cfg
	return preflightCompare{
		allBinarySame: len(cfg.Cases) > 0,
		allISASame:    !cfg.DisableISAGate && len(cfg.Cases) > 0,
		compileOKBoth: true,
		ctrlLogs:      make(map[int]string, len(cfg.Cases)),
		candLogs:      make(map[int]string, len(cfg.Cases)),
	}
}

func (s *screenRun) lookupCachedControlSig(cid int, out *preflightCompare) (*string, string, bool) {
	cfg := &s.cfg
	key := CacheKey(s.ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, s.envFP)
	ent, ok := s.cache.Entries[key]
	if !ok || ent.NativeSignature == nil || *ent.NativeSignature == "" {
		return nil, "", false
	}
	sig := *ent.NativeSignature
	if ent.CompileLog != "" {
		out.ctrlLogs[cid] = ent.CompileLog
	}
	ctrlDir := ""
	if s.cacheRoot != "" && s.ctrlSHA != "" {
		ctrlDir = filepath.Join(s.cacheRoot, "cache-"+s.ctrlSHA[:min(16, len(s.ctrlSHA))])
	}
	return &sig, ctrlDir, true
}

// recordPreflightCase compares one case's control and candidate signatures/ISA artifacts.
// stopOnMismatch ends scanning early for per-case preflight; sharedCHK memoizes SharedArtifact ISA checks.
func (s *screenRun) recordPreflightCase(
	out *preflightCompare,
	cid int,
	ctrlSig *string,
	ctrlDir string,
	dr adapter.MeasureResult,
	sharedCHK **ISACaseCheck,
	stopOnMismatch bool,
) bool {
	cfg := &s.cfg
	if dr.CompileOK != nil && !*dr.CompileOK {
		out.compileOKBoth = false
		out.allBinarySame = false
		out.allISASame = false
		return true
	}
	if log := firstCompilerLog(dr); log != "" {
		out.candLogs[cid] = log
	}
	b := dr.NativeSignature
	if ctrlSig != nil && b != nil && *ctrlSig != "" && *ctrlSig == *b {
		out.sig = *ctrlSig
		row := ISACaseCheck{
			Case: cid, Comparable: true, CanonicalSame: true,
			Method: "native_signature", ControlHash: *ctrlSig, CandidateHash: *b,
		}
		out.isaRows = append(out.isaRows, row)
		if stopOnMismatch && dr.SharedArtifact {
			for _, restID := range cfg.Cases {
				if restID == cid {
					continue
				}
				if log := firstCompilerLog(dr); log != "" {
					out.candLogs[restID] = log
				}
				restRow := row
				restRow.Case = restID
				out.isaRows = append(out.isaRows, restRow)
			}
			return true
		}
		return false
	}
	out.allBinarySame = false
	if cfg.DisableISAGate || ctrlDir == "" {
		out.allISASame = false
		return stopOnMismatch
	}
	var chk ISACaseCheck
	if dr.SharedArtifact && sharedCHK != nil && *sharedCHK != nil {
		chk = **sharedCHK
		chk.Case = cid
	} else {
		chk = CompareCaseArtifacts(ctrlDir, dr.CacheDir, cid, cfg.ISAGate)
		if dr.SharedArtifact && sharedCHK != nil {
			chkCopy := chk
			*sharedCHK = &chkCopy
		}
	}
	out.isaRows = append(out.isaRows, chk)
	if !chk.Comparable || !chk.CanonicalSame {
		out.allISASame = false
		return stopOnMismatch
	}
	out.isaHash = chk.CandidateHash
	out.isaMethod = chk.Method
	if stopOnMismatch && dr.SharedArtifact {
		for _, restID := range cfg.Cases {
			if restID == cid {
				continue
			}
			if log := firstCompilerLog(dr); log != "" {
				out.candLogs[restID] = log
			}
			restChk := chk
			restChk.Case = restID
			out.isaRows = append(out.isaRows, restChk)
		}
		return true
	}
	return false
}

func (s *screenRun) identicalMultiCase() (preflightCompare, error) {
	cfg, rep := &s.cfg, &s.rep
	out := s.newPreflightCompare()
	var uncachedCtrl []int
	ctrlSigs := make(map[int]*string, len(cfg.Cases))
	ctrlDirs := make(map[int]string, len(cfg.Cases))
	for _, cid := range cfg.Cases {
		if sig, dir, ok := s.lookupCachedControlSig(cid, &out); ok {
			ctrlSigs[cid], ctrlDirs[cid] = sig, dir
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
			CacheRoot:   s.cacheRoot,
		})
		if cerr != nil {
			return out, s.controlCall(cerr)
		}
		for _, cid := range uncachedCtrl {
			if err := controlFault(cid, cRes[cid]); err != nil {
				return out, err
			}
		}
		for cid, r := range cRes {
			ctrlSigs[cid] = r.NativeSignature
			ctrlDirs[cid] = r.CacheDir
			if log := firstCompilerLog(r); log != "" {
				out.ctrlLogs[cid] = log
			}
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
		CacheRoot:   s.cacheRoot,
	})
	if derr != nil {
		return out, derr
	}
	for _, cid := range cfg.Cases {
		if s.recordPreflightCase(&out, cid, ctrlSigs[cid], ctrlDirs[cid], dRes[cid], nil, false) {
			break
		}
	}
	return out, nil
}

func (s *screenRun) identicalFromPrecompiled() (preflightCompare, error) {
	cfg := &s.cfg
	out := s.newPreflightCompare()
	var sharedCHK *ISACaseCheck
	for _, cid := range cfg.Cases {
		a, ctrlDir, ok := s.lookupCachedControlSig(cid, &out)
		if !ok {
			if cr, pok := s.precompiledCtrl[cid]; pok {
				a = cr.NativeSignature
				ctrlDir = cr.CacheDir
				if log := firstCompilerLog(cr); log != "" {
					out.ctrlLogs[cid] = log
				}
			}
		}
		if s.recordPreflightCase(&out, cid, a, ctrlDir, s.precompiledCand[cid], &sharedCHK, false) {
			break
		}
	}
	return out, nil
}

func (s *screenRun) identicalPerCase() (preflightCompare, error) {
	cfg, rep := &s.cfg, &s.rep
	out := s.newPreflightCompare()
	for _, caseID := range cfg.Cases {
		a, ctrlDir, ok := s.lookupCachedControlSig(caseID, &out)
		if !ok {
			rep.AdapterCalls++
			r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
				Ctx:         cfg.Ctx,
				DeviceIndex: cfg.DeviceIndex,
				SourcePath:  cfg.ControlPath,
				Case:        caseID,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed + caseID,
				CacheRoot:   s.cacheRoot,
			})
			if err != nil {
				return out, s.controlCall(err)
			}
			if err := controlFault(caseID, r); err != nil {
				return out, err
			}
			a = r.NativeSignature
			ctrlDir = r.CacheDir
			if log := firstCompilerLog(r); log != "" {
				out.ctrlLogs[caseID] = log
			}
		}
		rep.AdapterCalls++
		r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
			Ctx:         cfg.Ctx,
			DeviceIndex: cfg.DeviceIndex,
			SourcePath:  cfg.CandidatePath,
			Case:        caseID,
			Mode:        cfg.Mode,
			Seed:        cfg.Seed + caseID,
			CacheRoot:   s.cacheRoot,
		})
		if err != nil {
			return out, err
		}
		if s.recordPreflightCase(&out, caseID, a, ctrlDir, r, nil, true) {
			break
		}
	}
	return out, nil
}
