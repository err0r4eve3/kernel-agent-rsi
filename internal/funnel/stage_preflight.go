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
	envFP := cfg.EnvFingerprint
	if envFP == "" {
		envFP = cfg.Monitor + ":" + strconv.Itoa(cfg.DeviceIndex)
	}
	// Baselines from another adapter spec, harness or worker are different measurements.
	protocol, err := cfg.Adapter.ExecutionFingerprint()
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

func (s *screenRun) identicalMultiCase() (preflightCompare, error) {
	cfg, rep := &s.cfg, &s.rep
	cache, ctrlSHA, envFP, cacheRoot := s.cache, s.ctrlSHA, s.envFP, s.cacheRoot
	out := preflightCompare{
		allBinarySame: len(cfg.Cases) > 0,
		allISASame:    !cfg.DisableISAGate && len(cfg.Cases) > 0,
		compileOKBoth: true,
		ctrlLogs:      make(map[int]string, len(cfg.Cases)),
		candLogs:      make(map[int]string, len(cfg.Cases)),
	}
	var uncachedCtrl []int
	ctrlSigs := make(map[int]*string, len(cfg.Cases))
	ctrlDirs := make(map[int]string, len(cfg.Cases))
	for _, cid := range cfg.Cases {
		key := CacheKey(ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, envFP)
		if ent, ok := cache.Entries[key]; ok && ent.NativeSignature != nil && *ent.NativeSignature != "" {
			s := *ent.NativeSignature
			ctrlSigs[cid] = &s
			if ent.CompileLog != "" {
				out.ctrlLogs[cid] = ent.CompileLog
			}
			if cacheRoot != "" && ctrlSHA != "" {
				ctrlDirs[cid] = filepath.Join(cacheRoot, "cache-"+ctrlSHA[:min(16, len(ctrlSHA))])
			}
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
		CacheRoot:   cacheRoot,
	})
	if derr != nil {
		return out, derr
	}
	for _, cid := range cfg.Cases {
		dr := dRes[cid]
		if dr.CompileOK != nil && !*dr.CompileOK {
			out.compileOKBoth = false
			out.allBinarySame = false
			out.allISASame = false
			break
		}
		if log := firstCompilerLog(dr); log != "" {
			out.candLogs[cid] = log
		}
		a := ctrlSigs[cid]
		b := dr.NativeSignature
		if a != nil && b != nil && *a != "" && *a == *b {
			out.sig = *a
			out.isaRows = append(out.isaRows, ISACaseCheck{
				Case: cid, Comparable: true, CanonicalSame: true,
				Method: "native_signature", ControlHash: *a, CandidateHash: *b,
			})
			continue
		}
		out.allBinarySame = false
		if cfg.DisableISAGate || ctrlDirs[cid] == "" {
			out.allISASame = false
			continue
		}
		chk := CompareCaseArtifacts(ctrlDirs[cid], dr.CacheDir, cid, cfg.ISAGate)
		out.isaRows = append(out.isaRows, chk)
		if !chk.Comparable || !chk.CanonicalSame {
			out.allISASame = false
		} else {
			out.isaHash = chk.CandidateHash
			out.isaMethod = chk.Method
		}
	}
	return out, nil
}

func (s *screenRun) identicalFromPrecompiled() (preflightCompare, error) {
	cfg := &s.cfg
	cache, ctrlSHA, envFP, cacheRoot := s.cache, s.ctrlSHA, s.envFP, s.cacheRoot
	out := preflightCompare{
		allBinarySame: len(cfg.Cases) > 0,
		allISASame:    !cfg.DisableISAGate && len(cfg.Cases) > 0,
		compileOKBoth: true,
		ctrlLogs:      make(map[int]string, len(cfg.Cases)),
		candLogs:      make(map[int]string, len(cfg.Cases)),
	}
	var sharedCHK *ISACaseCheck
	for _, cid := range cfg.Cases {
		var a *string
		var ctrlDir string
		key := CacheKey(ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, envFP)
		if ent, ok := cache.Entries[key]; ok && ent.NativeSignature != nil && *ent.NativeSignature != "" {
			sig := *ent.NativeSignature
			a = &sig
			if ent.CompileLog != "" {
				out.ctrlLogs[cid] = ent.CompileLog
			}
			if cacheRoot != "" && ctrlSHA != "" {
				ctrlDir = filepath.Join(cacheRoot, "cache-"+ctrlSHA[:min(16, len(ctrlSHA))])
			}
		} else if cr, ok := s.precompiledCtrl[cid]; ok {
			a = cr.NativeSignature
			ctrlDir = cr.CacheDir
			if log := firstCompilerLog(cr); log != "" {
				out.ctrlLogs[cid] = log
			}
		}
		dr := s.precompiledCand[cid]
		if dr.CompileOK != nil && !*dr.CompileOK {
			out.compileOKBoth = false
			out.allBinarySame = false
			out.allISASame = false
			break
		}
		if log := firstCompilerLog(dr); log != "" {
			out.candLogs[cid] = log
		}
		b := dr.NativeSignature
		if a != nil && b != nil && *a != "" && *a == *b {
			out.sig = *a
			out.isaRows = append(out.isaRows, ISACaseCheck{
				Case: cid, Comparable: true, CanonicalSame: true,
				Method: "native_signature", ControlHash: *a, CandidateHash: *b,
			})
			continue
		}
		out.allBinarySame = false
		if cfg.DisableISAGate || ctrlDir == "" {
			out.allISASame = false
			continue
		}
		var chk ISACaseCheck
		if dr.SharedArtifact && sharedCHK != nil {
			chk = *sharedCHK
			chk.Case = cid
		} else {
			chk = CompareCaseArtifacts(ctrlDir, dr.CacheDir, cid, cfg.ISAGate)
			if dr.SharedArtifact {
				chkCopy := chk
				sharedCHK = &chkCopy
			}
		}
		out.isaRows = append(out.isaRows, chk)
		if !chk.Comparable || !chk.CanonicalSame {
			out.allISASame = false
		} else {
			out.isaHash = chk.CandidateHash
			out.isaMethod = chk.Method
		}
	}
	return out, nil
}

func (s *screenRun) identicalPerCase() (preflightCompare, error) {
	cfg, rep := &s.cfg, &s.rep
	cache, ctrlSHA, envFP, cacheRoot := s.cache, s.ctrlSHA, s.envFP, s.cacheRoot
	out := preflightCompare{
		allBinarySame: len(cfg.Cases) > 0,
		allISASame:    !cfg.DisableISAGate && len(cfg.Cases) > 0,
		compileOKBoth: true,
		ctrlLogs:      make(map[int]string, len(cfg.Cases)),
		candLogs:      make(map[int]string, len(cfg.Cases)),
	}
	for _, caseID := range cfg.Cases {
		var a, b *string
		var ctrlDir string
		key := CacheKey(ctrlSHA, caseID, cfg.Mode, cfg.Seed+caseID, cfg.TimingMode, cfg.FlushBytes, envFP)
		if ent, ok := cache.Entries[key]; ok && ent.NativeSignature != nil && *ent.NativeSignature != "" {
			s := *ent.NativeSignature
			a = &s
			if ent.CompileLog != "" {
				out.ctrlLogs[caseID] = ent.CompileLog
			}
			if cacheRoot != "" && ctrlSHA != "" {
				ctrlDir = filepath.Join(cacheRoot, "cache-"+ctrlSHA[:min(16, len(ctrlSHA))])
			}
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
			CacheRoot:   cacheRoot,
		})
		if err != nil {
			return out, err
		}
		if r.CompileOK != nil && !*r.CompileOK {
			out.compileOKBoth = false
			out.allBinarySame = false
			out.allISASame = false
			break
		}
		if log := firstCompilerLog(r); log != "" {
			out.candLogs[caseID] = log
		}
		b = r.NativeSignature
		if a != nil && b != nil && *a != "" && *a == *b {
			out.sig = *a
			out.isaRows = append(out.isaRows, ISACaseCheck{
				Case: caseID, Comparable: true, CanonicalSame: true,
				Method: "native_signature", ControlHash: *a, CandidateHash: *b,
			})
			if r.SharedArtifact {
				for _, restID := range cfg.Cases {
					if restID == caseID {
						continue
					}
					if log := firstCompilerLog(r); log != "" {
						out.candLogs[restID] = log
					}
					out.isaRows = append(out.isaRows, ISACaseCheck{
						Case: restID, Comparable: true, CanonicalSame: true,
						Method: "native_signature", ControlHash: *a, CandidateHash: *b,
					})
				}
				break
			}
			continue
		}
		out.allBinarySame = false
		if cfg.DisableISAGate || ctrlDir == "" {
			out.allISASame = false
			break
		}
		chk := CompareCaseArtifacts(ctrlDir, r.CacheDir, caseID, cfg.ISAGate)
		out.isaRows = append(out.isaRows, chk)
		if !chk.Comparable || !chk.CanonicalSame {
			out.allISASame = false
			break
		}
		out.isaHash = chk.CandidateHash
		out.isaMethod = chk.Method
		if r.SharedArtifact {
			for _, restID := range cfg.Cases {
				if restID == caseID {
					continue
				}
				if log := firstCompilerLog(r); log != "" {
					out.candLogs[restID] = log
				}
				restChk := chk
				restChk.Case = restID
				out.isaRows = append(out.isaRows, restChk)
			}
			break
		}
	}
	return out, nil
}
