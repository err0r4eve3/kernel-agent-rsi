package adapter

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// multiRun carries one multi-case preflight-multi/measure-multi invocation across its steps.
type multiRun struct {
	cmdExec
	action       string
	casesStr     *string
	seed         *int
	cases        []int
	refDir       string
	evalStateDir string
	oracleDir    string
	baseVars     map[string]string

	// Check and sanitizer step results, keyed by case ID.
	checkStamps        map[int]string
	checkCachedMap     map[int]bool
	oraclePaths        map[int]string
	uncached           []int
	batchCheckFailed   bool
	correctMap         map[int]bool
	checkErrMap        map[int]string
	stageMap           map[int]string // error_stage of rejected cases
	sanitizerPassedMap map[int]*bool
	sanitizerErrMap    map[int]string
	hotPathAllocs      *int
	hotPathAllocsMap   map[int]*int
}

func runCmdAdapterMulti(ctx context.Context, specPath, action string, args []string, stdout io.Writer) error {
	r := &multiRun{cmdExec: cmdExec{ctx: ctx, stdout: stdout, specPath: specPath}, action: action}
	if err := r.parse(args); err != nil {
		return err
	}
	if err := r.prepare(); err != nil {
		return err
	}

	// 1. Host guard, then compile once (reusing existing kernel_shared + flock stamp).
	if err := r.guardHost("compile"); err != nil {
		return err
	}
	if done, err := r.compile(); done || err != nil {
		return err
	}
	if r.action == "compile-multi" {
		return r.emitSame(MeasureResult{CompileOK: r.compileOK, ArtifactReused: r.artifactReused, SharedArtifact: true})
	}

	if *r.ablate && r.action == "measure-multi" {
		r.stageMap = make(map[int]string, len(r.cases)) // correctMap stays empty: no verdict may rest on this timing
		for _, cid := range r.cases {
			r.stageMap[cid] = AblationStage
		}
		return r.measure()
	}

	threadsBefore := r.snapshotThreads()
	if done, err := r.candidatePreflight(); done || err != nil {
		return err
	}

	// 2. Ensure per-case references exist (seed = baseSeed + caseID).
	if err := r.ensureReferences(); err != nil {
		return err
	}

	// 3. Check uncached cases, then sanitizer gate, thread guard and pass stamps.
	r.prepareChecks()
	if err := r.check(); err != nil {
		return err
	}
	if err := r.sanitize(); err != nil {
		return err
	}
	r.guardThreads(threadsBefore)
	r.writeStamps()

	if r.action == "preflight-multi" {
		results := map[string]MeasureResult{}
		for _, cid := range r.cases {
			results[strconv.Itoa(cid)] = r.result(cid)
		}
		return json.NewEncoder(r.stdout).Encode(map[string]any{"results": results})
	}
	for _, cid := range r.cases {
		if r.stageMap[cid] == infraStage {
			return infraf("case %d check OOM: %s", cid, r.checkErrMap[cid])
		}
	}
	if r.spec.StructuredErrors {
		anyCorrect := false
		for _, cid := range r.cases {
			if r.correctMap[cid] {
				anyCorrect = true
				break
			}
		}
		if !anyCorrect || r.batchCheckFailed {
			results := map[string]MeasureResult{}
			for _, cid := range r.cases {
				results[strconv.Itoa(cid)] = r.result(cid)
			}
			return json.NewEncoder(r.stdout).Encode(map[string]any{"results": results})
		}
	}
	return r.measure()
}

// candidatePreflight optionally runs the candidate on every case before any reference exists.
// done means structured failures were already emitted.
func (r *multiRun) candidatePreflight() (done bool, err error) {
	if !r.spec.CandidateBeforeRef || len(r.spec.CandidatePreflightCmd) == 0 {
		return false, nil
	}
	for _, cid := range r.cases {
		_, pErr, err := r.runStep(r.spec.CandidatePreflightCmd, r.caseVars(cid))
		if r.fatal(err) {
			return false, err
		}
		if err == nil {
			continue
		}
		if !r.spec.StructuredErrors {
			return false, fmt.Errorf("candidate_preflight_cmd failed for case %d: %w (stderr=%s)", cid, err, boundDiag(pErr))
		}
		return true, r.emitSame(MeasureResult{CompileOK: r.compileOK, CheckStderr: boundDiag(pErr), ErrorStage: "candidate_preflight"})
	}
	return false, nil
}

func (r *multiRun) parse(args []string) error {
	fs := flag.NewFlagSet("adapter-cmd "+r.action, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	r.cmdFlags = registerCmdFlags(fs)
	r.casesStr = fs.String("cases", "", "comma-separated case IDs")
	r.seed = fs.Int("seed", 20260101, "base seed (each case uses seed+case)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if r.specPath == "" || *r.source == "" || *r.casesStr == "" {
		return fmt.Errorf("--spec, --source, and --cases are required for %s", r.action)
	}
	for _, tok := range strings.Split(*r.casesStr, ",") {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		n, err := strconv.Atoi(tok)
		if err != nil {
			return fmt.Errorf("invalid case %q: %w", tok, err)
		}
		r.cases = append(r.cases, n)
	}
	if len(r.cases) == 0 {
		return fmt.Errorf("empty --cases list")
	}
	r.normalizeTimingMode()
	return r.loadSpec()
}

// prepare resolves directories, the harness digest, the subprocess env and base template vars.
func (r *multiRun) prepare() error {
	if err := r.loadSource(); err != nil {
		return err
	}
	r.evalStateDir = evalStateDirFor(r.workCache)
	r.oracleDir = oracleDirIn(r.evalStateDir)
	if err := os.MkdirAll(r.oracleDir, 0o755); err != nil {
		return err
	}

	if err := r.loadHarnessAndTimeout(); err != nil {
		return err
	}
	r.refDir = r.spec.RefCacheDir
	if r.refDir == "" {
		r.refDir = filepath.Join(filepath.Dir(r.workCache), "refs")
	}
	activeRef := r.spec.ReferenceMultiCmd
	if len(activeRef) == 0 {
		activeRef = r.spec.ReferenceCmd
	}
	r.refDir = r.refCacheDirFor(r.refDir, activeRef)
	if err := os.MkdirAll(r.refDir, 0o755); err != nil {
		return err
	}
	allocOffsetBytes := 0
	if r.spec.ShiftingAllocSeed > 0 {
		allocOffsetBytes = shiftedAllocOffset(fmt.Sprintf("%d|%s|%d|%s", r.spec.ShiftingAllocSeed, *r.casesStr, *r.seed, r.srcSHA))
	}
	r.buildEnv(allocOffsetBytes)

	r.baseVars = map[string]string{
		"spec_dir":            filepath.Dir(mustAbs(r.specPath)),
		"source":              r.absSource,
		"source_sha":          r.srcSHA,
		"cases":               *r.casesStr,
		"mode":                *r.mode,
		"seed":                strconv.Itoa(*r.seed),
		"query_b_seed_offset": strconv.Itoa(QueryBSeedOffset),
		"replay_seed_offset":  strconv.Itoa(ReplaySeedOffset),
		"cache_dir":           r.workCache,
		"ref_dir":             r.refDir,
		"oracle_dir":          r.oracleDir,
		"samples":             strconv.Itoa(*r.samples),
		"timing_mode":         *r.timingMode,
		"flush_bytes":         strconv.FormatInt(*r.flushBytes, 10),
		"alloc_offset_bytes":  strconv.Itoa(allocOffsetBytes),
		"device_index":        strconv.Itoa(*r.deviceIndex),
	}
	return nil
}

// compile builds or reuses the shared artifact. done means structured failures were already emitted.
func (r *multiRun) compile() (done bool, err error) {
	artifact := filepath.Join(r.workCache, "kernel_shared"+resolvedArtifactExt(r.spec))
	r.baseVars["artifact"] = artifact
	if len(r.spec.CompileCmd) == 0 {
		return false, nil
	}
	if compilePerCase(r.spec.CompileCmd) {
		return false, setupf("adapter spec: multi-case mode cannot share an artifact when compile_cmd uses {case}")
	}
	stampPath := filepath.Join(r.evalStateDir, filepath.Base(artifact)+".karsi-stamp")
	diagPath := stampPath + ".diag"
	cKey := compileCacheKey(r.srcSHA, r.cases[0], r.spec.CompileCmd, r.buildFP)
	unlock, lerr := lockFile(r.ctx, artifact+".lock")
	if lerr != nil {
		return false, lerr
	}
	if sig, ok := reusableArtifactSig(artifact, stampPath, cKey); ok {
		r.nativeSig = &sig
		t := true
		r.compileOK = &t
		r.artifactReused = true
		if cachedDiag, derr := os.ReadFile(diagPath); derr == nil && len(cachedDiag) > 0 {
			r.compileStderr = string(cachedDiag)
			if hasCompilerResourceDiag(r.compileStderr) {
				r.ptxasRaw = r.compileStderr
			}
		}
	}
	if !r.artifactReused {
		_ = os.Remove(artifact)
		_ = os.Remove(stampPath)
		_ = os.Remove(diagPath)
		cVars := cloneVars(r.baseVars)
		cVars["case"] = strconv.Itoa(r.cases[0])
		err := r.runCompile(cVars)
		if hasCompilerResourceDiag(r.compileStderr) {
			r.ptxasRaw = r.compileStderr
		}
		if err == nil && r.compileStderr != "" {
			_ = os.WriteFile(diagPath, []byte(r.compileStderr), 0o644)
		}
		if err != nil {
			unlock()
			cStage := classifyCheckErrorStage(r.compileStderr)
			if cStage == infraStage {
				return false, infraf("compile_cmd OOM: %s", r.compileStderr)
			}
			if r.spec.StructuredErrors && !r.fatal(err) {
				if cStage == "candidate_oom" {
					t := true
					return true, r.emitSame(MeasureResult{CompileOK: &t, CompileStderr: r.compileStderr, CheckStderr: r.compileStderr, OOMKind: "candidate_oom", ErrorStage: "candidate_oom"})
				}
				f := false
				return true, r.emitSame(MeasureResult{CompileOK: &f, CompileStderr: r.compileStderr, ErrorStage: "compile"})
			}
			return false, fmt.Errorf("compile_cmd failed: %w (stderr=%s)", err, r.compileStderr)
		}
		sig, serr := stampArtifact(artifact, stampPath, cKey)
		if serr != nil {
			unlock()
			return false, serr
		}
		r.nativeSig = &sig
		t := true
		r.compileOK = &t
	}
	if r.nRegs == nil && r.sharedBytes == nil && r.nSpills == nil {
		if regs, _, spills, shared, sum := ExtractELFResourceSummary(artifact); sum != "" {
			r.nRegs, r.nSpills, r.sharedBytes = regs, spills, shared
			if r.ptxasRaw == "" {
				r.ptxasRaw = sum
			}
		}
	}
	unlock()
	return false, nil
}

// emitSame reports the same result for every case.
func (r *multiRun) emitSame(base MeasureResult) error {
	base.SourceSHA256, base.NativeSignature, base.CacheDir = r.srcSHA, r.nativeSig, r.workCache
	res := map[string]MeasureResult{}
	for _, cid := range r.cases {
		res[strconv.Itoa(cid)] = base
	}
	return json.NewEncoder(r.stdout).Encode(map[string]any{"results": res})
}

// caseVars returns a copy of baseVars bound to one case, its seed and reference output.
func (r *multiRun) caseVars(cid int) map[string]string {
	cSeed := *r.seed + cid
	vars := cloneVars(r.baseVars)
	vars["case"] = strconv.Itoa(cid)
	vars["seed"] = strconv.Itoa(cSeed)
	vars["ref_out"] = filepath.Join(r.refDir, refFileName(cid, *r.mode, cSeed))
	return vars
}

func (r *multiRun) ensureReferences() error {
	if len(r.spec.ReferenceMultiCmd) > 0 {
		return r.generateReferenceBatch(r.refDir, r.cases, r.caseVars, r.baseVars)
	}
	if len(r.spec.ReferenceCmd) == 0 {
		return nil
	}
	for _, cid := range r.cases {
		vars := r.caseVars(cid)
		if err := r.generateReference(vars["ref_out"], vars); err != nil {
			return fmt.Errorf("case %d: %w", cid, err)
		}
	}
	return nil
}

// result is the check-phase payload for one case; measure extends it with benchmark fields.
func (r *multiRun) result(cid int) MeasureResult {
	oraclePath := ""
	if nonEmptyFile(r.oraclePaths[cid]) {
		oraclePath = r.oraclePaths[cid]
	}
	hotPathAllocs := r.hotPathAllocsMap[cid]
	if hotPathAllocs == nil {
		hotPathAllocs = r.hotPathAllocs
	}
	return MeasureResult{
		SourceSHA256:    r.srcSHA,
		NativeSignature: r.nativeSig,
		Correct:         r.correctMap[cid],
		CacheDir:        r.workCache,
		CompileOK:       r.compileOK,
		CompileStderr:   r.compileStderr,
		CheckStderr:     r.checkErrMap[cid],
		SanitizerPassed: r.sanitizerPassedMap[cid],
		SanitizerStderr: r.sanitizerErrMap[cid],
		PtxasRaw:        r.ptxasRaw,
		NRegs:           r.nRegs,
		NSpills:         r.nSpills,
		SharedBytes:     r.sharedBytes,
		HotPathAllocs:   hotPathAllocs,
		ErrorStage:      r.stageMap[cid],
		ArtifactReused:  r.artifactReused,
		CheckCached:     r.checkCachedMap[cid],
		HarnessSHA256:   r.harnessSHA,
		OracleOutPath:   oraclePath,
	}
}
