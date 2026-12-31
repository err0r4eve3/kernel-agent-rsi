package adapter

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// singleRun carries one single-case preflight/measure invocation across its steps.
type singleRun struct {
	cmdExec
	action       string
	caseID, seed *int
	refDir       string
	evalStateDir string
	refOut       string
	artifact     string
	vars         map[string]string

	// Check and sanitizer step results.
	checkStamp      string
	oraclePath      string
	oracleOut       string
	checkCached     bool
	correct         bool
	checkStderr     string
	errorStage      string
	sanitizerPassed *bool
	sanitizerStderr string
	hotPathAllocs   *int

	// Benchmark step results.
	samplesUs       []float64
	lastBench       benchOutput
	flushes         int
	usedGraphReplay bool
	usedGraphReps   int
	replayFailed    bool
	replayError     string
}

func runCmdAdapterSingle(ctx context.Context, specPath, action string, args []string, stdout io.Writer) error {
	r := &singleRun{cmdExec: cmdExec{ctx: ctx, stdout: stdout, specPath: specPath}, action: action}
	if err := r.parse(args); err != nil {
		return err
	}
	cleanupRefDir, err := r.prepareDirs()
	if err != nil {
		return err
	}
	if cleanupRefDir {
		defer os.RemoveAll(r.refDir)
	}
	if err := r.prepareVars(); err != nil {
		return err
	}

	// 1. Optional host resource guard before compile, then isolated compile step.
	if err := r.guardHost("compile"); err != nil {
		return err
	}
	if done, err := r.compile(); done || err != nil {
		return err
	}
	if r.action == "compile" {
		res := r.result()
		res.SharedArtifact = !usesVar(r.spec.CompileCmd, "case")
		return json.NewEncoder(r.stdout).Encode(res)
	}

	if *r.ablate && r.action == "measure" {
		r.errorStage = AblationStage // correct stays false: no verdict may rest on this timing
		return r.measure()
	}

	// 1b. Optional candidate-before-reference preflight (anti residual-memory read) + thread guard snapshot.
	threadsBefore := r.snapshotThreads()
	if done, err := r.candidatePreflight(); done || err != nil {
		return err
	}

	// 2. Isolated reference generation (cached atomically under flock by case/mode/seed).
	if err := r.ensureReference(); err != nil {
		return err
	}

	// 3. Correctness check, sanitizer and thread guard.
	r.prepareCheck()
	if err := r.check(); err != nil {
		return err
	}
	if err := r.sanitize(); err != nil {
		return err
	}
	r.guardThreads(threadsBefore)
	r.recordCheckOutcome()

	if r.action == "preflight" || (!r.correct && r.spec.StructuredErrors) {
		return json.NewEncoder(r.stdout).Encode(r.result())
	}
	return r.measure()
}

func (r *singleRun) parse(args []string) error {
	fs := flag.NewFlagSet("adapter-cmd "+r.action, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	r.cmdFlags = registerCmdFlags(fs)
	r.caseID = fs.Int("case", 0, "case ID")
	r.seed = fs.Int("seed", 20260101, "seed")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if r.specPath == "" || *r.source == "" {
		return fmt.Errorf("--spec and --source are required")
	}
	r.normalizeTimingMode()
	if err := r.loadSpec(); err != nil {
		return err
	}
	if len(r.spec.BenchCmd) == 0 {
		return fmt.Errorf("adapter spec bench_cmd must be nonempty")
	}
	return nil
}

// prepareDirs resolves source, work cache and reference dir. cleanupRefDir reports a
// temporary reference dir that the caller must remove when the invocation ends.
func (r *singleRun) prepareDirs() (cleanupRefDir bool, err error) {
	if err := r.loadSource(); err != nil {
		return false, err
	}
	refDir := r.spec.RefCacheDir
	if refDir == "" {
		if *r.cacheDir != "" {
			refDir = filepath.Join(filepath.Dir(r.workCache), "refs")
		} else {
			tmpRef, rerr := os.MkdirTemp("", "karsi-ref-*")
			if rerr != nil {
				return false, rerr
			}
			refDir = tmpRef
			cleanupRefDir = true
		}
	}
	r.refDir = refDir
	// Keep evaluator-owned stamps and oracle output outside candidate-writable workCache.
	r.evalStateDir = evalStateDirFor(r.workCache)
	if err := os.MkdirAll(r.evalStateDir, 0o755); err != nil {
		return cleanupRefDir, err
	}
	return cleanupRefDir, nil
}

// prepareVars fixes artifact/reference paths, template vars and the subprocess env.
func (r *singleRun) prepareVars() error {
	ext := resolvedArtifactExt(r.spec)
	r.artifact = filepath.Join(r.workCache, fmt.Sprintf("kernel_case_%d%s", *r.caseID, ext))
	if len(r.spec.CompileCmd) > 0 && !usesVar(r.spec.CompileCmd, "case") {
		// One binary serves every case: compile once per source instead of once per case.
		r.artifact = filepath.Join(r.workCache, "kernel_shared"+ext)
	}
	if err := r.loadHarnessAndTimeout(); err != nil {
		return err
	}
	activeRef := r.spec.ReferenceCmd
	if len(activeRef) == 0 {
		activeRef = r.spec.ReferenceMultiCmd
	}
	r.refDir = r.refCacheDirFor(r.refDir, activeRef)
	if err := os.MkdirAll(r.refDir, 0o755); err != nil {
		return err
	}
	r.refOut = filepath.Join(r.refDir, refFileName(*r.caseID, *r.mode, *r.seed))
	oracleDir := oracleDirIn(r.evalStateDir)
	if err := os.MkdirAll(oracleDir, 0o755); err != nil {
		return err
	}

	allocOffsetBytes := 0
	if r.spec.ShiftingAllocSeed > 0 {
		allocOffsetBytes = shiftedAllocOffset(fmt.Sprintf("%d|%d|%d|%s", r.spec.ShiftingAllocSeed, *r.caseID, *r.seed, r.srcSHA))
	}
	caseStr := strconv.Itoa(*r.caseID)
	r.vars = r.commonVars(caseStr, r.refDir, oracleDir, *r.seed, allocOffsetBytes)
	r.vars["case"] = caseStr
	r.vars["artifact"] = r.artifact
	r.vars["ref_out"] = r.refOut
	r.buildEnv(allocOffsetBytes)
	return nil
}

func (e *cmdExec) commonVars(cases, refDir, oracleDir string, seed, allocOffsetBytes int) map[string]string {
	return map[string]string{
		"spec_dir":            filepath.Dir(mustAbs(e.specPath)),
		"source":              e.absSource,
		"source_sha":          e.srcSHA,
		"cases":               cases,
		"mode":                *e.mode,
		"seed":                strconv.Itoa(seed),
		"query_b_seed_offset": strconv.Itoa(QueryBSeedOffset),
		"replay_seed_offset":  strconv.Itoa(ReplaySeedOffset),
		"cache_dir":           e.workCache,
		"ref_dir":             refDir,
		"oracle_dir":          oracleDir,
		"samples":             strconv.Itoa(*e.samples),
		"timing_mode":         *e.timingMode,
		"flush_bytes":         strconv.FormatInt(*e.flushBytes, 10),
		"alloc_offset_bytes":  strconv.Itoa(allocOffsetBytes),
		"device_index":        strconv.Itoa(*e.deviceIndex),
	}
}

func hasCompilerResourceDiag(stderr string) bool {
	low := strings.ToLower(stderr)
	for _, kw := range []string{
		"ptxas", "vgpr", "sgpr", "agpr", "mtreg", "streg", "lds", "wsm", "bsm",
		"scratch", "spill", "stack frame", "function properties", "registers", "shared mem",
	} {
		if strings.Contains(low, kw) {
			return true
		}
	}
	return false
}

// compile builds or reuses the artifact. done means a structured failure was already emitted.
func (r *singleRun) compile() (done bool, err error) {
	if len(r.spec.CompileCmd) == 0 {
		return false, nil
	}
	stampPath := filepath.Join(r.evalStateDir, filepath.Base(r.artifact)+".karsi-stamp")
	diagPath := stampPath + ".diag"
	cKey := compileCacheKey(r.srcSHA, *r.caseID, r.spec.CompileCmd, r.buildFP)
	unlockCompile, lerr := proc.LockFile(r.ctx, r.artifact+".lock")
	if lerr != nil {
		return false, lerr
	}
	defer unlockCompile()
	if sig, ok := reusableArtifactSig(r.artifact, stampPath, cKey); ok {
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
		_ = os.Remove(r.artifact)
		_ = os.Remove(stampPath)
		_ = os.Remove(diagPath)
		err := r.runCompile(r.vars)
		if hasCompilerResourceDiag(r.compileStderr) {
			r.ptxasRaw = r.compileStderr
		}
		if err == nil && r.compileStderr != "" {
			// best-effort: a later reuse of this artifact then reports no compiler diagnostics
			_ = os.WriteFile(diagPath, []byte(r.compileStderr), 0o644)
		}
		if err != nil {
			cStage := classifyCheckErrorStage(r.compileStderr)
			if cStage == infraStage {
				return false, infraf("compile_cmd OOM: %s", r.compileStderr)
			}
			if r.spec.StructuredErrors && !r.fatal(err) {
				if cStage == "candidate_oom" {
					t := true
					return true, json.NewEncoder(r.stdout).Encode(MeasureResult{
						SourceSHA256:  r.srcSHA,
						Correct:       false,
						CacheDir:      r.workCache,
						CompileOK:     &t,
						CompileStderr: r.compileStderr,
						CheckStderr:   r.compileStderr,
						OOMKind:       "candidate_oom",
						ErrorStage:    "candidate_oom",
					})
				}
				f := false
				return true, json.NewEncoder(r.stdout).Encode(MeasureResult{
					SourceSHA256:  r.srcSHA,
					Correct:       false,
					CacheDir:      r.workCache,
					CompileOK:     &f,
					CompileStderr: r.compileStderr,
					PtxasRaw:      r.ptxasRaw,
					ErrorStage:    "compile",
				})
			}
			return false, fmt.Errorf("compile_cmd failed: %w (stderr=%s)", err, r.compileStderr)
		}
		sig, serr := stampArtifact(r.artifact, stampPath, cKey)
		if serr != nil {
			return false, serr
		}
		r.nativeSig = &sig
		t := true
		r.compileOK = &t
	}
	if r.nRegs == nil && r.sharedBytes == nil && r.nSpills == nil {
		if regs, _, spills, shared, sum := ExtractELFResourceSummary(r.artifact); sum != "" {
			r.nRegs, r.nSpills, r.sharedBytes = regs, spills, shared
			if r.ptxasRaw == "" {
				r.ptxasRaw = sum
			}
		}
	}
	return false, nil
}

func (r *cmdExec) snapshotThreads() int {
	threadsBefore := 0
	if r.spec.EnforceThreadGuard {
		if b, terr := probe.ReadProcessThreads(); terr == nil {
			threadsBefore = b
		}
	}
	return threadsBefore
}

// candidatePreflight optionally runs the candidate before the reference exists.
// done means a structured failure was already emitted.
func (r *singleRun) candidatePreflight() (done bool, err error) {
	if !r.spec.CandidateBeforeRef || len(r.spec.CandidatePreflightCmd) == 0 {
		return false, nil
	}
	_, pErr, err := r.runStep(r.spec.CandidatePreflightCmd, r.vars)
	if r.fatal(err) {
		return false, err
	}
	if err != nil {
		if r.spec.StructuredErrors {
			return true, json.NewEncoder(r.stdout).Encode(MeasureResult{
				SourceSHA256:    r.srcSHA,
				NativeSignature: r.nativeSig,
				Correct:         false,
				CacheDir:        r.workCache,
				CompileOK:       r.compileOK,
				CompileStderr:   r.compileStderr,
				CheckStderr:     boundDiag(pErr),
				ErrorStage:      "candidate_preflight",
			})
		}
		return false, fmt.Errorf("candidate_preflight_cmd failed: %w (stderr=%s)", err, boundDiag(pErr))
	}
	return false, nil
}

func (r *singleRun) ensureReference() error {
	if len(r.spec.ReferenceCmd) > 0 {
		return r.generateReference(r.refOut, r.vars)
	}
	if len(r.spec.ReferenceMultiCmd) == 0 {
		return nil
	}
	caseVars := func(int) map[string]string { return r.vars }
	return r.generateReferenceBatch(r.refDir, []int{*r.caseID}, caseVars, r.batchVars())
}

// batchVars binds a *_multi_cmd to this one case. --seed is the case's own seed, while
// batch commands take the base seed and derive seed+case themselves.
func (r *singleRun) batchVars() map[string]string {
	vars := maps.Clone(r.vars)
	vars["seed"] = strconv.Itoa(*r.seed - *r.caseID)
	return vars
}

// batchCheck reports that check_multi_cmd is the only correctness check of the spec.
func (r *singleRun) batchCheck() bool {
	return len(r.spec.CheckCmd) == 0 && len(r.spec.CheckMultiCmd) > 0
}

func (r *singleRun) wantsOracle() bool {
	if r.batchCheck() {
		return usesVar(r.spec.CheckMultiCmd, "oracle_dir")
	}
	return usesVar(r.spec.CheckCmd, "oracle_out")
}

func (r *singleRun) hasCheckGate() bool {
	return len(r.spec.CheckCmd) > 0 || r.batchCheck() || len(r.spec.SanitizerCmd) > 0
}

// prepareCheck locates the pass stamp. A passing check+sanitizer result is cached per native
// binary so timing processes do not re-validate the same binary 2*paired_procs times.
func (r *singleRun) prepareCheck() {
	binaryID := binaryIdentity(r.srcSHA, r.nativeSig)
	activeCheck := r.spec.CheckCmd
	if r.batchCheck() {
		activeCheck = r.spec.CheckMultiCmd
	}
	activeRef := r.spec.ReferenceCmd
	if len(activeRef) == 0 {
		activeRef = r.spec.ReferenceMultiCmd
	}
	r.checkStamp, r.oraclePath = checkStampPaths(r.evalStateDir, checkStampKey(binaryID, *r.caseID, *r.mode, *r.seed, r.checkFP, activeCheck, activeRef, r.spec.SanitizerCmd))
	if r.batchCheck() && r.wantsOracle() {
		scopedOracleDir := filepath.Join(oracleDirIn(r.evalStateDir), oracleScopeKey(binaryID, *r.mode, r.checkFP, activeCheck, activeRef, r.spec.SanitizerCmd))
		_ = os.MkdirAll(scopedOracleDir, 0o755)
		r.vars["oracle_dir"] = scopedOracleDir
		r.oraclePath = batchOraclePath(scopedOracleDir, *r.caseID, *r.seed)
	}
	r.vars["oracle_out"] = r.oraclePath
	if !r.spec.RecheckEveryMeasure && r.hasCheckGate() {
		if _, serr := os.Stat(r.checkStamp); serr == nil {
			r.checkCached = !r.wantsOracle() || nonEmptyFile(r.oraclePath)
		}
	}
	r.correct = true
}

// check runs the correctness check in a separate subprocess (capturing diagnostics).
func (r *singleRun) check() error {
	cmd, vars := r.spec.CheckCmd, r.vars
	if r.batchCheck() {
		if usesVar(r.spec.CheckMultiCmd, "oracle_out") {
			return errBatchOracleOut()
		}
		cmd, vars = r.spec.CheckMultiCmd, r.batchVars()
	}
	if len(cmd) == 0 || r.checkCached {
		return nil
	}
	wantsOracle := r.wantsOracle()
	if wantsOracle {
		_ = os.Remove(r.oraclePath) // a stale sample must not stand in for this run
	}
	kOut, kErr, err := r.runStep(cmd, vars)
	if n := parseCheckHotPathAllocs(kOut); n != nil {
		r.hotPathAllocs = n
	}
	if r.fatal(err) {
		return err
	}
	if err != nil {
		r.correct = false
		diag := stepDiag(kErr, kOut, err)
		r.errorStage = classifyCheckErrorStage(diag)
		r.checkStderr = diag
		return nil
	}
	if wantsOracle && !nonEmptyFile(r.oraclePath) {
		return errNoOracle(r.oraclePath)
	}
	return nil
}

// sanitize is the optional compute-sanitizer / memory-safety gate.
func (r *singleRun) sanitize() error {
	if !r.correct || len(r.spec.SanitizerCmd) == 0 {
		return nil
	}
	ok := true
	if !r.checkCached {
		sOut, sErr, err := r.runStep(r.spec.SanitizerCmd, r.vars)
		if r.fatal(err) {
			return err
		}
		r.sanitizerStderr = stepDiag(sErr, sOut, err)
		if ok = err == nil; !ok {
			r.correct = false
			r.errorStage = "sanitizer"
		}
	}
	r.sanitizerPassed = &ok
	return nil
}

func (r *singleRun) guardThreads(threadsBefore int) {
	if r.spec.EnforceThreadGuard && threadsBefore > 0 && r.correct {
		if _, leaked, reason := CheckThreadCountGuard(threadsBefore); leaked {
			r.correct = false
			r.errorStage = "thread_guard"
			if r.checkStderr != "" {
				r.checkStderr += "\n"
			}
			r.checkStderr += reason
		}
	}
}

// recordCheckOutcome writes the pass stamp and publishes the oracle sample path.
func (r *singleRun) recordCheckOutcome() {
	if r.correct && !r.checkCached && r.hasCheckGate() {
		writeCheckStamp(r.checkStamp)
	}
	if r.wantsOracle() {
		if nonEmptyFile(r.oraclePath) {
			r.oracleOut = r.oraclePath
		}
	}
}

// result is the check-phase payload; measure extends it with benchmark fields.
func (r *singleRun) result() MeasureResult {
	return MeasureResult{
		SourceSHA256:    r.srcSHA,
		NativeSignature: r.nativeSig,
		Correct:         r.correct,
		CacheDir:        r.workCache,
		CompileOK:       r.compileOK,
		CompileStderr:   r.compileStderr,
		CheckStderr:     r.checkStderr,
		SanitizerPassed: r.sanitizerPassed,
		SanitizerStderr: r.sanitizerStderr,
		PtxasRaw:        r.ptxasRaw,
		NRegs:           r.nRegs,
		NSpills:         r.nSpills,
		SharedBytes:     r.sharedBytes,
		HotPathAllocs:   r.hotPathAllocs,
		ErrorStage:      r.errorStage,
		ArtifactReused:  r.artifactReused,
		SharedArtifact:  len(r.spec.CompileCmd) > 0 && !usesVar(r.spec.CompileCmd, "case"),
		CheckCached:     r.checkCached,
		HarnessSHA256:   r.harnessSHA,
		OracleOutPath:   r.oracleOut,
	}
}
