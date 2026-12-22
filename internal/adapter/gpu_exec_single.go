package adapter

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

// singleRun carries one single-case preflight/measure invocation across its steps.
type singleRun struct {
	cmdExec
	action       string
	caseID, seed *int
	refDir       string
	refOut       string
	artifact     string
	vars         map[string]string
	guardCfg     HostGuardConfig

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

	// Benchmark step results.
	samplesUs       []float64
	flushes         int
	usedGraphReplay bool
	usedGraphReps   int
}

func runCmdAdapterSingle(specPath, action string, args []string, stdout io.Writer) error {
	r := &singleRun{cmdExec: cmdExec{stdout: stdout, specPath: specPath}, action: action}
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
	r.check()
	r.sanitize()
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
	if err := os.MkdirAll(refDir, 0o755); err != nil {
		return false, err
	}
	r.refDir = refDir
	return cleanupRefDir, nil
}

// prepareVars fixes artifact/reference paths, template vars and the subprocess env.
func (r *singleRun) prepareVars() error {
	r.artifact = filepath.Join(r.workCache, fmt.Sprintf("kernel_case_%d", *r.caseID))
	if len(r.spec.CompileCmd) > 0 && !compilePerCase(r.spec.CompileCmd) {
		// One binary serves every case: compile once per source instead of once per case.
		r.artifact = filepath.Join(r.workCache, "kernel_shared")
	}
	if err := r.loadHarnessAndTimeout(); err != nil {
		return err
	}
	r.refOut = filepath.Join(r.refDir, refFileName(*r.caseID, *r.mode, *r.seed))

	r.vars = map[string]string{
		"spec_dir":     filepath.Dir(mustAbs(r.specPath)),
		"source":       r.absSource,
		"source_sha":   r.srcSHA,
		"case":         strconv.Itoa(*r.caseID),
		"mode":         *r.mode,
		"seed":         strconv.Itoa(*r.seed),
		"cache_dir":    r.workCache,
		"artifact":     r.artifact,
		"ref_out":      r.refOut,
		"samples":      strconv.Itoa(*r.samples),
		"timing_mode":  *r.timingMode,
		"flush_bytes":  strconv.FormatInt(*r.flushBytes, 10),
		"device_index": strconv.Itoa(*r.deviceIndex),
	}

	allocOffsetBytes := 0
	if r.spec.ShiftingAllocSeed > 0 {
		allocOffsetBytes = shiftedAllocOffset(fmt.Sprintf("%d|%d|%d|%s", r.spec.ShiftingAllocSeed, *r.caseID, *r.seed, r.srcSHA))
	}
	r.vars["alloc_offset_bytes"] = strconv.Itoa(allocOffsetBytes)
	r.buildEnv(allocOffsetBytes)

	r.guardCfg = HostGuardConfig{
		MinFreeMemMB:     r.spec.MinFreeMemMB,
		MaxRunnableProcs: r.spec.MaxRunnableProcs,
	}
	return nil
}

func (r *singleRun) guardHost(phase string) error {
	if r.guardCfg.MinFreeMemMB > 0 || r.guardCfg.MaxRunnableProcs > 0 {
		if grep := CheckHostGuard(r.guardCfg); !grep.Passed {
			return fmt.Errorf("host guard blocked %s: %s", phase, strings.Join(grep.Reasons, "; "))
		}
	}
	return nil
}

// compile builds or reuses the artifact. done means a structured failure was already emitted.
func (r *singleRun) compile() (done bool, err error) {
	if len(r.spec.CompileCmd) == 0 {
		return false, nil
	}
	stampPath := r.artifact + ".karsi-stamp"
	cKey := compileCacheKey(r.srcSHA, *r.caseID, r.spec.CompileCmd)
	// Early error returns below leave the lock to process exit (adapter-cmd is short-lived).
	unlockCompile, lerr := lockCompile(r.artifact)
	if lerr != nil {
		return false, lerr
	}
	if sig, ok := reusableArtifactSig(r.artifact, stampPath, cKey); ok {
		r.nativeSig = &sig
		t := true
		r.compileOK = &t
		r.artifactReused = true
	}
	if !r.artifactReused {
		_, cErr, err := r.runStep(r.spec.CompileCmd, r.vars)
		r.compileStderr = boundDiag(cErr)
		lowStderr := strings.ToLower(r.compileStderr)
		if strings.Contains(lowStderr, "ptxas") ||
			strings.Contains(lowStderr, "vgpr") ||
			strings.Contains(lowStderr, "sgpr") ||
			strings.Contains(lowStderr, "agpr") ||
			strings.Contains(lowStderr, "mtreg") ||
			strings.Contains(lowStderr, "lds") ||
			strings.Contains(lowStderr, "scratch") ||
			strings.Contains(lowStderr, "registers") {
			r.ptxasRaw = r.compileStderr
		}
		if err != nil {
			if r.spec.StructuredErrors {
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
	unlockCompile()
	return false, nil
}

func (r *singleRun) snapshotThreads() int {
	threadsBefore := 0
	if r.spec.EnforceThreadGuard {
		if b, terr := probeReadProcessThreads(); terr == nil {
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
	if len(r.spec.ReferenceCmd) == 0 {
		return nil
	}
	refLockPath := r.refOut + ".lock"
	lf, lerr := os.OpenFile(refLockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if lerr != nil {
		return lerr
	}
	if err := syscall.Flock(int(lf.Fd()), syscall.LOCK_EX); err != nil {
		_ = lf.Close()
		return err
	}
	_, statErr := os.Stat(r.refOut)
	if statErr != nil {
		_, rErr, err := r.runStep(r.spec.ReferenceCmd, r.vars)
		if err != nil {
			_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
			_ = lf.Close()
			return fmt.Errorf("reference_cmd failed: %w (stderr=%s)", err, boundDiag(rErr))
		}
	}
	_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
	_ = lf.Close()
	return nil
}

// prepareCheck locates the pass stamp. A passing check+sanitizer result is cached per native
// binary so timing processes do not re-validate the same binary 2*paired_procs times.
func (r *singleRun) prepareCheck() {
	binaryID := binaryIdentity(r.srcSHA, r.nativeSig)
	r.checkStamp, r.oraclePath = checkStampPaths(r.workCache, checkStampKey(binaryID, *r.caseID, *r.mode, *r.seed, r.harnessSHA, r.spec.CheckCmd, r.spec.SanitizerCmd))
	r.vars["oracle_out"] = r.oraclePath
	if !r.spec.RecheckEveryMeasure && (len(r.spec.CheckCmd) > 0 || len(r.spec.SanitizerCmd) > 0) {
		if _, serr := os.Stat(r.checkStamp); serr == nil {
			r.checkCached = true
		}
	}
	r.correct = true
}

// check runs the correctness check in a separate subprocess (capturing diagnostics).
func (r *singleRun) check() {
	if len(r.spec.CheckCmd) > 0 && !r.checkCached {
		kOut, kErr, err := r.runStep(r.spec.CheckCmd, r.vars)
		if err != nil {
			r.correct = false
			r.errorStage = "check"
			r.checkStderr = stderrThenStdout(kErr, kOut)
		}
	}
}

// sanitize is the optional compute-sanitizer / memory-safety gate.
func (r *singleRun) sanitize() {
	if r.correct && len(r.spec.SanitizerCmd) > 0 && r.checkCached {
		ok := true
		r.sanitizerPassed = &ok
	}
	if r.correct && len(r.spec.SanitizerCmd) > 0 && !r.checkCached {
		sOut, sErr, err := r.runStep(r.spec.SanitizerCmd, r.vars)
		r.sanitizerStderr = stderrThenStdout(sErr, sOut)
		ok := (err == nil)
		r.sanitizerPassed = &ok
		if !ok {
			r.correct = false
			r.errorStage = "sanitizer"
		}
	}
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
	if r.correct && !r.checkCached && (len(r.spec.CheckCmd) > 0 || len(r.spec.SanitizerCmd) > 0) {
		writeCheckStamp(r.checkStamp)
	}
	if usesVar(r.spec.CheckCmd, "oracle_out") {
		if _, oerr := os.Stat(r.oraclePath); oerr == nil {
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
		ErrorStage:      r.errorStage,
		ArtifactReused:  r.artifactReused,
		CheckCached:     r.checkCached,
		HarnessSHA256:   r.harnessSHA,
		OracleOutPath:   r.oracleOut,
	}
}
