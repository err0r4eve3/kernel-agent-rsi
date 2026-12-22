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

// multiRun carries one multi-case preflight-multi/measure-multi invocation across its steps.
type multiRun struct {
	cmdExec
	action    string
	casesStr  *string
	seed      *int
	cases     []int
	refDir    string
	oracleDir string
	baseVars  map[string]string

	// Check and sanitizer step results, keyed by case ID.
	checkStamps        map[int]string
	checkCachedMap     map[int]bool
	oraclePaths        map[int]string
	uncached           []int
	correctMap         map[int]bool
	checkErrMap        map[int]string
	sanitizerPassedMap map[int]*bool
	sanitizerErrMap    map[int]string
}

func runCmdAdapterMulti(specPath, action string, args []string, stdout io.Writer) error {
	r := &multiRun{cmdExec: cmdExec{stdout: stdout, specPath: specPath}, action: action}
	if err := r.parse(args); err != nil {
		return err
	}
	if err := r.prepare(); err != nil {
		return err
	}

	// 1. Compile once (reusing existing kernel_shared + flock stamp).
	if done, err := r.compile(); done || err != nil {
		return err
	}

	// 2. Ensure per-case references exist (seed = baseSeed + caseID).
	if err := r.ensureReferences(); err != nil {
		return err
	}

	// 3. Check uncached cases, then sanitizer gate and pass stamps.
	r.prepareChecks()
	r.check()
	r.sanitize()
	r.writeStamps()

	if r.action == "preflight-multi" {
		results := map[string]MeasureResult{}
		for _, cid := range r.cases {
			results[strconv.Itoa(cid)] = r.result(cid)
		}
		return json.NewEncoder(r.stdout).Encode(map[string]any{"results": results})
	}
	return r.measure()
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
	return r.loadSpec()
}

// prepare resolves directories, the harness digest, the subprocess env and base template vars.
func (r *multiRun) prepare() error {
	if err := r.loadSource(); err != nil {
		return err
	}
	r.refDir = r.spec.RefCacheDir
	if r.refDir == "" {
		r.refDir = filepath.Join(filepath.Dir(r.workCache), "refs")
	}
	_ = os.MkdirAll(r.refDir, 0o755)
	r.oracleDir = filepath.Join(r.workCache, "oracles")
	_ = os.MkdirAll(r.oracleDir, 0o755)

	if err := r.loadHarnessAndTimeout(); err != nil {
		return err
	}
	allocOffsetBytes := 0
	if r.spec.ShiftingAllocSeed > 0 {
		allocOffsetBytes = shiftedAllocOffset(fmt.Sprintf("%d|%s|%d|%s", r.spec.ShiftingAllocSeed, *r.casesStr, *r.seed, r.srcSHA))
	}
	r.buildEnv(allocOffsetBytes)

	r.baseVars = map[string]string{
		"spec_dir":           filepath.Dir(mustAbs(r.specPath)),
		"source":             r.absSource,
		"source_sha":         r.srcSHA,
		"cases":              *r.casesStr,
		"mode":               *r.mode,
		"seed":               strconv.Itoa(*r.seed),
		"cache_dir":          r.workCache,
		"ref_dir":            r.refDir,
		"oracle_dir":         r.oracleDir,
		"samples":            strconv.Itoa(*r.samples),
		"timing_mode":        *r.timingMode,
		"flush_bytes":        strconv.FormatInt(*r.flushBytes, 10),
		"alloc_offset_bytes": strconv.Itoa(allocOffsetBytes),
		"device_index":       strconv.Itoa(*r.deviceIndex),
	}
	return nil
}

// compile builds or reuses the shared artifact. done means structured failures were already emitted.
func (r *multiRun) compile() (done bool, err error) {
	artifact := filepath.Join(r.workCache, "kernel_shared")
	r.baseVars["artifact"] = artifact
	if len(r.spec.CompileCmd) == 0 {
		return false, nil
	}
	stampPath := artifact + ".karsi-stamp"
	cKey := compileCacheKey(r.srcSHA, r.cases[0], r.spec.CompileCmd)
	unlock, lerr := lockCompile(artifact)
	if lerr != nil {
		return false, lerr
	}
	if sig, ok := reusableArtifactSig(artifact, stampPath, cKey); ok {
		r.nativeSig = &sig
		t := true
		r.compileOK = &t
		r.artifactReused = true
	}
	if !r.artifactReused {
		cVars := cloneVars(r.baseVars)
		cVars["case"] = strconv.Itoa(r.cases[0])
		_, cErr, err := r.runStep(r.spec.CompileCmd, cVars)
		r.compileStderr = boundDiag(cErr)
		if err != nil {
			unlock()
			if r.spec.StructuredErrors {
				return true, r.emitCompileFailure()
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
	unlock()
	return false, nil
}

func (r *multiRun) emitCompileFailure() error {
	f := false
	res := map[string]MeasureResult{}
	for _, cid := range r.cases {
		res[strconv.Itoa(cid)] = MeasureResult{
			SourceSHA256:  r.srcSHA,
			Correct:       false,
			CacheDir:      r.workCache,
			CompileOK:     &f,
			CompileStderr: r.compileStderr,
			ErrorStage:    "compile",
		}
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
	if len(r.spec.ReferenceCmd) == 0 {
		return nil
	}
	for _, cid := range r.cases {
		refOut := filepath.Join(r.refDir, refFileName(cid, *r.mode, *r.seed+cid))
		lf, lerr := os.OpenFile(refOut+".lock", os.O_CREATE|os.O_RDWR, 0o644)
		if lerr != nil {
			return lerr
		}
		_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_EX)
		if _, serr := os.Stat(refOut); serr != nil {
			_, rErr, err := r.runStep(r.spec.ReferenceCmd, r.caseVars(cid))
			if err != nil {
				_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
				_ = lf.Close()
				return fmt.Errorf("reference_cmd failed for case %d: %w (stderr=%s)", cid, err, boundDiag(rErr))
			}
		}
		_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
		_ = lf.Close()
	}
	return nil
}

// result is the check-phase payload for one case; measure extends it with benchmark fields.
func (r *multiRun) result(cid int) MeasureResult {
	errStage := ""
	if !r.correctMap[cid] {
		if r.sanitizerPassedMap[cid] != nil && !*r.sanitizerPassedMap[cid] {
			errStage = "sanitizer"
		} else {
			errStage = "check"
		}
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
		ErrorStage:      errStage,
		ArtifactReused:  r.artifactReused,
		CheckCached:     r.checkCachedMap[cid],
		HarnessSHA256:   r.harnessSHA,
	}
}
