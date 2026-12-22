package adapter

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// CmdAdapterSpec configures a pure-Go, process-isolated external GPU adapter
// (e.g. nvcc/CUDA, ROCm/HIP, Triton CLI) where compile, reference generation,
// correctness checking, and timing each run in separate OS process groups.
type CmdAdapterSpec struct {
	CompileCmd       []string `json:"compile_cmd,omitempty"`
	ReferenceCmd     []string `json:"reference_cmd,omitempty"`
	CheckCmd         []string `json:"check_cmd,omitempty"`
	CheckMultiCmd    []string `json:"check_multi_cmd,omitempty"`
	SanitizerCmd     []string `json:"sanitizer_cmd,omitempty"`
	BenchCmd           []string `json:"bench_cmd"`
	BenchMultiCmd      []string `json:"bench_multi_cmd,omitempty"`
	BenchGraphCmd      []string `json:"bench_graph_cmd,omitempty"`
	BenchGraphMultiCmd []string `json:"bench_graph_multi_cmd,omitempty"`
	GraphReplayReps    int      `json:"graph_replay_reps,omitempty"`
	GraphReplayCases   []int    `json:"graph_replay_cases,omitempty"`
	FlushCmd           []string `json:"flush_cmd,omitempty"`
	SandboxWrapper   []string `json:"sandbox_wrapper,omitempty"`
	RefCacheDir      string   `json:"ref_cache_dir,omitempty"`
	StructuredErrors bool     `json:"structured_errors,omitempty"`
	TimeoutSec       int      `json:"timeout_sec,omitempty"`
	IsolateEnv       []string `json:"isolate_env,omitempty"`
	MinFreeMemMB     int      `json:"min_free_mem_mb,omitempty"`
	MaxRunnableProcs int      `json:"max_runnable_procs,omitempty"`
	// HarnessFiles lists framework-owned files (check/bench drivers, tolerances, reference
	// data generators). Their combined SHA-256 is part of every check cache key and is
	// reported as harness_sha256, so the candidate cannot silently ship its own judge.
	HarnessFiles []string `json:"harness_files,omitempty"`
	// RecheckEveryMeasure restores the pre-v0.10 behaviour of re-running check_cmd and
	// sanitizer_cmd inside every timing process. Off by default: a passing check is cached
	// per (native binary, case, mode, seed, harness) and reused by later measure calls.
	RecheckEveryMeasure bool `json:"recheck_every_measure,omitempty"`
	// CandidateBeforeRef runs CandidatePreflightCmd (when set) before ReferenceCmd on ref cache miss,
	// preventing candidate code from reading residual reference outputs left in device memory.
	CandidateBeforeRef    bool     `json:"candidate_before_ref,omitempty"`
	CandidatePreflightCmd []string `json:"candidate_preflight_cmd,omitempty"`
	// ShiftingAllocSeed > 0 injects a deterministic 256B-aligned KARSI_ALLOC_OFFSET_BYTES per run
	// to defeat data_ptr() address-keyed memoization caches.
	ShiftingAllocSeed int `json:"shifting_alloc_seed,omitempty"`
	// EnforceThreadGuard snapshots process threads before/after candidate execution via internal/probe.
	EnforceThreadGuard bool `json:"enforce_thread_guard,omitempty"`
}

func graphReplayReps(spec CmdAdapterSpec) int {
	if spec.GraphReplayReps > 0 {
		return spec.GraphReplayReps
	}
	return 20
}

func caseAllowedForGraphReplay(spec CmdAdapterSpec, caseID int) bool {
	if len(spec.GraphReplayCases) == 0 {
		return true
	}
	for _, id := range spec.GraphReplayCases {
		if id == caseID {
			return true
		}
	}
	return false
}

// ShouldUseGraphReplay returns true ONLY in warm timing mode when a graph replay command
// is configured and the case is eligible. Cold timing strictly forbids graph replay.
func ShouldUseGraphReplay(spec CmdAdapterSpec, timingMode string, caseID int) bool {
	if strings.ToLower(strings.TrimSpace(timingMode)) != "warm" {
		return false
	}
	if len(spec.BenchGraphCmd) == 0 {
		return false
	}
	return caseAllowedForGraphReplay(spec, caseID)
}

// ShouldUseGraphReplayMulti returns true ONLY in warm timing mode when a multi-case graph
// replay command is configured and every case in the batch is eligible.
func ShouldUseGraphReplayMulti(spec CmdAdapterSpec, timingMode string, cases []int) bool {
	if strings.ToLower(strings.TrimSpace(timingMode)) != "warm" {
		return false
	}
	if len(spec.BenchGraphMultiCmd) == 0 || len(cases) == 0 {
		return false
	}
	for _, cid := range cases {
		if !caseAllowedForGraphReplay(spec, cid) {
			return false
		}
	}
	return true
}

// compilePerCase reports whether the compile command specializes on the case ID.
func compilePerCase(compileCmd []string) bool {
	for _, a := range compileCmd {
		if strings.Contains(a, "{case}") {
			return true
		}
	}
	return false
}

// HarnessDigest hashes framework-owned harness files in order. Missing files are an error:
// a spec that names a harness must be able to prove which harness judged the candidate.
func HarnessDigest(paths []string, baseDir string) (string, error) {
	if len(paths) == 0 {
		return "", nil
	}
	h := sha256.New()
	for _, p := range paths {
		if !filepath.IsAbs(p) && baseDir != "" {
			p = filepath.Join(baseDir, p)
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return "", fmt.Errorf("harness file %q: %w", p, err)
		}
		sum := sha256.Sum256(b)
		h.Write([]byte(filepath.Base(p)))
		h.Write([]byte{0})
		h.Write(sum[:])
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func checkStampKey(binaryID string, caseID int, mode string, seed int, harness string, checkCmd, sanCmd []string) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s|%d|%s|%d|%s|", binaryID, caseID, mode, seed, harness)
	for _, a := range checkCmd {
		h.Write([]byte(a))
		h.Write([]byte{0})
	}
	h.Write([]byte{1})
	for _, a := range sanCmd {
		h.Write([]byte(a))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

const maxDiagBytes = 8192

func boundDiag(b []byte) string {
	s := strings.TrimSpace(string(b))
	if len(s) > maxDiagBytes {
		return s[:maxDiagBytes] + "\n...[truncated]"
	}
	return s
}

func wrapSandbox(wrapper, cmd []string, vars map[string]string) []string {
	if len(wrapper) == 0 {
		return cmd
	}
	expanded := expandArgs(wrapper, vars)
	out := make([]string, 0, len(expanded)+len(cmd))
	out = append(out, expanded...)
	out = append(out, cmd...)
	return out
}

func compileCacheKey(srcSHA string, caseID int, compileCmd []string) string {
	h := sha256.New()
	h.Write([]byte(srcSHA))
	h.Write([]byte("|"))
	if compilePerCase(compileCmd) {
		h.Write([]byte(strconv.Itoa(caseID)))
	}
	h.Write([]byte("|"))
	for _, a := range compileCmd {
		h.Write([]byte(a))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func expandArgs(tmpl []string, vars map[string]string) []string {
	out := make([]string, len(tmpl))
	for i, part := range tmpl {
		s := part
		for k, v := range vars {
			s = strings.ReplaceAll(s, "{"+k+"}", v)
		}
		out[i] = s
	}
	return out
}

type benchOutput struct {
	SamplesUs       []float64 `json:"samples_us"`
	PreCallFlushes  *int      `json:"pre_call_flushes,omitempty"`
	NativeSignature *string   `json:"native_signature,omitempty"`
}

func parseBenchOutput(raw []byte) (benchOutput, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" {
		return benchOutput{}, fmt.Errorf("bench command produced empty stdout")
	}
	// Accept JSON object {"samples_us": [...], "pre_call_flushes": N?, "native_signature": "..."?},
	// JSON array [...], or whitespace-separated floats.
	if strings.HasPrefix(trimmed, "{") {
		var obj benchOutput
		if err := json.Unmarshal([]byte(trimmed), &obj); err != nil {
			return benchOutput{}, fmt.Errorf("parse bench JSON object: %w", err)
		}
		if len(obj.SamplesUs) == 0 {
			return benchOutput{}, fmt.Errorf("bench JSON object missing samples_us")
		}
		if obj.NativeSignature != nil {
			sig := strings.TrimSpace(*obj.NativeSignature)
			if sig == "" {
				obj.NativeSignature = nil
			} else {
				obj.NativeSignature = &sig
			}
		}
		return obj, nil
	}
	if strings.HasPrefix(trimmed, "[") {
		var arr []float64
		if err := json.Unmarshal([]byte(trimmed), &arr); err != nil {
			return benchOutput{}, fmt.Errorf("parse bench JSON array: %w", err)
		}
		if len(arr) == 0 {
			return benchOutput{}, fmt.Errorf("bench JSON array is empty")
		}
		return benchOutput{SamplesUs: arr}, nil
	}
	var vals []float64
	for _, tok := range strings.Fields(trimmed) {
		v, err := strconv.ParseFloat(tok, 64)
		if err != nil {
			return benchOutput{}, fmt.Errorf("parse bench float %q: %w", tok, err)
		}
		vals = append(vals, v)
	}
	if len(vals) == 0 {
		return benchOutput{}, fmt.Errorf("no timing samples parsed from bench stdout")
	}
	return benchOutput{SamplesUs: vals}, nil
}

// RunCmdAdapterCLI executes a process-isolated external GPU adapter defined by CmdAdapterSpec.
func RunCmdAdapterCLI(args []string, stdout io.Writer) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: adapter-cmd --spec <file> <preflight|measure> [flags]")
	}
	// Allow `--spec` either before or after the action subcommand.
	var specPath string
	var rest []string
	for i := 0; i < len(args); i++ {
		if args[i] == "--spec" && i+1 < len(args) {
			specPath = args[i+1]
			i++
			continue
		}
		if strings.HasPrefix(args[i], "--spec=") {
			specPath = strings.TrimPrefix(args[i], "--spec=")
			continue
		}
		rest = append(rest, args[i])
	}
	if len(rest) < 1 {
		return fmt.Errorf("missing action (preflight|measure)")
	}
	action := rest[0]
	if action == "preflight-multi" || action == "measure-multi" {
		return runCmdAdapterMulti(specPath, action, rest[1:], stdout)
	}
	if action != "preflight" && action != "measure" {
		return fmt.Errorf("unknown adapter-cmd action %q", action)
	}

	fs := flag.NewFlagSet("adapter-cmd "+action, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	source := fs.String("source", "", "source file path")
	caseID := fs.Int("case", 0, "case ID")
	mode := fs.String("mode", "public", "mode")
	seed := fs.Int("seed", 20260101, "seed")
	cacheDir := fs.String("cache-dir", "", "compilation cache dir")
	samples := fs.Int("samples", 10, "sample count")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "L2 flush bytes")
	monitorName := fs.String("monitor", "noop", "GPU monitor backend")
	deviceIndex := fs.Int("device-index", 0, "GPU device index")
	if err := fs.Parse(rest[1:]); err != nil {
		return err
	}
	if specPath == "" || *source == "" {
		return fmt.Errorf("--spec and --source are required")
	}

	specBytes, err := os.ReadFile(specPath)
	if err != nil {
		return err
	}
	var spec CmdAdapterSpec
	if err := json.Unmarshal(specBytes, &spec); err != nil {
		return fmt.Errorf("parse adapter spec: %w", err)
	}
	if len(spec.BenchCmd) == 0 {
		return fmt.Errorf("adapter spec bench_cmd must be nonempty")
	}

	absSource, err := filepath.Abs(*source)
	if err != nil {
		return err
	}
	srcSHA, err := SHA256File(absSource)
	if err != nil {
		return err
	}

	workCache := *cacheDir
	if workCache == "" {
		short := srcSHA
		if len(short) > 16 {
			short = short[:16]
		}
		tmp, err := os.MkdirTemp("", "karsi-cmd-cache-"+short+"-*")
		if err != nil {
			return err
		}
		workCache = tmp
	} else {
		if err := os.MkdirAll(workCache, 0o755); err != nil {
			return err
		}
		workCache, _ = filepath.Abs(workCache)
	}

	refDir := spec.RefCacheDir
	cleanupRefDir := false
	if refDir == "" {
		if *cacheDir != "" {
			refDir = filepath.Join(filepath.Dir(workCache), "refs")
		} else {
			tmpRef, rerr := os.MkdirTemp("", "karsi-ref-*")
			if rerr != nil {
				return rerr
			}
			refDir = tmpRef
			cleanupRefDir = true
		}
	}
	if err := os.MkdirAll(refDir, 0o755); err != nil {
		return err
	}
	if cleanupRefDir {
		defer os.RemoveAll(refDir)
	}

	artifact := filepath.Join(workCache, fmt.Sprintf("kernel_case_%d", *caseID))
	if len(spec.CompileCmd) > 0 && !compilePerCase(spec.CompileCmd) {
		// One binary serves every case: compile once per source instead of once per case.
		artifact = filepath.Join(workCache, "kernel_shared")
	}
	harnessSHA, herr := HarnessDigest(spec.HarnessFiles, filepath.Dir(specPath))
	if herr != nil {
		return herr
	}
	refOut := filepath.Join(refDir, fmt.Sprintf("ref_case_%d_%s_seed_%d.bin", *caseID, safeFileToken(*mode), *seed))

	timeout := time.Duration(spec.TimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = DefaultAdapterTimeout
	}

	vars := map[string]string{
		"spec_dir":     filepath.Dir(mustAbs(specPath)),
		"source":       absSource,
		"source_sha":   srcSHA,
		"case":         strconv.Itoa(*caseID),
		"mode":         *mode,
		"seed":         strconv.Itoa(*seed),
		"cache_dir":    workCache,
		"artifact":     artifact,
		"ref_out":      refOut,
		"samples":      strconv.Itoa(*samples),
		"timing_mode":  *timingMode,
		"flush_bytes":  strconv.FormatInt(*flushBytes, 10),
		"device_index": strconv.Itoa(*deviceIndex),
	}

	allocOffsetBytes := 0
	if spec.ShiftingAllocSeed > 0 {
		h := sha256.Sum256([]byte(fmt.Sprintf("%d|%d|%d|%s", spec.ShiftingAllocSeed, *caseID, *seed, srcSHA)))
		off := int(h[0])<<8 | int(h[1])
		// Align to 256 bytes and keep non-zero when shifting allocator is active.
		allocOffsetBytes = ((off % 65536) + 256) &^ 255
	}
	vars["alloc_offset_bytes"] = strconv.Itoa(allocOffsetBytes)

	env := append([]string{
		"KARSI_CACHE_DIR=" + workCache,
		"KARSI_DEVICE_INDEX=" + strconv.Itoa(*deviceIndex),
		"KARSI_ALLOC_OFFSET_BYTES=" + strconv.Itoa(allocOffsetBytes),
	}, spec.IsolateEnv...)

	// 1. Optional host resource guard before compile, then isolated compile step.
	guardCfg := HostGuardConfig{
		MinFreeMemMB:     spec.MinFreeMemMB,
		MaxRunnableProcs: spec.MaxRunnableProcs,
	}
	if guardCfg.MinFreeMemMB > 0 || guardCfg.MaxRunnableProcs > 0 {
		if grep := CheckHostGuard(guardCfg); !grep.Passed {
			return fmt.Errorf("host guard blocked compile: %s", strings.Join(grep.Reasons, "; "))
		}
	}

	var nativeSig *string
	var compileOK *bool
	var compileStderr string
	var ptxasRaw string
	artifactReused := false
	if len(spec.CompileCmd) > 0 {
		stampPath := artifact + ".karsi-stamp"
		cKey := compileCacheKey(srcSHA, *caseID, spec.CompileCmd)
		// Serialize compiles of the same artifact (multi-GPU pools may race on one source).
		compileLock, lerr := os.OpenFile(artifact+".lock", os.O_CREATE|os.O_RDWR, 0o644)
		if lerr != nil {
			return lerr
		}
		_ = syscall.Flock(int(compileLock.Fd()), syscall.LOCK_EX)
		// Early error returns below leave the lock to process exit (adapter-cmd is short-lived).
		unlockCompile := func() {
			_ = syscall.Flock(int(compileLock.Fd()), syscall.LOCK_UN)
			_ = compileLock.Close()
		}
		if stBytes, rerr := os.ReadFile(stampPath); rerr == nil {
			parts := strings.Split(strings.TrimSpace(string(stBytes)), "\n")
			if len(parts) == 2 && parts[0] == cKey {
				if sig, serr := NativeArtifactSignature(artifact); serr == nil && sig == parts[1] {
					nativeSig = &sig
					t := true
					compileOK = &t
					artifactReused = true
				}
			}
		}
		if !artifactReused {
			cArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.CompileCmd, vars), vars)
			cctx, ccancel := context.WithTimeout(context.Background(), timeout)
			_, cErr, err := runCmdWithProcessGroup(cctx, cArgs[0], cArgs[1:], env)
			ccancel()
			compileStderr = boundDiag(cErr)
			lowStderr := strings.ToLower(compileStderr)
			if strings.Contains(lowStderr, "ptxas") ||
				strings.Contains(lowStderr, "vgpr") ||
				strings.Contains(lowStderr, "sgpr") ||
				strings.Contains(lowStderr, "agpr") ||
				strings.Contains(lowStderr, "mtreg") ||
				strings.Contains(lowStderr, "lds") ||
				strings.Contains(lowStderr, "scratch") ||
				strings.Contains(lowStderr, "registers") {
				ptxasRaw = compileStderr
			}
			if err != nil {
				if spec.StructuredErrors {
					f := false
					return json.NewEncoder(stdout).Encode(MeasureResult{
						SourceSHA256:  srcSHA,
						Correct:       false,
						CacheDir:      workCache,
						CompileOK:     &f,
						CompileStderr: compileStderr,
						PtxasRaw:      ptxasRaw,
						ErrorStage:    "compile",
					})
				}
				return fmt.Errorf("compile_cmd failed: %w (stderr=%s)", err, compileStderr)
			}
			sig, serr := NativeArtifactSignature(artifact)
			if serr != nil {
				return fmt.Errorf("compile_cmd did not produce artifact %q: %w", artifact, serr)
			}
			_ = os.WriteFile(stampPath, []byte(cKey+"\n"+sig+"\n"), 0o644)
			nativeSig = &sig
			t := true
			compileOK = &t
		}
		unlockCompile()
	}

	// 1b. Optional candidate-before-reference preflight (anti residual-memory read) + thread guard snapshot.
	threadsBefore := 0
	if spec.EnforceThreadGuard {
		if b, terr := probeReadProcessThreads(); terr == nil {
			threadsBefore = b
		}
	}
	if spec.CandidateBeforeRef && len(spec.CandidatePreflightCmd) > 0 {
		pArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.CandidatePreflightCmd, vars), vars)
		pctx, pcancel := context.WithTimeout(context.Background(), timeout)
		_, pErr, err := runCmdWithProcessGroup(pctx, pArgs[0], pArgs[1:], env)
		pcancel()
		if err != nil {
			if spec.StructuredErrors {
				return json.NewEncoder(stdout).Encode(MeasureResult{
					SourceSHA256:    srcSHA,
					NativeSignature: nativeSig,
					Correct:         false,
					CacheDir:        workCache,
					CompileOK:       compileOK,
					CompileStderr:   compileStderr,
					CheckStderr:     boundDiag(pErr),
					ErrorStage:      "candidate_preflight",
				})
			}
			return fmt.Errorf("candidate_preflight_cmd failed: %w (stderr=%s)", err, boundDiag(pErr))
		}
	}

	// 2. Isolated reference generation (cached atomically under flock by case/mode/seed).
	if len(spec.ReferenceCmd) > 0 {
		refLockPath := refOut + ".lock"
		lf, lerr := os.OpenFile(refLockPath, os.O_CREATE|os.O_RDWR, 0o644)
		if lerr != nil {
			return lerr
		}
		if err := syscall.Flock(int(lf.Fd()), syscall.LOCK_EX); err != nil {
			_ = lf.Close()
			return err
		}
		_, statErr := os.Stat(refOut)
		if statErr != nil {
			rArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.ReferenceCmd, vars), vars)
			rctx, rcancel := context.WithTimeout(context.Background(), timeout)
			_, rErr, err := runCmdWithProcessGroup(rctx, rArgs[0], rArgs[1:], env)
			rcancel()
			if err != nil {
				_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
				_ = lf.Close()
				return fmt.Errorf("reference_cmd failed: %w (stderr=%s)", err, boundDiag(rErr))
			}
		}
		_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
		_ = lf.Close()
	}

	// 3. Isolated correctness check in a separate subprocess (capturing diagnostics).
	// A passing check+sanitizer result is cached per native binary so timing processes do
	// not re-validate the same binary 2*paired_procs times.
	binaryID := srcSHA
	if nativeSig != nil && *nativeSig != "" {
		binaryID = "native:" + *nativeSig
	}
	checkStamp := filepath.Join(workCache, "check-"+checkStampKey(binaryID, *caseID, *mode, *seed, harnessSHA, spec.CheckCmd, spec.SanitizerCmd)+".ok")
	oraclePath := strings.TrimSuffix(checkStamp, ".ok") + ".oracle.json"
	vars["oracle_out"] = oraclePath
	checkCached := false
	if !spec.RecheckEveryMeasure && (len(spec.CheckCmd) > 0 || len(spec.SanitizerCmd) > 0) {
		if _, serr := os.Stat(checkStamp); serr == nil {
			checkCached = true
		}
	}
	correct := true
	var checkStderr string
	var errorStage string
	if len(spec.CheckCmd) > 0 && !checkCached {
		kArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.CheckCmd, vars), vars)
		kctx, kcancel := context.WithTimeout(context.Background(), timeout)
		kOut, kErr, err := runCmdWithProcessGroup(kctx, kArgs[0], kArgs[1:], env)
		kcancel()
		if err != nil {
			correct = false
			errorStage = "check"
			combined := append(append([]byte{}, kErr...), '\n')
			combined = append(combined, kOut...)
			checkStderr = boundDiag(combined)
		}
	}

	// 3b. Optional compute-sanitizer / memory-safety gate.
	var sanitizerPassed *bool
	var sanitizerStderr string
	if correct && len(spec.SanitizerCmd) > 0 && checkCached {
		ok := true
		sanitizerPassed = &ok
	}
	if correct && len(spec.SanitizerCmd) > 0 && !checkCached {
		sArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.SanitizerCmd, vars), vars)
		sctx, scancel := context.WithTimeout(context.Background(), timeout)
		sOut, sErr, err := runCmdWithProcessGroup(sctx, sArgs[0], sArgs[1:], env)
		scancel()
		combined := append(append([]byte{}, sErr...), '\n')
		combined = append(combined, sOut...)
		sanitizerStderr = boundDiag(combined)
		ok := (err == nil)
		sanitizerPassed = &ok
		if !ok {
			correct = false
			errorStage = "sanitizer"
		}
	}

	if spec.EnforceThreadGuard && threadsBefore > 0 && correct {
		if _, leaked, reason := CheckThreadCountGuard(threadsBefore); leaked {
			correct = false
			errorStage = "thread_guard"
			if checkStderr != "" {
				checkStderr += "\n"
			}
			checkStderr += reason
		}
	}

	if correct && !checkCached && (len(spec.CheckCmd) > 0 || len(spec.SanitizerCmd) > 0) {
		_ = os.WriteFile(checkStamp, []byte(time.Now().UTC().Format(time.RFC3339)+"\n"), 0o644)
	}
	oracleOut := ""
	if usesVar(spec.CheckCmd, "oracle_out") {
		if _, oerr := os.Stat(oraclePath); oerr == nil {
			oracleOut = oraclePath
		}
	}

	if action == "preflight" || (!correct && spec.StructuredErrors) {
		return json.NewEncoder(stdout).Encode(MeasureResult{
			SourceSHA256:    srcSHA,
			NativeSignature: nativeSig,
			Correct:         correct,
			CacheDir:        workCache,
			CompileOK:       compileOK,
			CompileStderr:   compileStderr,
			CheckStderr:     checkStderr,
			SanitizerPassed: sanitizerPassed,
			SanitizerStderr: sanitizerStderr,
			PtxasRaw:        ptxasRaw,
			ErrorStage:      errorStage,
			ArtifactReused:  artifactReused,
			CheckCached:     checkCached,
			HarnessSHA256:   harnessSHA,
			OracleOutPath:   oracleOut,
		})
	}

	// 4. Optional host resource guard + isolated benchmark step with GPU utilization bracket.
	if guardCfg.MinFreeMemMB > 0 || guardCfg.MaxRunnableProcs > 0 {
		if grep := CheckHostGuard(guardCfg); !grep.Passed {
			return fmt.Errorf("host guard blocked bench: %s", strings.Join(grep.Reasons, "; "))
		}
	}
	mon, err := GetMonitor(*monitorName, *deviceIndex)
	if err != nil {
		return err
	}
	envProto := MakeEnvironmentProtocol(*monitorName)
	RecordEnvironmentTelemetry(envProto, mon, "before")
	hg := CheckHostGuard(guardCfg)
	envProto["host_guard_ok"] = hg.Passed
	if hg.FreeMemMB != nil {
		envProto["host_free_mem_mb"] = *hg.FreeMemMB
	}
	if hg.RunnableProcs != nil {
		envProto["host_runnable_procs"] = *hg.RunnableProcs
	}

	var samplesUs []float64
	flushes := 0
	usedGraphReplay := false
	usedGraphReps := 0
	if len(spec.FlushCmd) > 0 && *timingMode == "cold" {
		for i := 0; i < *samples; i++ {
			fArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.FlushCmd, vars), vars)
			fctx, fcancel := context.WithTimeout(context.Background(), timeout)
			_, fErr, err := runCmdWithProcessGroup(fctx, fArgs[0], fArgs[1:], env)
			fcancel()
			if err != nil {
				return fmt.Errorf("flush_cmd failed: %w (stderr=%s)", err, string(fErr))
			}
			flushes++

			bVars := map[string]string{}
			for k, v := range vars {
				bVars[k] = v
			}
			bVars["samples"] = "1"
			bArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.BenchCmd, bVars), bVars)
			bctx, bcancel := context.WithTimeout(context.Background(), timeout)
			bOut, bErr, err := runCmdWithProcessGroup(bctx, bArgs[0], bArgs[1:], env)
			bcancel()
			if err != nil {
				return fmt.Errorf("bench_cmd failed: %w (stderr=%s)", err, string(bErr))
			}
			parsed, perr := parseBenchOutput(bOut)
			if perr != nil {
				return perr
			}
			if nativeSig == nil && parsed.NativeSignature != nil {
				nativeSig = parsed.NativeSignature
			}
			samplesUs = append(samplesUs, parsed.SamplesUs[0])
		}
	} else {
		bVars := map[string]string{}
		for k, v := range vars {
			bVars[k] = v
		}
		benchTemplate := spec.BenchCmd
		if ShouldUseGraphReplay(spec, *timingMode, *caseID) {
			usedGraphReplay = true
			usedGraphReps = graphReplayReps(spec)
			bVars["graph_reps"] = strconv.Itoa(usedGraphReps)
			benchTemplate = spec.BenchGraphCmd
		}
		bArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(benchTemplate, bVars), bVars)
		bctx, bcancel := context.WithTimeout(context.Background(), timeout)
		bOut, bErr, err := runCmdWithProcessGroup(bctx, bArgs[0], bArgs[1:], env)
		bcancel()
		if err != nil {
			return fmt.Errorf("bench_cmd failed: %w (stderr=%s)", err, string(bErr))
		}
		parsed, perr := parseBenchOutput(bOut)
		if perr != nil {
			return perr
		}
		if nativeSig == nil && parsed.NativeSignature != nil {
			nativeSig = parsed.NativeSignature
		}
		samplesUs = parsed.SamplesUs
		// Never fabricate cold pre_call_flushes when no flush_cmd ran:
		// accept only an explicit proof count reported by bench_cmd JSON stdout.
		if *timingMode == "cold" && parsed.PreCallFlushes != nil {
			flushes = *parsed.PreCallFlushes
		}
	}

	RecordEnvironmentTelemetry(envProto, mon, "after")

	var coldProto map[string]any
	if *timingMode == "cold" {
		coldProto = map[string]any{
			"schema":           ColdSchema,
			"flush_bytes":      *flushBytes,
			"samples":          len(samplesUs),
			"pre_call_flushes": flushes,
			"aggregation":      "median",
		}
	}

	return json.NewEncoder(stdout).Encode(MeasureResult{
		SourceSHA256:        srcSHA,
		NativeSignature:     nativeSig,
		Correct:             correct,
		SamplesUs:           samplesUs,
		MedianUs:            medianFloat64(samplesUs),
		ColdProtocol:        coldProto,
		GraphReplay:         usedGraphReplay,
		GraphReplayReps:     usedGraphReps,
		EnvironmentProtocol: envProto,
		CacheDir:            workCache,
		CompileOK:           compileOK,
		CompileStderr:       compileStderr,
		CheckStderr:         checkStderr,
		SanitizerPassed:     sanitizerPassed,
		SanitizerStderr:     sanitizerStderr,
		PtxasRaw:            ptxasRaw,
		ErrorStage:          errorStage,
		ArtifactReused:      artifactReused,
		CheckCached:         checkCached,
		HarnessSHA256:       harnessSHA,
		OracleOutPath:       oracleOut,
	})
}

func usesVar(tmpl []string, name string) bool {
	for _, a := range tmpl {
		if strings.Contains(a, "{"+name+"}") {
			return true
		}
	}
	return false
}

func safeFileToken(s string) string {
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "default"
	}
	return b.String()
}

func runCmdAdapterMulti(specPath, action string, args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("adapter-cmd "+action, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	source := fs.String("source", "", "source file path")
	casesStr := fs.String("cases", "", "comma-separated case IDs")
	mode := fs.String("mode", "public", "mode")
	seed := fs.Int("seed", 20260101, "base seed (each case uses seed+case)")
	cacheDir := fs.String("cache-dir", "", "compilation cache dir")
	samples := fs.Int("samples", 10, "sample count")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "L2 flush bytes")
	monitorName := fs.String("monitor", "noop", "GPU monitor backend")
	deviceIndex := fs.Int("device-index", 0, "GPU device index")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if specPath == "" || *source == "" || *casesStr == "" {
		return fmt.Errorf("--spec, --source, and --cases are required for %s", action)
	}
	var cases []int
	for _, tok := range strings.Split(*casesStr, ",") {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		n, err := strconv.Atoi(tok)
		if err != nil {
			return fmt.Errorf("invalid case %q: %w", tok, err)
		}
		cases = append(cases, n)
	}
	if len(cases) == 0 {
		return fmt.Errorf("empty --cases list")
	}

	specBytes, err := os.ReadFile(specPath)
	if err != nil {
		return err
	}
	var spec CmdAdapterSpec
	if err := json.Unmarshal(specBytes, &spec); err != nil {
		return fmt.Errorf("parse adapter spec: %w", err)
	}

	absSource, err := filepath.Abs(*source)
	if err != nil {
		return err
	}
	srcSHA, err := SHA256File(absSource)
	if err != nil {
		return err
	}
	workCache := *cacheDir
	if workCache == "" {
		short := srcSHA
		if len(short) > 16 {
			short = short[:16]
		}
		tmp, err := os.MkdirTemp("", "karsi-cmd-cache-"+short+"-*")
		if err != nil {
			return err
		}
		workCache = tmp
	} else {
		if err := os.MkdirAll(workCache, 0o755); err != nil {
			return err
		}
		workCache, _ = filepath.Abs(workCache)
	}
	refDir := spec.RefCacheDir
	if refDir == "" {
		refDir = filepath.Join(filepath.Dir(workCache), "refs")
	}
	_ = os.MkdirAll(refDir, 0o755)
	oracleDir := filepath.Join(workCache, "oracles")
	_ = os.MkdirAll(oracleDir, 0o755)

	harnessSHA, herr := HarnessDigest(spec.HarnessFiles, filepath.Dir(specPath))
	if herr != nil {
		return herr
	}
	timeout := time.Duration(spec.TimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = DefaultAdapterTimeout
	}
	allocOffsetBytes := 0
	if spec.ShiftingAllocSeed > 0 {
		h := sha256.Sum256([]byte(fmt.Sprintf("%d|%s|%d|%s", spec.ShiftingAllocSeed, *casesStr, *seed, srcSHA)))
		off := int(h[0])<<8 | int(h[1])
		// Align to 256 bytes and keep non-zero when shifting allocator is active.
		allocOffsetBytes = ((off % 65536) + 256) &^ 255
	}

	env := append([]string{
		"KARSI_CACHE_DIR=" + workCache,
		"KARSI_DEVICE_INDEX=" + strconv.Itoa(*deviceIndex),
		"KARSI_ALLOC_OFFSET_BYTES=" + strconv.Itoa(allocOffsetBytes),
	}, spec.IsolateEnv...)

	baseVars := map[string]string{
		"spec_dir":           filepath.Dir(mustAbs(specPath)),
		"source":             absSource,
		"source_sha":         srcSHA,
		"cases":              *casesStr,
		"mode":               *mode,
		"seed":               strconv.Itoa(*seed),
		"cache_dir":          workCache,
		"ref_dir":            refDir,
		"oracle_dir":         oracleDir,
		"samples":            strconv.Itoa(*samples),
		"timing_mode":        *timingMode,
		"flush_bytes":        strconv.FormatInt(*flushBytes, 10),
		"alloc_offset_bytes": strconv.Itoa(allocOffsetBytes),
		"device_index": strconv.Itoa(*deviceIndex),
	}

	// 1. Compile once (reusing existing kernel_shared + flock stamp).
	var nativeSig *string
	var compileOK *bool
	var compileStderr, ptxasRaw string
	artifactReused := false
	artifact := filepath.Join(workCache, "kernel_shared")
	baseVars["artifact"] = artifact
	if len(spec.CompileCmd) > 0 {
		stampPath := artifact + ".karsi-stamp"
		cKey := compileCacheKey(srcSHA, cases[0], spec.CompileCmd)
		compileLock, lerr := os.OpenFile(artifact+".lock", os.O_CREATE|os.O_RDWR, 0o644)
		if lerr != nil {
			return lerr
		}
		_ = syscall.Flock(int(compileLock.Fd()), syscall.LOCK_EX)
		unlock := func() {
			_ = syscall.Flock(int(compileLock.Fd()), syscall.LOCK_UN)
			_ = compileLock.Close()
		}
		if stBytes, rerr := os.ReadFile(stampPath); rerr == nil {
			parts := strings.Split(strings.TrimSpace(string(stBytes)), "\n")
			if len(parts) == 2 && parts[0] == cKey {
				if sig, serr := NativeArtifactSignature(artifact); serr == nil && sig == parts[1] {
					nativeSig = &sig
					t := true
					compileOK = &t
					artifactReused = true
				}
			}
		}
		if !artifactReused {
			cVars := map[string]string{}
			for k, v := range baseVars {
				cVars[k] = v
			}
			cVars["case"] = strconv.Itoa(cases[0])
			cArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.CompileCmd, cVars), cVars)
			cctx, ccancel := context.WithTimeout(context.Background(), timeout)
			_, cErr, err := runCmdWithProcessGroup(cctx, cArgs[0], cArgs[1:], env)
			ccancel()
			compileStderr = boundDiag(cErr)
			if err != nil {
				unlock()
				if spec.StructuredErrors {
					f := false
					res := map[string]MeasureResult{}
					for _, cid := range cases {
						res[strconv.Itoa(cid)] = MeasureResult{
							SourceSHA256:  srcSHA,
							Correct:       false,
							CacheDir:      workCache,
							CompileOK:     &f,
							CompileStderr: compileStderr,
							ErrorStage:    "compile",
						}
					}
					return json.NewEncoder(stdout).Encode(map[string]any{"results": res})
				}
				return fmt.Errorf("compile_cmd failed: %w (stderr=%s)", err, compileStderr)
			}
			sig, serr := NativeArtifactSignature(artifact)
			if serr != nil {
				unlock()
				return fmt.Errorf("compile_cmd did not produce artifact %q: %w", artifact, serr)
			}
			_ = os.WriteFile(stampPath, []byte(cKey+"\n"+sig+"\n"), 0o644)
			nativeSig = &sig
			t := true
			compileOK = &t
		}
		unlock()
	}

	// 2. Ensure per-case references exist (seed = baseSeed + caseID).
	if len(spec.ReferenceCmd) > 0 {
		for _, cid := range cases {
			cSeed := *seed + cid
			refOut := filepath.Join(refDir, fmt.Sprintf("ref_case_%d_%s_seed_%d.bin", cid, safeFileToken(*mode), cSeed))
			lf, lerr := os.OpenFile(refOut+".lock", os.O_CREATE|os.O_RDWR, 0o644)
			if lerr != nil {
				return lerr
			}
			_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_EX)
			if _, serr := os.Stat(refOut); serr != nil {
				rVars := map[string]string{}
				for k, v := range baseVars {
					rVars[k] = v
				}
				rVars["case"] = strconv.Itoa(cid)
				rVars["seed"] = strconv.Itoa(cSeed)
				rVars["ref_out"] = refOut
				rArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.ReferenceCmd, rVars), rVars)
				rctx, rcancel := context.WithTimeout(context.Background(), timeout)
				_, rErr, err := runCmdWithProcessGroup(rctx, rArgs[0], rArgs[1:], env)
				rcancel()
				if err != nil {
					_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
					_ = lf.Close()
					return fmt.Errorf("reference_cmd failed for case %d: %w (stderr=%s)", cid, err, boundDiag(rErr))
				}
			}
			_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
			_ = lf.Close()
		}
	}

	// 3. Check uncached cases (one check_multi_cmd subprocess if configured).
	binaryID := srcSHA
	if nativeSig != nil && *nativeSig != "" {
		binaryID = "native:" + *nativeSig
	}
	checkStamps := map[int]string{}
	checkCachedMap := map[int]bool{}
	oraclePaths := map[int]string{}
	var uncached []int
	for _, cid := range cases {
		cSeed := *seed + cid
		stamp := filepath.Join(workCache, "check-"+checkStampKey(binaryID, cid, *mode, cSeed, harnessSHA, spec.CheckCmd, spec.SanitizerCmd)+".ok")
		checkStamps[cid] = stamp
		oraclePaths[cid] = strings.TrimSuffix(stamp, ".ok") + ".oracle.json"
		cached := false
		if !spec.RecheckEveryMeasure && (len(spec.CheckCmd) > 0 || len(spec.CheckMultiCmd) > 0 || len(spec.SanitizerCmd) > 0) {
			if _, serr := os.Stat(stamp); serr == nil {
				cached = true
			}
		}
		checkCachedMap[cid] = cached
		if !cached {
			uncached = append(uncached, cid)
		}
	}
	correctMap := map[int]bool{}
	checkErrMap := map[int]string{}
	sanitizerPassedMap := map[int]*bool{}
	sanitizerErrMap := map[int]string{}
	for _, cid := range cases {
		correctMap[cid] = true
		if checkCachedMap[cid] && len(spec.SanitizerCmd) > 0 {
			ok := true
			sanitizerPassedMap[cid] = &ok
		}
	}
	if len(uncached) > 0 && len(spec.CheckMultiCmd) > 0 {
		uParts := make([]string, len(uncached))
		for i, c := range uncached {
			uParts[i] = strconv.Itoa(c)
		}
		kVars := map[string]string{}
		for k, v := range baseVars {
			kVars[k] = v
		}
		kVars["cases"] = strings.Join(uParts, ",")
		kArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.CheckMultiCmd, kVars), kVars)
		kctx, kcancel := context.WithTimeout(context.Background(), timeout)
		kOut, kErr, err := runCmdWithProcessGroup(kctx, kArgs[0], kArgs[1:], env)
		kcancel()
		if err != nil {
			diag := boundDiag(append(append([]byte{}, kErr...), kOut...))
			for _, cid := range uncached {
				correctMap[cid] = false
				checkErrMap[cid] = diag
			}
		}
	} else if len(uncached) > 0 && len(spec.CheckCmd) > 0 {
		for _, cid := range uncached {
			cSeed := *seed + cid
			kVars := map[string]string{}
			for k, v := range baseVars {
				kVars[k] = v
			}
			kVars["case"] = strconv.Itoa(cid)
			kVars["seed"] = strconv.Itoa(cSeed)
			kVars["ref_out"] = filepath.Join(refDir, fmt.Sprintf("ref_case_%d_%s_seed_%d.bin", cid, safeFileToken(*mode), cSeed))
			kVars["oracle_out"] = oraclePaths[cid]
			kArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.CheckCmd, kVars), kVars)
			kctx, kcancel := context.WithTimeout(context.Background(), timeout)
			kOut, kErr, err := runCmdWithProcessGroup(kctx, kArgs[0], kArgs[1:], env)
			kcancel()
			if err != nil {
				correctMap[cid] = false
				checkErrMap[cid] = boundDiag(append(append([]byte{}, kErr...), kOut...))
			}
		}
	}

	// 3b. Optional compute-sanitizer / memory-safety gate per uncached passing case.
	if len(uncached) > 0 && len(spec.SanitizerCmd) > 0 {
		for _, cid := range uncached {
			if !correctMap[cid] {
				continue
			}
			cSeed := *seed + cid
			sVars := map[string]string{}
			for k, v := range baseVars {
				sVars[k] = v
			}
			sVars["case"] = strconv.Itoa(cid)
			sVars["seed"] = strconv.Itoa(cSeed)
			sVars["ref_out"] = filepath.Join(refDir, fmt.Sprintf("ref_case_%d_%s_seed_%d.bin", cid, safeFileToken(*mode), cSeed))
			sVars["oracle_out"] = oraclePaths[cid]
			sArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(spec.SanitizerCmd, sVars), sVars)
			sctx, scancel := context.WithTimeout(context.Background(), timeout)
			sOut, sErr, err := runCmdWithProcessGroup(sctx, sArgs[0], sArgs[1:], env)
			scancel()
			combined := append(append([]byte{}, sErr...), '\n')
			combined = append(combined, sOut...)
			sanitizerErrMap[cid] = boundDiag(combined)
			ok := (err == nil)
			sanitizerPassedMap[cid] = &ok
			if !ok {
				correctMap[cid] = false
			}
		}
	}

	if len(spec.CheckCmd) > 0 || len(spec.CheckMultiCmd) > 0 || len(spec.SanitizerCmd) > 0 {
		for _, cid := range uncached {
			if correctMap[cid] {
				_ = os.WriteFile(checkStamps[cid], []byte(time.Now().UTC().Format(time.RFC3339)+"\n"), 0o644)
			}
		}
	}

	results := map[string]MeasureResult{}
	if action == "preflight-multi" {
		for _, cid := range cases {
			errStage := ""
			if !correctMap[cid] {
				if sanitizerPassedMap[cid] != nil && !*sanitizerPassedMap[cid] {
					errStage = "sanitizer"
				} else {
					errStage = "check"
				}
			}
			results[strconv.Itoa(cid)] = MeasureResult{
				SourceSHA256:    srcSHA,
				NativeSignature: nativeSig,
				Correct:         correctMap[cid],
				CacheDir:        workCache,
				CompileOK:       compileOK,
				CompileStderr:   compileStderr,
				CheckStderr:     checkErrMap[cid],
				SanitizerPassed: sanitizerPassedMap[cid],
				SanitizerStderr: sanitizerErrMap[cid],
				PtxasRaw:        ptxasRaw,
				ErrorStage:      errStage,
				ArtifactReused:  artifactReused,
				CheckCached:     checkCachedMap[cid],
				HarnessSHA256:   harnessSHA,
			}
		}
		return json.NewEncoder(stdout).Encode(map[string]any{"results": results})
	}

	// 4. Isolated multi-case benchmark (ONE fresh subprocess for all cases in this ABBA slot).
	mon, err := GetMonitor(*monitorName, *deviceIndex)
	if err != nil {
		return err
	}
	envProto := MakeEnvironmentProtocol(*monitorName)
	RecordEnvironmentTelemetry(envProto, mon, "before")
	bTemplate := spec.BenchMultiCmd
	usedGraphReplay := false
	usedGraphReps := 0
	if ShouldUseGraphReplayMulti(spec, *timingMode, cases) {
		usedGraphReplay = true
		usedGraphReps = graphReplayReps(spec)
		baseVars["graph_reps"] = strconv.Itoa(usedGraphReps)
		bTemplate = spec.BenchGraphMultiCmd
	}
	bArgs := wrapSandbox(spec.SandboxWrapper, expandArgs(bTemplate, baseVars), baseVars)
	bctx, bcancel := context.WithTimeout(context.Background(), timeout)
	bOut, bErr, err := runCmdWithProcessGroup(bctx, bArgs[0], bArgs[1:], env)
	bcancel()
	if err != nil {
		return fmt.Errorf("bench_multi_cmd failed: %w (stderr=%s)", err, boundDiag(bErr))
	}
	RecordEnvironmentTelemetry(envProto, mon, "after")

	var multiParsed struct {
		Cases map[string]benchOutput `json:"cases"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(bOut))), &multiParsed); err != nil {
		return fmt.Errorf("parse bench_multi_cmd JSON: %w (raw=%s)", err, boundDiag(bOut))
	}
	for _, cid := range cases {
		key := strconv.Itoa(cid)
		bo, ok := multiParsed.Cases[key]
		if !ok || len(bo.SamplesUs) == 0 {
			return fmt.Errorf("bench_multi_cmd missing samples_us for case %d", cid)
		}
		flushes := 0
		if *timingMode == "cold" && bo.PreCallFlushes != nil {
			flushes = *bo.PreCallFlushes
		}
		var coldProto map[string]any
		if *timingMode == "cold" {
			coldProto = map[string]any{
				"schema":           ColdSchema,
				"flush_bytes":      *flushBytes,
				"samples":          len(bo.SamplesUs),
				"pre_call_flushes": flushes,
				"aggregation":      "median",
			}
		}
		errStage := ""
		if !correctMap[cid] {
			if sanitizerPassedMap[cid] != nil && !*sanitizerPassedMap[cid] {
				errStage = "sanitizer"
			} else {
				errStage = "check"
			}
		}
		results[key] = MeasureResult{
			SourceSHA256:        srcSHA,
			NativeSignature:     nativeSig,
			Correct:             correctMap[cid],
			SamplesUs:           bo.SamplesUs,
			MedianUs:            medianFloat64(bo.SamplesUs),
			ColdProtocol:        coldProto,
			EnvironmentProtocol: envProto,
			CacheDir:            workCache,
			CompileOK:           compileOK,
			CompileStderr:       compileStderr,
			CheckStderr:         checkErrMap[cid],
			SanitizerPassed:     sanitizerPassedMap[cid],
			SanitizerStderr:     sanitizerErrMap[cid],
			PtxasRaw:            ptxasRaw,
			ErrorStage:          errStage,
			ArtifactReused:      artifactReused,
			CheckCached:         checkCachedMap[cid],
			HarnessSHA256:       harnessSHA,
			GraphReplay:         usedGraphReplay,
			GraphReplayReps:     usedGraphReps,
		}
	}
	return json.NewEncoder(stdout).Encode(map[string]any{"results": results})
}
