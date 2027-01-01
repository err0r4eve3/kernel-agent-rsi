package adapter

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// cmdFlags are the adapter-cmd flags common to single-case and multi-case actions.
type cmdFlags struct {
	source, cacheDir, timingMode, monitor, mode *string
	samples, deviceIndex                        *int
	flushBytes                                  *int64
	ablate                                      *bool
}

func registerCmdFlags(fs *flag.FlagSet) cmdFlags {
	return cmdFlags{
		source:      fs.String("source", "", "source file path"),
		mode:        fs.String("mode", "public", "mode"),
		cacheDir:    fs.String("cache-dir", "", "compilation cache dir"),
		samples:     fs.Int("samples", 10, "sample count"),
		timingMode:  fs.String("timing-mode", "cold", "cold|warm"),
		flushBytes:  fs.Int64("flush-bytes", 256<<20, "L2 flush bytes"),
		monitor:     fs.String("monitor", "noop", "GPU monitor backend"),
		deviceIndex: fs.Int("device-index", 0, "GPU device index"),
		ablate:      fs.Bool("ablate", false, "time a deliberately incomplete kernel: skip the reference, the check and the sanitizer"),
	}
}

// normalizeTimingMode reads an unset mode as cold, so {timing_mode} and the cold receipt agree.
func (f cmdFlags) normalizeTimingMode() {
	if *f.timingMode == "" {
		*f.timingMode = "cold"
	}
}

// cmdExec is the per-invocation state shared by the single-case and multi-case step functions.
type cmdExec struct {
	cmdFlags
	ctx          context.Context // canceled by SIGTERM/SIGINT
	guardCfg     HostGuardConfig
	buildFP      string // spec inputs that change the built artifact
	checkFP      string // spec inputs that change the check verdict
	refFP        string // spec inputs that change the reference output
	stdout       io.Writer
	specPath     string
	spec         CmdAdapterSpec
	absSource    string
	srcSHA       string
	workCache    string
	evalStateDir string
	harnessSHA   string
	timeout      time.Duration
	env          []string
	truncated    bool // the last step's stdout exceeded the capture limit
	timedOut     bool // a step ran into its time limit

	// Compile step results.
	nativeSig      *string
	compileOK      *bool
	compileStderr  string
	ptxasRaw       string
	nRegs          *int
	nSpills        *int
	sharedBytes    *int64
	artifactReused bool
}

func (e *cmdExec) loadSpec() error {
	specBytes, err := os.ReadFile(e.specPath)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(specBytes, &e.spec); err != nil {
		return fmt.Errorf("parse adapter spec: %w", err)
	}
	return nil
}

// loadSource resolves the candidate source, its digest and the work cache directory.
func (e *cmdExec) loadSource() error {
	absSource, err := filepath.Abs(*e.source)
	if err != nil {
		return err
	}
	srcSHA, err := proc.SHA256File(absSource)
	if err != nil {
		return err
	}
	workCache, err := resolveWorkCache(*e.cacheDir, srcSHA)
	if err != nil {
		return err
	}
	e.absSource, e.srcSHA, e.workCache = absSource, srcSHA, workCache
	return nil
}

func (e *cmdExec) loadHarnessAndTimeout() error {
	harnessSHA, herr := HarnessDigest(e.spec.HarnessFiles, filepath.Dir(e.specPath))
	if herr != nil {
		return setupf("%w", herr)
	}
	e.harnessSHA = harnessSHA
	s := &e.spec
	buildFiles, err := e.commandFilesDigest(s.SandboxWrapper, s.CompileCmd)
	if err != nil {
		return err
	}
	e.buildFP = fingerprint(filepath.Dir(mustAbs(e.specPath)), harnessSHA, s.IsolateEnv, s.SandboxWrapper, buildFiles)
	refFiles, err := e.commandFilesDigest(s.SandboxWrapper, s.ReferenceCmd, s.ReferenceMultiCmd)
	if err != nil {
		return err
	}
	checkFiles, err := e.commandFilesDigest(s.SandboxWrapper, s.ReferenceCmd, s.ReferenceMultiCmd, s.CheckCmd, s.CheckMultiCmd, s.SanitizerCmd)
	if err != nil {
		return err
	}
	e.refFP = fingerprint(e.buildFP, s.ReferenceCmd, s.ReferenceMultiCmd, refFiles)
	e.checkFP = fingerprint(e.buildFP, s.CompileCmd, s.ReferenceCmd, s.ReferenceMultiCmd, s.CheckMultiCmd, checkFiles)
	e.guardCfg = HostGuardConfig{MinFreeMemMB: s.MinFreeMemMB, MaxRunnableProcs: s.MaxRunnableProcs}
	e.timeout = time.Duration(s.TimeoutSec) * time.Second
	if e.timeout <= 0 {
		e.timeout = DefaultAdapterTimeout
	}
	return nil
}

// commandFilesDigest hashes the existing input files that cmds name, so an edited script changes
// the identity even when harness_files omits it. Placeholder paths and the candidate are left out.
func (e *cmdExec) commandFilesDigest(cmds ...[]string) (string, error) {
	// Relative arguments may be meant against the spec dir or the working directory.
	files, _ := CommandFiles(filepath.Dir(mustAbs(e.specPath)), cmds...)
	cwdFiles, _ := CommandFiles(mustAbs("."), cmds...)
	files = append(files, cwdFiles...)
	slices.Sort(files)
	files = slices.DeleteFunc(slices.Compact(files), func(p string) bool { return p == e.absSource || !isCommandInput(p) })
	var parts []string
	for _, p := range files {
		sum, err := proc.SHA256File(p) // streamed: reference data can be large
		if err != nil {
			return "", setupf("command input %q: %w", p, err)
		}
		parts = append(parts, filepath.Base(p), sum)
	}
	return fingerprint(parts), nil
}

// isCommandInput tells scripts, programs and data a command reads from files it may write,
// such as logs and counters: hashing those would change the identity on every run.
func isCommandInput(path string) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".h", ".hpp", ".cuh", ".inc", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".csv", ".npy", ".npz", ".pt", ".bin", ".safetensors", ".so":
		return true
	}
	if isSealableScriptExt(filepath.Ext(path)) {
		return true
	}
	if st, err := os.Stat(path); err == nil && st.Mode().Perm()&0o111 != 0 {
		return true
	}
	return hasShebang(path)
}

func hasShebang(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	head := make([]byte, 2)
	_, err = io.ReadFull(f, head)
	return err == nil && string(head) == "#!"
}

// refCacheDirFor keys generated references by everything that produces them.
func (e *cmdExec) refCacheDirFor(base string, activeRefCmd []string) string {
	if len(e.spec.ReferenceCmd) == 0 && len(e.spec.ReferenceMultiCmd) == 0 {
		return base // references are provided by the user
	}
	dirFP := e.refFP
	if len(e.spec.ReferenceCmd) > 0 && len(e.spec.ReferenceMultiCmd) > 0 && len(activeRefCmd) > 0 {
		dirFP = fingerprint(e.refFP, activeRefCmd)
	}
	return filepath.Join(base, "v3-"+dirFP[:16])
}

func (e *cmdExec) guardHost(phase string) error {
	if e.guardCfg.MinFreeMemMB > 0 || e.guardCfg.MaxRunnableProcs > 0 {
		if rep := CheckHostGuard(e.guardCfg); !rep.Passed {
			return infraf("host guard blocked %s: %s", phase, strings.Join(rep.Reasons, "; "))
		}
	}
	return nil
}

// shiftedAllocOffset derives the allocator offset from a run identity key.
func shiftedAllocOffset(key string) int {
	h := sha256.Sum256([]byte(key))
	off := int(h[0])<<8 | int(h[1])
	// Align to 256 bytes and keep non-zero when shifting allocator is active.
	return ((off % 65536) + 256) &^ 255
}

func (e *cmdExec) buildEnv(allocOffsetBytes int) {
	baseVars := map[string]string{
		"cache_dir":    e.workCache,
		"device_index": strconv.Itoa(*e.deviceIndex),
		"spec_dir":     filepath.Dir(e.specPath),
	}
	expandedIsolate := expandArgs(e.spec.IsolateEnv, baseVars)
	var defaultCaches []string
	if e.workCache != "" {
		hasEnv := func(key string) bool {
			pref := key + "="
			for _, kv := range expandedIsolate {
				if strings.HasPrefix(kv, pref) {
					return true
				}
			}
			return false
		}
		// Automatically isolate JIT/extension caches per source-SHA workCache so concurrent or
		// sequential native C++ builds never silently load a stale .so from a shared cache.
		if !hasEnv("TORCH_EXTENSIONS_DIR") {
			defaultCaches = append(defaultCaches, "TORCH_EXTENSIONS_DIR="+filepath.Join(e.workCache, "torch_ext"))
		}
		if !hasEnv("TRITON_CACHE_DIR") {
			defaultCaches = append(defaultCaches, "TRITON_CACHE_DIR="+filepath.Join(e.workCache, "triton_cache"))
		}
	}
	e.env = append(append([]string{
		"KARSI_CACHE_DIR=" + e.workCache,
		"KARSI_DEVICE_INDEX=" + strconv.Itoa(*e.deviceIndex),
		"KARSI_ALLOC_OFFSET_BYTES=" + strconv.Itoa(allocOffsetBytes),
		EnvWarmupSeedOffset + "=" + strconv.Itoa(WarmupSeedOffset),
		EnvQueryBSeedOffset + "=" + strconv.Itoa(QueryBSeedOffset),
		EnvConfirmSeedOffset + "=" + strconv.Itoa(ConfirmSeedOffset),
		EnvReplaySeedOffset + "=" + strconv.Itoa(ReplaySeedOffset),
	}, defaultCaches...), expandedIsolate...)
}

// runStep expands tmpl, applies the sandbox wrapper and runs it in an isolated process group.
// An ErrInfra or canceled error says nothing about the candidate; see fatal.
func (e *cmdExec) runStep(tmpl []string, vars map[string]string) (stdout, stderr []byte, err error) {
	args := wrapSandbox(e.spec.SandboxWrapper, expandArgs(tmpl, vars), vars)
	if len(args) == 0 {
		return nil, nil, setupf("adapter step has an empty command")
	}
	stepEnv := e.env
	if len(e.spec.IsolateEnv) > 0 && len(vars) > 0 {
		stepEnv = append([]string(nil), e.env[:len(e.env)-len(e.spec.IsolateEnv)]...)
		stepEnv = append(stepEnv, expandArgs(e.spec.IsolateEnv, vars)...)
	}
	res, err := proc.RunIsolated(e.ctx, proc.RunOptions{
		Command:      args,
		Env:          stepEnv,
		Timeout:      e.timeout,
		GuardOrphans: true,
	})
	e.truncated = res.StdoutTruncated
	var startErr *proc.StartError
	switch {
	case e.ctx.Err() != nil:
		err = fmt.Errorf("adapter-cmd interrupted: %w", e.ctx.Err())
	case errors.As(err, &startErr):
		err = startf(args[0], err)
	case errors.Is(err, context.DeadlineExceeded):
		e.timedOut = true
		err = fmt.Errorf("timed out after %v: %w", e.timeout, err)
	}
	return res.Stdout, res.Stderr, err
}

// runCompile runs compile_cmd under compile_timeout_sec when set, and records its diagnostic.
func (e *cmdExec) runCompile(vars map[string]string) error {
	step := *e
	if limit := time.Duration(e.spec.CompileTimeoutSec) * time.Second; limit > 0 {
		step.timeout = min(step.timeout, limit)
	}
	_, stderr, err := step.runStep(e.spec.CompileCmd, vars)
	e.truncated, e.timedOut = step.truncated, step.timedOut
	e.compileStderr = boundDiag(stderr)
	if errors.Is(err, context.DeadlineExceeded) {
		e.compileStderr = strings.TrimSpace(e.compileStderr + "\ncompile step " + err.Error())
	}
	return err
}

// buildArtifact compiles the source for one case, or reuses an artifact with the same cache key. It returns the result
// to report when the candidate does not compile.
func (e *cmdExec) buildArtifact(artifact string, caseID int, vars map[string]string) (*MeasureResult, error) {
	stampPath := filepath.Join(e.evalStateDir, filepath.Base(artifact)+".karsi-stamp")
	diagPath := stampPath + ".diag"
	key := compileCacheKey(e.srcSHA, caseID, e.spec.CompileCmd, e.buildFP)
	unlock, err := proc.LockFile(e.ctx, artifact+".lock")
	if err != nil {
		return nil, err
	}
	defer unlock()
	sig, reused := reusableArtifactSig(artifact, stampPath, key)
	e.artifactReused = reused
	if reused {
		if diag, derr := os.ReadFile(diagPath); derr == nil {
			e.compileStderr = string(diag)
		}
	} else {
		_ = os.Remove(artifact)
		_ = os.Remove(stampPath)
		_ = os.Remove(diagPath)
		if err := e.runCompile(vars); err != nil {
			return e.compileFailure(err)
		}
		if e.compileStderr != "" {
			// best-effort: a later reuse of this artifact then reports no compiler diagnostics
			_ = os.WriteFile(diagPath, []byte(e.compileStderr), 0o644)
		}
		if sig, err = stampArtifact(artifact, stampPath, key); err != nil {
			return nil, err
		}
	}
	e.nativeSig = &sig
	e.compileOK = new(true)
	if hasCompilerResourceDiag(e.compileStderr) {
		e.ptxasRaw = e.compileStderr
	}
	if e.nRegs == nil && e.sharedBytes == nil && e.nSpills == nil {
		if regs, _, spills, shared, sum := ExtractELFResourceSummary(artifact); sum != "" {
			e.nRegs, e.nSpills, e.sharedBytes = regs, spills, shared
			e.ptxasRaw = cmp.Or(e.ptxasRaw, sum)
		}
	}
	return nil, nil
}

// compileFailure turns a failed compile step into the result of the candidate, or into an error when the machine or
// the adapter is at fault.
func (e *cmdExec) compileFailure(err error) (*MeasureResult, error) {
	stage := classifyCheckErrorStage(e.compileStderr)
	switch {
	case stage == infraStage:
		return nil, infraf("compile_cmd OOM: %s", e.compileStderr)
	case !e.spec.StructuredErrors || e.fatal(err):
		return nil, fmt.Errorf("compile_cmd failed: %w (stderr=%s)", err, e.compileStderr)
	case stage == "candidate_oom":
		return &MeasureResult{CompileOK: new(true), CompileStderr: e.compileStderr, CheckStderr: e.compileStderr,
			OOMKind: stage, ErrorStage: stage}, nil
	}
	if hasCompilerResourceDiag(e.compileStderr) {
		e.ptxasRaw = e.compileStderr
	}
	return &MeasureResult{CompileOK: new(false), CompileStderr: e.compileStderr, PtxasRaw: e.ptxasRaw, ErrorStage: "compile", TimedOut: e.timedOut}, nil
}

// fatal reports step errors that must abort the invocation instead of judging the candidate.
func (e *cmdExec) fatal(err error) bool {
	return err != nil && (errors.Is(err, ErrInfra) || e.ctx.Err() != nil)
}

// generateReference runs reference_cmd into a temporary file and renames it into place
// only on success, so a failed or killed run never leaves a partial reference behind.
func (e *cmdExec) generateReference(refOut string, vars map[string]string) error {
	unlock, err := proc.LockFile(e.ctx, refOut+".lock")
	if err != nil {
		return err
	}
	defer unlock()
	wantsRefOut := usesVar(e.spec.ReferenceCmd, "ref_out")
	if wantsRefOut {
		if nonEmptyFile(refOut) {
			return nil
		}
	} else if _, err := os.Stat(refOut); err == nil {
		return nil
	}
	// Keep the base name as suffix: some writers append an extension to unknown ones.
	tmp := filepath.Join(filepath.Dir(refOut), fmt.Sprintf(".tmp-%d-%s", os.Getpid(), filepath.Base(refOut)))
	_ = os.RemoveAll(tmp)
	defer os.RemoveAll(tmp)
	tmpVars := maps.Clone(vars)
	tmpVars["ref_out"] = tmp
	_, rErr, err := e.runStep(e.spec.ReferenceCmd, tmpVars)
	if err != nil {
		if e.fatal(err) {
			return err
		}
		return infraf("reference_cmd failed: %w (stderr=%s)", err, tailDiag(rErr))
	}
	if wantsRefOut {
		if !nonEmptyFile(tmp) {
			return infraf("reference_cmd did not write non-empty output to %s", refOut)
		}
		if err := os.Rename(tmp, refOut); err != nil {
			return infraf("publish reference: %w", err)
		}
		return nil
	}
	if err := os.Rename(tmp, refOut); err != nil && !os.IsNotExist(err) {
		return infraf("publish reference: %w", err)
	}
	return nil
}

// generateReferenceBatch runs reference_multi_cmd for the cases whose reference is missing,
// falling back to reference_cmd for any it left unwritten. The command writes into a staging
// dir that is published only on success, so a failed or killed run leaves nothing to reuse.
func (e *cmdExec) generateReferenceBatch(refDir string, cases []int, caseVars func(int) map[string]string, batchVars map[string]string) error {
	unlock, err := proc.LockFile(e.ctx, filepath.Join(refDir, ".batch-ref.lock"))
	if err != nil {
		return err
	}
	defer unlock()
	var missing []string
	var missingIDs []int
	for _, cid := range cases {
		if !nonEmptyFile(caseVars(cid)["ref_out"]) {
			missing = append(missing, strconv.Itoa(cid))
			missingIDs = append(missingIDs, cid)
		}
	}
	if len(missing) == 0 {
		return nil
	}
	stage, err := os.MkdirTemp(refDir, ".batch-*")
	if err != nil {
		return infraf("stage references: %w", err)
	}
	defer os.RemoveAll(stage)
	bVars := maps.Clone(batchVars)
	bVars["cases"] = strings.Join(missing, ",")
	bVars["ref_dir"] = stage
	if out, ok := bVars["ref_out"]; ok {
		bVars["ref_out"] = filepath.Join(stage, filepath.Base(out))
	}
	_, rErr, err := e.runStep(e.spec.ReferenceMultiCmd, bVars)
	if err != nil {
		if e.fatal(err) {
			return err
		}
		return infraf("reference_multi_cmd failed: %w (stderr=%s)", err, tailDiag(rErr))
	}
	if err := publishStaged(stage, refDir); err != nil {
		return infraf("publish reference: %w", err)
	}
	for _, cid := range missingIDs {
		vars := caseVars(cid)
		if nonEmptyFile(vars["ref_out"]) {
			continue
		}
		if len(e.spec.ReferenceCmd) == 0 {
			return infraf("reference_multi_cmd did not write %s", vars["ref_out"])
		}
		if err := e.generateReference(vars["ref_out"], vars); err != nil {
			return fmt.Errorf("case %d: %w", cid, err)
		}
	}
	return nil
}

// publishStaged renames every staged entry into dir, keeping non-empty files already there.
func publishStaged(stage, dir string) error {
	entries, err := os.ReadDir(stage)
	if err != nil {
		return err
	}
	for _, entry := range entries {
		dst := filepath.Join(dir, entry.Name())
		if nonEmptyFile(dst) {
			continue
		}
		if err := os.Rename(filepath.Join(stage, entry.Name()), dst); err != nil {
			return err
		}
	}
	return nil
}

// evalStateDirFor is where the evaluator keeps pass stamps and oracle samples for a work
// cache: outside workCache, which the candidate writes.
func evalStateDirFor(workCache string) string {
	return filepath.Join(filepath.Dir(workCache), ".karsi-eval-"+filepath.Base(workCache))
}

// startEnvironmentProtocol opens the monitor and records the pre-benchmark reading.
func (e *cmdExec) startEnvironmentProtocol() (Monitor, map[string]any, error) {
	mon, err := GetMonitor(*e.monitor, *e.deviceIndex)
	if err != nil {
		return nil, nil, err
	}
	envProto := MakeEnvironmentProtocol(*e.monitor)
	RecordEnvironmentTelemetry(envProto, mon, "before")
	return mon, envProto, nil
}

func (e *cmdExec) coldProtocol(samples, flushes int) map[string]any {
	return map[string]any{
		"schema":           ColdSchema,
		"flush_bytes":      *e.flushBytes,
		"samples":          samples,
		"pre_call_flushes": flushes,
		"aggregation":      "median",
	}
}

// splitSpecArg extracts `--spec`, which may appear before or after the action subcommand.
func splitSpecArg(args []string) (specPath string, rest []string) {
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
	return specPath, rest
}

// RunCmdAdapterCLI executes a process-isolated external GPU adapter defined by CmdAdapterSpec.
// SIGTERM and SIGINT kill the running step's process group before it returns. An ErrInfra
// failure is also written to stdout so that the parent process can classify it.
func RunCmdAdapterCLI(args []string, stdout io.Writer) error {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, os.Interrupt)
	defer stop()
	err := dispatchCmdAdapter(ctx, args, stdout)
	if errors.Is(err, ErrInfra) {
		stage := infraStage
		if errors.Is(err, ErrSetup) {
			stage = setupStage
		}
		_ = json.NewEncoder(stdout).Encode(map[string]string{"error_stage": stage, "check_stderr": err.Error()})
	}
	return err
}

func dispatchCmdAdapter(ctx context.Context, args []string, stdout io.Writer) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: adapter-cmd --spec <file> <preflight|measure|compile> [flags]")
	}
	specPath, rest := splitSpecArg(args)
	if len(rest) < 1 {
		return fmt.Errorf("missing action (preflight|measure|compile)")
	}
	action := rest[0]
	if action == "preflight-multi" || action == "measure-multi" || action == "compile-multi" {
		return runCmdAdapterMulti(ctx, specPath, action, rest[1:], stdout)
	}
	if action != "preflight" && action != "measure" && action != "compile" {
		return fmt.Errorf("unknown adapter-cmd action %q", action)
	}
	return runCmdAdapterSingle(ctx, specPath, action, rest[1:], stdout)
}
