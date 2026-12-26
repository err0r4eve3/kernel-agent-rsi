package adapter

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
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

// cmdExec is the per-invocation state shared by the single-case and multi-case step functions.
type cmdExec struct {
	cmdFlags
	ctx        context.Context // canceled by SIGTERM/SIGINT
	guardCfg   HostGuardConfig
	buildFP    string // spec inputs that change the built artifact
	checkFP    string // spec inputs that change the check verdict
	refFP      string // spec inputs that change the reference output
	stdout     io.Writer
	specPath   string
	spec       CmdAdapterSpec
	absSource  string
	srcSHA     string
	workCache  string
	harnessSHA string
	timeout    time.Duration
	env        []string
	truncated  bool // the last step's stdout exceeded the capture limit

	// Compile step results.
	nativeSig      *string
	compileOK      *bool
	compileStderr  string
	ptxasRaw       string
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
	srcSHA, err := SHA256File(absSource)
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
	e.buildFP = fingerprint(filepath.Dir(mustAbs(e.specPath)), harnessSHA, s.IsolateEnv, s.SandboxWrapper)
	e.refFP = fingerprint(e.buildFP, s.ReferenceCmd)
	e.checkFP = fingerprint(e.buildFP, s.CompileCmd, s.ReferenceCmd, s.CheckMultiCmd)
	e.guardCfg = HostGuardConfig{MinFreeMemMB: s.MinFreeMemMB, MaxRunnableProcs: s.MaxRunnableProcs}
	e.timeout = time.Duration(s.TimeoutSec) * time.Second
	if e.timeout <= 0 {
		e.timeout = DefaultAdapterTimeout
	}
	return nil
}

// refCacheDir keys generated references by everything that produces them.
func (e *cmdExec) refCacheDir(base string) string {
	if len(e.spec.ReferenceCmd) == 0 {
		return base // references are provided by the user
	}
	return filepath.Join(base, "v2-"+e.refFP[:16])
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
	e.env = append([]string{
		"KARSI_CACHE_DIR=" + e.workCache,
		"KARSI_DEVICE_INDEX=" + strconv.Itoa(*e.deviceIndex),
		"KARSI_ALLOC_OFFSET_BYTES=" + strconv.Itoa(allocOffsetBytes),
		EnvWarmupSeedOffset + "=" + strconv.Itoa(WarmupSeedOffset),
		EnvQueryBSeedOffset + "=" + strconv.Itoa(QueryBSeedOffset),
		EnvConfirmSeedOffset + "=" + strconv.Itoa(ConfirmSeedOffset),
		EnvReplaySeedOffset + "=" + strconv.Itoa(ReplaySeedOffset),
	}, expandedIsolate...)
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
		err = fmt.Errorf("timed out after %v: %w", e.timeout, err)
	}
	return res.Stdout, res.Stderr, err
}

// fatal reports step errors that must abort the invocation instead of judging the candidate.
func (e *cmdExec) fatal(err error) bool {
	return err != nil && (errors.Is(err, ErrInfra) || e.ctx.Err() != nil)
}

// generateReference runs reference_cmd into a temporary file and renames it into place
// only on success, so a failed or killed run never leaves a partial reference behind.
func (e *cmdExec) generateReference(refOut string, vars map[string]string) error {
	unlock, err := lockFile(e.ctx, refOut+".lock")
	if err != nil {
		return err
	}
	defer unlock()
	if _, err := os.Stat(refOut); err == nil {
		return nil
	}
	// Keep the base name as suffix: some writers append an extension to unknown ones.
	tmp := filepath.Join(filepath.Dir(refOut), fmt.Sprintf(".tmp-%d-%s", os.Getpid(), filepath.Base(refOut)))
	_ = os.RemoveAll(tmp)
	defer os.RemoveAll(tmp)
	tmpVars := cloneVars(vars)
	tmpVars["ref_out"] = tmp
	_, rErr, err := e.runStep(e.spec.ReferenceCmd, tmpVars)
	if err != nil {
		if e.fatal(err) {
			return err
		}
		return infraf("reference_cmd failed: %w (stderr=%s)", err, tailDiag(rErr))
	}
	if err := os.Rename(tmp, refOut); err != nil && !os.IsNotExist(err) {
		return infraf("publish reference: %w", err)
	}
	return nil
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
