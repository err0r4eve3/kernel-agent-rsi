package adapter

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// cmdFlags are the adapter-cmd flags common to single-case and multi-case actions.
type cmdFlags struct {
	source, cacheDir, timingMode, monitor, mode *string
	samples, deviceIndex                        *int
	flushBytes                                  *int64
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
	}
}

// cmdExec is the per-invocation state shared by the single-case and multi-case step functions.
type cmdExec struct {
	cmdFlags
	stdout     io.Writer
	specPath   string
	spec       CmdAdapterSpec
	absSource  string
	srcSHA     string
	workCache  string
	harnessSHA string
	timeout    time.Duration
	env        []string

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
		return herr
	}
	e.harnessSHA = harnessSHA
	e.timeout = time.Duration(e.spec.TimeoutSec) * time.Second
	if e.timeout <= 0 {
		e.timeout = DefaultAdapterTimeout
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
	e.env = append([]string{
		"KARSI_CACHE_DIR=" + e.workCache,
		"KARSI_DEVICE_INDEX=" + strconv.Itoa(*e.deviceIndex),
		"KARSI_ALLOC_OFFSET_BYTES=" + strconv.Itoa(allocOffsetBytes),
	}, e.spec.IsolateEnv...)
}

// runStep expands tmpl, applies the sandbox wrapper and runs it in an isolated process group.
func (e *cmdExec) runStep(tmpl []string, vars map[string]string) (stdout, stderr []byte, err error) {
	args := wrapSandbox(e.spec.SandboxWrapper, expandArgs(tmpl, vars), vars)
	ctx, cancel := context.WithTimeout(context.Background(), e.timeout)
	stdout, stderr, err = runCmdWithProcessGroup(ctx, args[0], args[1:], e.env)
	cancel()
	return stdout, stderr, err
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
func RunCmdAdapterCLI(args []string, stdout io.Writer) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: adapter-cmd --spec <file> <preflight|measure> [flags]")
	}
	specPath, rest := splitSpecArg(args)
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
	return runCmdAdapterSingle(specPath, action, rest[1:], stdout)
}
