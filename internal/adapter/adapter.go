package adapter

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const DefaultAdapterTimeout = 120 * time.Second

// MeasureRequest describes a single isolated (source, case) subprocess run.
type MeasureRequest struct {
	SourcePath  string
	Case        int
	Mode        string
	Seed        int
	Samples     int
	TimingMode  string
	FlushBytes  int64
	Monitor     string
	DeviceIndex int
	CacheRoot   string
	Timeout     time.Duration
}

// MeasureResult is the JSON contract emitted by any adapter command.
type MeasureResult struct {
	SourceSHA256        string         `json:"source_sha256"`
	NativeSignature     *string        `json:"native_signature"`
	Correct             bool           `json:"correct"`
	SamplesUs           []float64      `json:"samples_us"`
	MedianUs            *float64       `json:"median_us"`
	ColdProtocol        map[string]any `json:"cold_protocol"`
	EnvironmentProtocol map[string]any `json:"environment_protocol"`
	CacheDir            string         `json:"cache_dir"`
	CompileOK           *bool          `json:"compile_ok,omitempty"`
	CompileStderr       string         `json:"compile_stderr,omitempty"`
	CheckStderr         string         `json:"check_stderr,omitempty"`
	SanitizerPassed     *bool          `json:"sanitizer_passed,omitempty"`
	SanitizerStderr     string         `json:"sanitizer_stderr,omitempty"`
	PtxasRaw            string         `json:"ptxas_raw,omitempty"`
	ErrorStage          string         `json:"error_stage,omitempty"`
	ArtifactReused      bool           `json:"artifact_reused,omitempty"`
	CheckCached         bool           `json:"check_cached,omitempty"`
	HarnessSHA256       string         `json:"harness_sha256,omitempty"`
	GraphReplay         bool           `json:"graph_replay,omitempty"`
	GraphReplayReps     int            `json:"graph_replay_reps,omitempty"`
	// OracleOutPath points to {"expected": [...], "output": [...]} samples written by the
	// framework-owned check harness; the funnel judges them with the Rust oracle.
	OracleOutPath string `json:"oracle_out_path,omitempty"`
}

func mustAbs(p string) string {
	if a, err := filepath.Abs(p); err == nil {
		return a
	}
	return p
}

// Runner invokes an external adapter executable inside a fresh, process-group-isolated
// subprocess per measurement (no CGO, no Python dependency required).
type Runner struct {
	BridgeCmd         []string // e.g. [selfExe, "adapter-synthetic"] or [selfExe, "adapter-cmd", "--spec", "spec.json"]
	AdapterPath       string   // optional; passed as --adapter when nonempty
	SupportsMultiCase bool     // true when adapter-cmd spec defines bench_multi_cmd / check_multi_cmd
}

// MultiMeasureRequest describes a single isolated multi-case subprocess run (same source, N cases).
type MultiMeasureRequest struct {
	SourcePath  string
	Cases       []int
	Mode        string
	Seed        int // base seed; each case uses Seed + caseID
	Samples     int
	TimingMode  string
	FlushBytes  int64
	Monitor     string
	DeviceIndex int
	CacheRoot   string
	Timeout     time.Duration
}

func (r *Runner) runMultiJSON(action string, req MultiMeasureRequest, extra []string) (map[int]MeasureResult, error) {
	if len(r.BridgeCmd) == 0 {
		return nil, fmt.Errorf("adapter BridgeCmd is empty")
	}
	sha, err := SHA256File(req.SourcePath)
	if err != nil {
		return nil, err
	}
	cacheDir := r.cacheDirFor(req.CacheRoot, sha)
	caseParts := make([]string, len(req.Cases))
	for i, c := range req.Cases {
		caseParts[i] = strconv.Itoa(c)
	}
	args := append([]string{}, r.BridgeCmd[1:]...)
	args = append(args, action)
	if r.AdapterPath != "" {
		args = append(args, "--adapter", r.AdapterPath)
	}
	args = append(args,
		"--source", req.SourcePath,
		"--cases", strings.Join(caseParts, ","),
		"--mode", req.Mode,
		"--seed", strconv.Itoa(req.Seed),
	)
	if cacheDir != "" {
		args = append(args, "--cache-dir", cacheDir)
	}
	args = append(args, extra...)

	timeout := req.Timeout
	if timeout <= 0 {
		timeout = DefaultAdapterTimeout
		if v, perr := strconv.Atoi(os.Getenv("KARSI_ADAPTER_TIMEOUT_SEC")); perr == nil && v > 0 {
			timeout = time.Duration(v) * time.Second
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	stdout, stderr, err := runCmdWithProcessGroup(ctx, r.BridgeCmd[0], args, nil)
	if err != nil {
		return nil, fmt.Errorf("adapter %s failed: %w (stderr=%s)", action, err, string(stderr))
	}
	var env struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(bytes.TrimSpace(stdout), &env); err != nil {
		return nil, fmt.Errorf("adapter %s invalid JSON: %w (raw=%s)", action, err, string(stdout))
	}
	out := make(map[int]MeasureResult, len(env.Results))
	for k, v := range env.Results {
		cid, cerr := strconv.Atoi(k)
		if cerr != nil {
			continue
		}
		if v.SourceSHA256 == "" {
			v.SourceSHA256 = sha
		}
		if v.CacheDir == "" {
			v.CacheDir = cacheDir
		}
		out[cid] = v
	}
	return out, nil
}

func (r *Runner) PreflightMulti(req MultiMeasureRequest) (map[int]MeasureResult, error) {
	return r.runMultiJSON("preflight-multi", req, nil)
}

func (r *Runner) MeasureMulti(req MultiMeasureRequest) (map[int]MeasureResult, error) {
	extra := []string{
		"--samples", strconv.Itoa(req.Samples),
		"--timing-mode", req.TimingMode,
		"--flush-bytes", strconv.FormatInt(req.FlushBytes, 10),
		"--monitor", req.Monitor,
		"--device-index", strconv.Itoa(req.DeviceIndex),
	}
	return r.runMultiJSON("measure-multi", req, extra)
}

func SHA256File(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

func (r *Runner) cacheDirFor(cacheRoot, sha string) string {
	if cacheRoot == "" {
		return ""
	}
	short := sha
	if len(short) > 16 {
		short = short[:16]
	}
	return filepath.Join(cacheRoot, "cache-"+short)
}

func runCmdWithProcessGroup(ctx context.Context, name string, args []string, extraEnv []string) (stdout, stderr []byte, err error) {
	cmd := exec.Command(name, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if len(extraEnv) > 0 {
		cmd.Env = append(os.Environ(), extraEnv...)
	}
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	if startErr := cmd.Start(); startErr != nil {
		return nil, nil, startErr
	}

	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
	}()

	select {
	case waitErr := <-done:
		return outBuf.Bytes(), errBuf.Bytes(), waitErr
	case <-ctx.Done():
		if cmd.Process != nil {
			_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
			_ = cmd.Process.Kill()
		}
		<-done
		return outBuf.Bytes(), errBuf.Bytes(), fmt.Errorf("process timed out/canceled: %w", ctx.Err())
	}
}

func (r *Runner) runJSON(action string, req MeasureRequest, extra []string) (MeasureResult, error) {
	if len(r.BridgeCmd) == 0 {
		return MeasureResult{}, fmt.Errorf("adapter BridgeCmd is empty")
	}
	sha, err := SHA256File(req.SourcePath)
	if err != nil {
		return MeasureResult{}, err
	}
	cacheDir := r.cacheDirFor(req.CacheRoot, sha)

	args := append([]string{}, r.BridgeCmd[1:]...)
	args = append(args, action)
	if r.AdapterPath != "" {
		args = append(args, "--adapter", r.AdapterPath)
	}
	args = append(args,
		"--source", req.SourcePath,
		"--case", strconv.Itoa(req.Case),
		"--mode", req.Mode,
		"--seed", strconv.Itoa(req.Seed),
	)
	if cacheDir != "" {
		args = append(args, "--cache-dir", cacheDir)
	}
	args = append(args, extra...)

	timeout := req.Timeout
	if timeout <= 0 {
		timeout = DefaultAdapterTimeout
		if v, perr := strconv.Atoi(os.Getenv("KARSI_ADAPTER_TIMEOUT_SEC")); perr == nil && v > 0 {
			timeout = time.Duration(v) * time.Second
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	stdout, stderr, err := runCmdWithProcessGroup(ctx, r.BridgeCmd[0], args, nil)
	if err != nil {
		return MeasureResult{}, fmt.Errorf("adapter %s failed for case=%d: %w (stderr=%s)", action, req.Case, err, string(stderr))
	}

	var res MeasureResult
	if err := json.Unmarshal(bytes.TrimSpace(stdout), &res); err != nil {
		return MeasureResult{}, fmt.Errorf("adapter %s invalid JSON: %w (raw=%s)", action, err, string(stdout))
	}
	if res.SourceSHA256 == "" {
		res.SourceSHA256 = sha
	}
	if res.CacheDir == "" {
		res.CacheDir = cacheDir
	}
	return res, nil
}

func (r *Runner) Preflight(req MeasureRequest) (MeasureResult, error) {
	return r.runJSON("preflight", req, nil)
}

func (r *Runner) Measure(req MeasureRequest) (MeasureResult, error) {
	extra := []string{
		"--samples", strconv.Itoa(req.Samples),
		"--timing-mode", req.TimingMode,
		"--flush-bytes", strconv.FormatInt(req.FlushBytes, 10),
		"--monitor", req.Monitor,
		"--device-index", strconv.Itoa(req.DeviceIndex),
	}
	return r.runJSON("measure", req, extra)
}
