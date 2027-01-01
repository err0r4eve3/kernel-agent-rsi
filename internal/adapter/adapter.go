package adapter

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

const DefaultAdapterTimeout = 120 * time.Second

// bridgeTermGrace is how long a bridge gets after SIGTERM before SIGKILL.
const bridgeTermGrace = 2 * time.Second

// AblationStage is the error_stage of a timing taken with Ablate. The kernel left work out on purpose, so
// its result was not checked and Correct is false: the timing bounds a stage, and never judges a candidate.
const AblationStage = "ablation"

// MeasureRequest describes a single isolated (source, case) subprocess run.
type MeasureRequest struct {
	Ctx         context.Context `json:"-"` // cancels the run; nil means context.Background()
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
	// test seam: a test does not wait for the real limit; zero takes the limit of the adapter spec
	Timeout time.Duration
	Ablate  bool // see AblationStage
}

// MeasureResult is the JSON contract emitted by any adapter command.
type MeasureResult struct {
	SourceSHA256           string         `json:"source_sha256"`
	NativeSignature        *string        `json:"native_signature"`
	Correct                bool           `json:"correct"`
	SamplesUs              []float64      `json:"samples_us"`
	MedianUs               *float64       `json:"median_us"`
	GPUEventUs             *float64       `json:"gpu_event_us,omitempty"`
	WallUs                 *float64       `json:"wall_us,omitempty"`
	NRegs                  *int           `json:"n_regs,omitempty"`
	NSpills                *int           `json:"n_spills,omitempty"`
	SharedBytes            *int64         `json:"shared_bytes,omitempty"`
	HotPathAllocs          *int           `json:"hot_path_allocs,omitempty"`
	CornerChecksPassed     *bool          `json:"corner_checks_passed,omitempty"`
	CornerError            string         `json:"corner_error,omitempty"`
	HistoryCanaryPassed    *bool          `json:"history_canary_passed,omitempty"`
	RestoredReplayExact    *bool          `json:"restored_replay_exact,omitempty"`
	ContinuousStepsChecked int            `json:"continuous_steps_checked,omitempty"`
	ContinuousStepsPassed  *bool          `json:"continuous_steps_passed,omitempty"`
	StatefulError          string         `json:"stateful_error,omitempty"`
	StorageAliasFree       *bool          `json:"storage_alias_free,omitempty"`
	OutputLayoutPassed     *bool          `json:"output_layout_passed,omitempty"`
	OOMKind                string         `json:"oom_kind,omitempty"`
	ColdProtocol           map[string]any `json:"cold_protocol"`
	EnvironmentProtocol    map[string]any `json:"environment_protocol"`
	CacheDir               string         `json:"cache_dir"`
	CompileOK              *bool          `json:"compile_ok,omitempty"`
	CompileStderr          string         `json:"compile_stderr,omitempty"`
	CheckStderr            string         `json:"check_stderr,omitempty"`
	SanitizerPassed        *bool          `json:"sanitizer_passed,omitempty"`
	SanitizerStderr        string         `json:"sanitizer_stderr,omitempty"`
	PtxasRaw               string         `json:"ptxas_raw,omitempty"`
	ErrorStage             string         `json:"error_stage,omitempty"`
	TimedOut               bool           `json:"timed_out,omitempty"` // a step that judges the source ran into its time limit
	ArtifactReused         bool           `json:"artifact_reused,omitempty"`
	CheckCached            bool           `json:"check_cached,omitempty"`
	HarnessSHA256          string         `json:"harness_sha256,omitempty"`
	GraphReplay            bool           `json:"graph_replay,omitempty"`
	GraphReplayReps        int            `json:"graph_replay_reps,omitempty"`
	SharedArtifact         bool           `json:"shared_artifact,omitempty"` // compile action: one binary serves every case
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
	SupportsMultiCase bool     // true when adapter-cmd spec defines bench_multi_cmd / check_multi_cmd
}

// MultiMeasureRequest describes a single isolated multi-case subprocess run (same source, N cases).
type MultiMeasureRequest struct {
	Ctx         context.Context `json:"-"`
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
	Ablate      bool // see AblationStage
}

func (r *Runner) bridgeArgs(action, sourcePath, caseFlag, caseVal, mode string, seed int, cacheDir string, extra []string) []string {
	args := append([]string{}, r.BridgeCmd[1:]...)
	args = append(args, action)
	args = append(args,
		"--source", sourcePath,
		caseFlag, caseVal,
		"--mode", mode,
		"--seed", strconv.Itoa(seed),
	)
	if cacheDir != "" {
		args = append(args, "--cache-dir", cacheDir)
	}
	return append(args, extra...)
}

func measureExtraArgs(samples int, timingMode string, flushBytes int64, monitor string, deviceIndex int, ablate bool) []string {
	extra := []string{
		"--samples", strconv.Itoa(samples),
		"--timing-mode", timingMode,
		"--flush-bytes", strconv.FormatInt(flushBytes, 10),
		"--monitor", monitor,
		"--device-index", strconv.Itoa(deviceIndex),
	}
	if ablate {
		extra = append(extra, "--ablate")
	}
	return extra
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
	args := r.bridgeArgs(action, req.SourcePath, "--cases", strings.Join(caseParts, ","), req.Mode, req.Seed, cacheDir, extra)

	call := bridgeCall{action: action, cases: len(req.Cases), samples: sampleCount(action, req.Samples), timingMode: req.TimingMode}
	stdout, err := r.invoke(req.Ctx, 0, call, args)
	if err != nil {
		return nil, err
	}
	var env struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(bytes.TrimSpace(stdout), &env); err != nil {
		return nil, fmt.Errorf("adapter %s invalid JSON: %w (raw=%s)", action, err, tailDiag(stdout))
	}
	return resultsByCase(env.Results, sha, cacheDir)
}

// resultsByCase reads the replies of one multi-case call. A reply without a source hash or a cache folder gets
// those of the call.
func resultsByCase(replies map[string]MeasureResult, sha, cacheDir string) (map[int]MeasureResult, error) {
	out := make(map[int]MeasureResult, len(replies))
	for k, v := range replies {
		cid, err := strconv.Atoi(k)
		if err != nil {
			continue
		}
		if err := replyFault(v.ErrorStage, v.CheckStderr); err != nil {
			return nil, err
		}
		v.SourceSHA256 = cmp.Or(v.SourceSHA256, sha)
		v.CacheDir = cmp.Or(v.CacheDir, cacheDir)
		out[cid] = v
	}
	return out, nil
}

// bridgeCall describes one bridge invocation for timeout budgeting and errors.
type bridgeCall struct {
	action     string
	cases      int
	samples    int // 0 for preflight
	timingMode string
}

func sampleCount(action string, samples int) int {
	if !strings.HasPrefix(action, "measure") {
		return 0
	}
	return max(samples, 1)
}

// invoke runs the bridge once and classifies its failure.
func (r *Runner) invoke(ctx context.Context, requested time.Duration, call bridgeCall, args []string) ([]byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command:      append([]string{r.BridgeCmd[0]}, args...),
		Env:          proc.HeldSlotsEnv(ctx),
		Timeout:      r.callTimeout(requested, call),
		TermGrace:    bridgeTermGrace, // lets adapter-cmd kill its own step groups
		GuardOrphans: true,
	})
	var startErr *proc.StartError
	fault := stdoutFault(res.Stdout)
	switch {
	case ctx.Err() != nil:
		return nil, fmt.Errorf("adapter %s canceled: %w", call.action, ctx.Err())
	case errors.As(err, &startErr):
		return nil, startf("adapter bridge", err)
	case fault != nil:
		return nil, fmt.Errorf("adapter %s: %w", call.action, fault)
	case err != nil:
		return nil, fmt.Errorf("adapter %s failed: %w (stderr=%s)", call.action, err, tailDiag(res.Stderr))
	case res.StdoutTruncated:
		return nil, fmt.Errorf("adapter %s output exceeds %d bytes", call.action, proc.DefaultMaxOutputBytes)
	}
	return res.Stdout, nil
}

func stdoutFault(stdout []byte) error {
	var reply struct {
		ErrorStage  string `json:"error_stage"`
		CheckStderr string `json:"check_stderr"`
	}
	if json.Unmarshal(bytes.TrimSpace(stdout), &reply) != nil {
		return nil
	}
	return replyFault(reply.ErrorStage, reply.CheckStderr)
}

// deviceArgs keeps preflight on the device the caller locked.
func deviceArgs(index int) []string {
	if index == 0 {
		return nil
	}
	return []string{"--device-index", strconv.Itoa(index)}
}

func (r *Runner) PreflightMulti(req MultiMeasureRequest) (map[int]MeasureResult, error) {
	return r.runMultiJSON("preflight-multi", req, deviceArgs(req.DeviceIndex))
}

func (r *Runner) MeasureMulti(req MultiMeasureRequest) (map[int]MeasureResult, error) {
	return r.runMultiJSON("measure-multi", req, measureExtraArgs(req.Samples, req.TimingMode, req.FlushBytes, req.Monitor, req.DeviceIndex, req.Ablate))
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
	cleanRoot := filepath.Clean(cacheRoot)
	leaf := "cache-" + sha[:min(16, len(sha))]
	if filepath.Base(cleanRoot) == leaf {
		return cleanRoot
	}
	return filepath.Join(cleanRoot, leaf)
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
	args := r.bridgeArgs(action, req.SourcePath, "--case", strconv.Itoa(req.Case), req.Mode, req.Seed, cacheDir, extra)

	call := bridgeCall{action: action, cases: 1, samples: sampleCount(action, req.Samples), timingMode: req.TimingMode}
	stdout, err := r.invoke(req.Ctx, req.Timeout, call, args)
	if err != nil {
		return MeasureResult{}, fmt.Errorf("case=%d: %w", req.Case, err)
	}

	var res MeasureResult
	if err := json.Unmarshal(bytes.TrimSpace(stdout), &res); err != nil {
		return MeasureResult{}, fmt.Errorf("adapter %s invalid JSON: %w (raw=%s)", action, err, tailDiag(stdout))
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
	return r.runJSON("preflight", req, deviceArgs(req.DeviceIndex))
}

func (r *Runner) Measure(req MeasureRequest) (MeasureResult, error) {
	return r.runJSON("measure", req, measureExtraArgs(req.Samples, req.TimingMode, req.FlushBytes, req.Monitor, req.DeviceIndex, req.Ablate))
}
