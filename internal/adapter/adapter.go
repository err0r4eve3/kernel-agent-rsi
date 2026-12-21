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
	"time"
)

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

// MeasureResult is the JSON contract emitted by any adapter bridge.
type MeasureResult struct {
	SourceSHA256        string         `json:"source_sha256"`
	NativeSignature     *string        `json:"native_signature"`
	Correct             bool           `json:"correct"`
	SamplesUs           []float64      `json:"samples_us"`
	MedianUs            *float64       `json:"median_us"`
	ColdProtocol        map[string]any `json:"cold_protocol"`
	EnvironmentProtocol map[string]any `json:"environment_protocol"`
	CacheDir            string         `json:"cache_dir"`
}

// Runner invokes an external adapter bridge executable (Python/Triton/CUDA/custom)
// inside a fresh subprocess per measurement.
type Runner struct {
	BridgeCmd   []string // e.g. ["python3", "adapters/python/adapter_bridge.py"]
	AdapterPath string   // passed as --adapter when nonempty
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

	ctx := context.Background()
	var cancel context.CancelFunc
	if req.Timeout > 0 {
		ctx, cancel = context.WithTimeout(ctx, req.Timeout)
		defer cancel()
	}

	cmd := exec.CommandContext(ctx, r.BridgeCmd[0], args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return MeasureResult{}, fmt.Errorf("adapter %s failed for case=%d: %w (stderr=%s)", action, req.Case, err, stderr.String())
	}

	var res MeasureResult
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &res); err != nil {
		return MeasureResult{}, fmt.Errorf("adapter %s invalid JSON: %w (raw=%s)", action, err, stdout.String())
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
