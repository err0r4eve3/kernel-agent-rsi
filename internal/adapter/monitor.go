package adapter

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"time"
)

const (
	ColdSchema        = "kernel-agent-rsi-cold/v1"
	EnvironmentSchema = "kernel-agent-rsi-env/v1"
)

// Monitor reads integer GPU utilization percentage (0..100).
type Monitor interface {
	ReadUsage() (int, error)
}

type noopMonitor struct{}

func (noopMonitor) ReadUsage() (int, error) { return 0, nil }

type mockMonitor struct {
	envKey string
}

func (m mockMonitor) ReadUsage() (int, error) {
	raw := strings.TrimSpace(os.Getenv(m.envKey))
	if raw == "" {
		return 0, nil
	}
	v, err := strconv.Atoi(raw)
	if err != nil {
		return 0, fmt.Errorf("invalid %s=%q: %w", m.envKey, raw, err)
	}
	if v < 0 || v > 100 {
		return 0, fmt.Errorf("%s out of range [0, 100]: %d", m.envKey, v)
	}
	return v, nil
}

type cliMonitor struct {
	backend     string
	deviceIndex int
	timeout     time.Duration
}

var firstIntRe = regexp.MustCompile(`\d+`)

func (m cliMonitor) ReadUsage() (int, error) {
	ctx, cancel := context.WithTimeout(context.Background(), m.timeout)
	defer cancel()

	var cmd *exec.Cmd
	switch m.backend {
	case "nvidia-smi":
		cmd = exec.CommandContext(ctx, "nvidia-smi",
			"--id="+strconv.Itoa(m.deviceIndex),
			"--query-gpu=utilization.gpu",
			"--format=csv,noheader,nounits",
		)
	case "rocm-smi":
		cmd = exec.CommandContext(ctx, "rocm-smi",
			"-d", strconv.Itoa(m.deviceIndex),
			"--showuse", "--csv",
		)
	case "mx-smi":
		cmd = exec.CommandContext(ctx, "mx-smi",
			"-i", strconv.Itoa(m.deviceIndex),
			"--show-usage",
		)
	default:
		return 0, fmt.Errorf("unsupported GPU monitor backend %q", m.backend)
	}

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return 0, fmt.Errorf("%s failed: %w (stderr=%s)", m.backend, err, strings.TrimSpace(stderr.String()))
	}

	raw := strings.TrimSpace(stdout.String())
	if raw == "" {
		return 0, fmt.Errorf("%s returned empty output", m.backend)
	}
	if m.backend == "nvidia-smi" {
		v, err := strconv.Atoi(strings.TrimSpace(strings.Split(raw, "\n")[0]))
		if err != nil {
			return 0, fmt.Errorf("parse nvidia-smi %q: %w", raw, err)
		}
		if v < 0 || v > 100 {
			return 0, fmt.Errorf("nvidia-smi util out of range: %d", v)
		}
		return v, nil
	}
	// rocm-smi / mx-smi: take last line containing an integer percentage.
	lines := strings.Split(raw, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		match := firstIntRe.FindString(lines[i])
		if match != "" {
			v, err := strconv.Atoi(match)
			if err == nil && v >= 0 && v <= 100 {
				return v, nil
			}
		}
	}
	return 0, fmt.Errorf("could not parse utilization percent from %s output %q", m.backend, raw)
}

// GetMonitor constructs a GPU utilization monitor for the given backend name.
func GetMonitor(backend string, deviceIndex int) (Monitor, error) {
	switch strings.ToLower(strings.TrimSpace(backend)) {
	case "", "noop":
		return noopMonitor{}, nil
	case "mock":
		return mockMonitor{envKey: "KARSI_MOCK_GPU_UTIL"}, nil
	case "nvidia-smi", "rocm-smi", "mx-smi":
		return cliMonitor{
			backend:     strings.ToLower(strings.TrimSpace(backend)),
			deviceIndex: deviceIndex,
			timeout:     5 * time.Second,
		}, nil
	default:
		return nil, fmt.Errorf("unknown GPU monitor backend %q (expected noop, mock, nvidia-smi, rocm-smi, mx-smi)", backend)
	}
}

// MakeEnvironmentProtocol creates a fresh `kernel-agent-rsi-env/v1` record.
func MakeEnvironmentProtocol(backend string) map[string]any {
	if backend == "" {
		backend = "noop"
	}
	return map[string]any{
		"schema":  EnvironmentSchema,
		"backend": backend,
	}
}

// RecordEnvironmentReading captures one utilization reading into proto[key].
func RecordEnvironmentReading(proto map[string]any, mon Monitor, key string) {
	val, err := mon.ReadUsage()
	if err != nil {
		proto[key] = nil
		proto[key+"_error"] = err.Error()
		return
	}
	proto[key] = val
}
