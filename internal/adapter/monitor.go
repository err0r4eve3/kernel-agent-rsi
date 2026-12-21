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

// Telemetry holds optional extended GPU stability signals alongside utilization.
type Telemetry struct {
	UtilPercent     int
	SMClockMHz      *int
	TempC           *int
	ThrottleReasons string
}

// ReadTelemetryBestEffort queries extended clock/temp/throttle data on nvidia-smi
// and gracefully falls back to Monitor.ReadUsage on other backends or older drivers.
func ReadTelemetryBestEffort(mon Monitor) (Telemetry, error) {
	cm, ok := mon.(cliMonitor)
	if !ok || cm.backend != "nvidia-smi" {
		u, err := mon.ReadUsage()
		return Telemetry{UtilPercent: u}, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), cm.timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "nvidia-smi",
		"--id="+strconv.Itoa(cm.deviceIndex),
		"--query-gpu=utilization.gpu,clocks.sm,temperature.gpu,clocks_throttle_reasons.active",
		"--format=csv,noheader,nounits",
	)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	if err := cmd.Run(); err != nil {
		u, uerr := mon.ReadUsage()
		return Telemetry{UtilPercent: u}, uerr
	}
	line := strings.TrimSpace(strings.Split(strings.TrimSpace(stdout.String()), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) < 4 {
		u, uerr := mon.ReadUsage()
		return Telemetry{UtilPercent: u}, uerr
	}
	util, err := strconv.Atoi(strings.TrimSpace(parts[0]))
	if err != nil || util < 0 || util > 100 {
		return Telemetry{}, fmt.Errorf("parse nvidia-smi telemetry util %q", parts[0])
	}
	tel := Telemetry{
		UtilPercent:     util,
		ThrottleReasons: strings.TrimSpace(parts[3]),
	}
	if clk, cerr := strconv.Atoi(strings.TrimSpace(parts[1])); cerr == nil && clk > 0 {
		tel.SMClockMHz = &clk
	}
	if tmp, terr := strconv.Atoi(strings.TrimSpace(parts[2])); terr == nil && tmp >= 0 {
		tel.TempC = &tmp
	}
	return tel, nil
}

// RecordEnvironmentTelemetry captures the exclusive-use metric plus optional clock/temp/throttle fields.
//
// Real backends (nvidia-smi, rocm-smi) gate on the number of foreign compute processes
// on the device, not on utilization percent: utilization is a trailing-window average
// (about 1/6 to 1 s on NVML) that always contains the bench's own kernels when read right
// after the bench exits, so a `== 0` utilization gate fails every real measurement.
// Utilization is still recorded as `util_percent_<phase>` for diagnosis.
func RecordEnvironmentTelemetry(proto map[string]any, mon Monitor, phase string) {
	if cm, ok := mon.(cliMonitor); ok && cm.supportsForeignProcs() {
		proto["activity_metric"] = "foreign_compute_procs"
		n, err := cm.foreignProcsSettled()
		if err != nil {
			proto["foreign_procs_"+phase] = nil
			proto["foreign_procs_"+phase+"_error"] = err.Error()
		} else {
			proto["foreign_procs_"+phase] = n
		}
		if tel, terr := ReadTelemetryBestEffort(mon); terr == nil {
			proto["util_percent_"+phase] = tel.UtilPercent
			recordTelemetryExtras(proto, tel, phase)
		}
		return
	}
	key := phase + "_percent"
	tel, err := ReadTelemetryBestEffort(mon)
	if err != nil {
		proto[key] = nil
		proto[key+"_error"] = err.Error()
		return
	}
	proto[key] = tel.UtilPercent
	recordTelemetryExtras(proto, tel, phase)
}

// BenignThrottleMask covers NVML GpuIdle (0x1) and ApplicationsClocksSetting (0x2):
// both are set on an idle, healthy GPU and say nothing about throttling during the bench.
const BenignThrottleMask uint64 = 0x1 | 0x2

// ThrottleActive reports whether an nvidia-smi throttle-reason value indicates real throttling.
func ThrottleActive(reason string) bool {
	low := strings.ToLower(strings.TrimSpace(reason))
	if low == "" || low == "none" || low == "[n/a]" || low == "n/a" {
		return false
	}
	if strings.HasPrefix(low, "0x") {
		if bits, err := strconv.ParseUint(low[2:], 16, 64); err == nil {
			return bits&^BenignThrottleMask != 0
		}
	}
	return true
}

func recordTelemetryExtras(proto map[string]any, tel Telemetry, phase string) {
	// Clocks read before/after a bench are idle-state clocks (the GPU downclocks within
	// milliseconds), so they are informational only. The drift gate in the verdict engine
	// applies to `sm_clock_mhz_before/after`, which only an in-bench sampler should emit.
	if tel.SMClockMHz != nil {
		proto["sm_clock_mhz_idle_"+phase] = *tel.SMClockMHz
	}
	if tel.TempC != nil {
		proto["temp_c_"+phase] = *tel.TempC
	}
	if ThrottleActive(tel.ThrottleReasons) {
		proto["throttle_reasons"] = tel.ThrottleReasons
	}
}

func (m cliMonitor) supportsForeignProcs() bool {
	return m.backend == "nvidia-smi" || m.backend == "rocm-smi"
}

// foreignProcsSettled re-reads a few times so a process that is still tearing down its
// context right after exit is not counted as a foreign tenant.
func (m cliMonitor) foreignProcsSettled() (int, error) {
	var n int
	var err error
	for attempt := 0; attempt < 3; attempt++ {
		n, err = m.ForeignComputeProcs()
		if err != nil || n == 0 {
			return n, err
		}
		time.Sleep(150 * time.Millisecond)
	}
	return n, err
}

// ForeignComputeProcs counts compute processes currently holding a context on the device.
// It is called only when no bench process of ours is alive, so every hit is foreign.
func (m cliMonitor) ForeignComputeProcs() (int, error) {
	ctx, cancel := context.WithTimeout(context.Background(), m.timeout)
	defer cancel()
	var cmd *exec.Cmd
	switch m.backend {
	case "nvidia-smi":
		cmd = exec.CommandContext(ctx, "nvidia-smi",
			"--id="+strconv.Itoa(m.deviceIndex),
			"--query-compute-apps=pid",
			"--format=csv,noheader",
		)
	case "rocm-smi":
		cmd = exec.CommandContext(ctx, "rocm-smi", "--showpids")
	default:
		return 0, fmt.Errorf("%s does not support process listing", m.backend)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return 0, fmt.Errorf("%s process query failed: %w (stderr=%s)", m.backend, err, strings.TrimSpace(stderr.String()))
	}
	if m.backend == "rocm-smi" {
		return ParseRocmPids(stdout.String(), stderr.String())
	}
	return CountPIDLines(stdout.String()), nil
}

// ParseRocmPids validates `rocm-smi --showpids` output before counting PIDs.
// On WSL2 (no Linux amdgpu module) rocm-smi exits 0 with empty stdout and an error on stderr,
// which would otherwise look like an idle exclusive GPU.
func ParseRocmPids(stdout, stderr string) (int, error) {
	if strings.Contains(stderr, "Driver not initialized") || strings.Contains(stderr, "ERROR:") || strings.TrimSpace(stdout) == "" {
		return 0, fmt.Errorf("rocm-smi unavailable: %s", strings.TrimSpace(stderr))
	}
	return CountPIDLines(stdout), nil
}

// CountPIDLines counts output lines whose first field is a decimal PID.
func CountPIDLines(out string) int {
	n := 0
	for _, line := range strings.Split(out, "\n") {
		f := strings.Fields(strings.ReplaceAll(line, ",", " "))
		if len(f) == 0 {
			continue
		}
		if _, err := strconv.Atoi(f[0]); err == nil {
			n++
		}
	}
	return n
}
