package probe

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// GPUConfig configures a GPU utilization and exclusive-use probe.
type GPUConfig struct {
	ID              string        `json:"id,omitempty"`
	Backend         string        `json:"backend"` // noop | mock | nvidia-smi | rocm-smi | mx-smi
	DeviceIndex     int           `json:"device_index"`
	MaxUtilPct      int           `json:"max_util_pct,omitempty"`
	MaxForeignProcs *int          `json:"max_foreign_procs,omitempty"`
	Timeout         time.Duration `json:"timeout,omitempty"`
	MockEnvKey      string        `json:"mock_env_key,omitempty"`
}

// GPUTelemetry holds utilization and optional extended GPU stability signals.
type GPUTelemetry struct {
	UtilPercent     int
	SMClockMHz      *int
	TempC           *int
	ThrottleReasons string
}

// BenignThrottleMask covers NVML GpuIdle (0x1) and ApplicationsClocksSetting (0x2).
const BenignThrottleMask uint64 = 0x1 | 0x2

var firstIntRe = regexp.MustCompile(`\d+`)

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

// GPUProbe implements Probe for noop, mock, nvidia-smi, rocm-smi, and mx-smi backends.
type GPUProbe struct {
	Config GPUConfig
}

// NewGPUProbe validates backend and returns a configured GPUProbe.
func NewGPUProbe(cfg GPUConfig) (*GPUProbe, error) {
	b := strings.ToLower(strings.TrimSpace(cfg.Backend))
	if b == "" {
		b = "noop"
	}
	switch b {
	case "noop", "mock", "nvidia-smi", "rocm-smi", "mx-smi":
	default:
		return nil, fmt.Errorf("unknown GPU monitor backend %q (expected noop, mock, nvidia-smi, rocm-smi, mx-smi)", cfg.Backend)
	}
	cfg.Backend = b
	if cfg.Timeout <= 0 {
		cfg.Timeout = 5 * time.Second
	}
	if cfg.MockEnvKey == "" {
		cfg.MockEnvKey = "KARSI_MOCK_GPU_UTIL"
	}
	if cfg.ID == "" {
		cfg.ID = fmt.Sprintf("gpu-%d", cfg.DeviceIndex)
	}
	return &GPUProbe{Config: cfg}, nil
}

func (g *GPUProbe) ID() string {
	if g.Config.ID != "" {
		return g.Config.ID
	}
	return fmt.Sprintf("gpu-%d", g.Config.DeviceIndex)
}

func (g *GPUProbe) Kind() Kind { return KindGPU }

// Backend returns the normalized backend name.
func (g *GPUProbe) Backend() string { return g.Config.Backend }

// SupportsForeignProcs reports whether the backend can list foreign compute processes.
func (g *GPUProbe) SupportsForeignProcs() bool {
	return g.Config.Backend == "nvidia-smi" || g.Config.Backend == "rocm-smi"
}

func (g *GPUProbe) timeout() time.Duration {
	if g.Config.Timeout > 0 {
		return g.Config.Timeout
	}
	return 5 * time.Second
}

// ReadUsage returns integer GPU utilization percent (0..100).
func (g *GPUProbe) ReadUsage(ctx context.Context) (int, error) {
	switch g.Config.Backend {
	case "", "noop":
		return 0, nil
	case "mock":
		envKey := g.Config.MockEnvKey
		if envKey == "" {
			envKey = "KARSI_MOCK_GPU_UTIL"
		}
		raw := strings.TrimSpace(os.Getenv(envKey))
		if raw == "" {
			return 0, nil
		}
		v, err := strconv.Atoi(raw)
		if err != nil {
			return 0, fmt.Errorf("invalid %s=%q: %w", envKey, raw, err)
		}
		if v < 0 || v > 100 {
			return 0, fmt.Errorf("%s out of range [0, 100]: %d", envKey, v)
		}
		return v, nil
	case "nvidia-smi":
		res, err := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{
				"nvidia-smi",
				"--id=" + strconv.Itoa(g.Config.DeviceIndex),
				"--query-gpu=utilization.gpu",
				"--format=csv,noheader,nounits",
			},
			Timeout: g.timeout(),
		})
		if err != nil {
			return 0, fmt.Errorf("nvidia-smi failed: %w (stderr=%s)", err, strings.TrimSpace(string(res.Stderr)))
		}
		raw := strings.TrimSpace(string(res.Stdout))
		if raw == "" {
			return 0, fmt.Errorf("nvidia-smi returned empty output")
		}
		v, err := strconv.Atoi(strings.TrimSpace(strings.Split(raw, "\n")[0]))
		if err != nil {
			return 0, fmt.Errorf("parse nvidia-smi %q: %w", raw, err)
		}
		if v < 0 || v > 100 {
			return 0, fmt.Errorf("nvidia-smi util out of range: %d", v)
		}
		return v, nil
	case "rocm-smi":
		res, err := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{"rocm-smi", "-d", strconv.Itoa(g.Config.DeviceIndex), "--showuse", "--csv"},
			Timeout: g.timeout(),
		})
		if err != nil {
			return 0, fmt.Errorf("rocm-smi failed: %w (stderr=%s)", err, strings.TrimSpace(string(res.Stderr)))
		}
		return parseLastPercent("rocm-smi", string(res.Stdout))
	case "mx-smi":
		res, err := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{"mx-smi", "-i", strconv.Itoa(g.Config.DeviceIndex), "--show-usage"},
			Timeout: g.timeout(),
		})
		if err != nil {
			return 0, fmt.Errorf("mx-smi failed: %w (stderr=%s)", err, strings.TrimSpace(string(res.Stderr)))
		}
		return parseLastPercent("mx-smi", string(res.Stdout))
	default:
		return 0, fmt.Errorf("unsupported GPU monitor backend %q", g.Config.Backend)
	}
}

func parseLastPercent(backend, raw string) (int, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return 0, fmt.Errorf("%s returned empty output", backend)
	}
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
	return 0, fmt.Errorf("could not parse utilization percent from %s output %q", backend, raw)
}

// ReadTelemetryBestEffort queries extended clock/temp/throttle on nvidia-smi
// and falls back to ReadUsage on other backends or older drivers.
func (g *GPUProbe) ReadTelemetryBestEffort(ctx context.Context) (GPUTelemetry, error) {
	if g.Config.Backend != "nvidia-smi" {
		u, err := g.ReadUsage(ctx)
		return GPUTelemetry{UtilPercent: u}, err
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: []string{
			"nvidia-smi",
			"--id=" + strconv.Itoa(g.Config.DeviceIndex),
			"--query-gpu=utilization.gpu,clocks.sm,temperature.gpu,clocks_throttle_reasons.active",
			"--format=csv,noheader,nounits",
		},
		Timeout: g.timeout(),
	})
	if err != nil {
		u, uerr := g.ReadUsage(ctx)
		return GPUTelemetry{UtilPercent: u}, uerr
	}
	line := strings.TrimSpace(strings.Split(strings.TrimSpace(string(res.Stdout)), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) < 4 {
		u, uerr := g.ReadUsage(ctx)
		return GPUTelemetry{UtilPercent: u}, uerr
	}
	util, err := strconv.Atoi(strings.TrimSpace(parts[0]))
	if err != nil || util < 0 || util > 100 {
		return GPUTelemetry{}, fmt.Errorf("parse nvidia-smi telemetry util %q", parts[0])
	}
	tel := GPUTelemetry{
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

// ForeignComputeProcs counts compute processes currently holding a context on the device.
func (g *GPUProbe) ForeignComputeProcs(ctx context.Context) (int, error) {
	var cmd []string
	switch g.Config.Backend {
	case "nvidia-smi":
		cmd = []string{
			"nvidia-smi",
			"--id=" + strconv.Itoa(g.Config.DeviceIndex),
			"--query-compute-apps=pid",
			"--format=csv,noheader",
		}
	case "rocm-smi":
		cmd = []string{"rocm-smi", "--showpids"}
	default:
		return 0, fmt.Errorf("%s does not support process listing", g.Config.Backend)
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{Command: cmd, Timeout: g.timeout()})
	if err != nil {
		return 0, fmt.Errorf("%s process query failed: %w (stderr=%s)", g.Config.Backend, err, strings.TrimSpace(string(res.Stderr)))
	}
	if g.Config.Backend == "rocm-smi" {
		return ParseRocmPids(string(res.Stdout), string(res.Stderr))
	}
	return CountPIDLines(string(res.Stdout)), nil
}

// ForeignProcsSettled re-reads up to 3 times so a tearing-down context is not miscounted.
func (g *GPUProbe) ForeignProcsSettled(ctx context.Context) (int, error) {
	var n int
	var err error
	for attempt := 0; attempt < 3; attempt++ {
		n, err = g.ForeignComputeProcs(ctx)
		if err != nil || n == 0 {
			return n, err
		}
		time.Sleep(150 * time.Millisecond)
	}
	return n, err
}

// ParseRocmPids validates `rocm-smi --showpids` output before counting PIDs.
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

// Check executes the unified GPU probe and returns a Report.
func (g *GPUProbe) Check(ctx context.Context) Report {
	start := time.Now()
	if ctx == nil {
		ctx = context.Background()
	}
	rep := Report{
		ProbeID:  g.ID(),
		Kind:     KindGPU,
		Status:   StatusPass,
		Coverage: CoverageComplete,
		Metrics: map[string]any{
			"backend":      g.Config.Backend,
			"device_index": g.Config.DeviceIndex,
		},
	}

	if g.SupportsForeignProcs() {
		n, err := g.ForeignProcsSettled(ctx)
		if err != nil {
			rep.Status = StatusFail
			rep.Coverage = CoveragePartial
			rep.MissingDimensions = append(rep.MissingDimensions, "foreign_compute_procs")
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("foreign_compute_procs unavailable: %v", err))
		} else {
			rep.Metrics["foreign_compute_procs"] = n
			maxForeign := 0
			if g.Config.MaxForeignProcs != nil {
				maxForeign = *g.Config.MaxForeignProcs
			}
			if n > maxForeign {
				rep.Status = StatusFail
				rep.Reasons = append(rep.Reasons, fmt.Sprintf("foreign_compute_procs=%d > max_foreign_procs=%d", n, maxForeign))
			}
		}
	}

	tel, err := g.ReadTelemetryBestEffort(ctx)
	if err != nil {
		rep.Status = StatusFail
		rep.Coverage = CoveragePartial
		rep.MissingDimensions = append(rep.MissingDimensions, "util_percent")
		rep.Reasons = append(rep.Reasons, fmt.Sprintf("util_percent unavailable: %v", err))
	} else {
		rep.Metrics["util_percent"] = tel.UtilPercent
		if tel.SMClockMHz != nil {
			rep.Metrics["sm_clock_mhz"] = *tel.SMClockMHz
		}
		if tel.TempC != nil {
			rep.Metrics["temp_c"] = *tel.TempC
		}
		if ThrottleActive(tel.ThrottleReasons) {
			rep.Metrics["throttle_reasons"] = tel.ThrottleReasons
			if rep.Status == StatusPass {
				rep.Status = StatusWarn
			}
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("active throttle: %s", tel.ThrottleReasons))
		}
		if g.Config.MaxUtilPct > 0 && tel.UtilPercent > g.Config.MaxUtilPct {
			rep.Status = StatusFail
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("util_percent=%d > max_util_pct=%d", tel.UtilPercent, g.Config.MaxUtilPct))
		}
	}

	rep.DurationMs = time.Since(start).Milliseconds()
	rep.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	return rep
}
