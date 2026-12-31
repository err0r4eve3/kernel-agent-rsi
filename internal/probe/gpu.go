package probe

import (
	"context"
	"encoding/csv"
	"fmt"
	"os"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// GPUConfig configures a GPU utilization and exclusive-use probe.
type GPUConfig struct {
	ID              string        `json:"id,omitempty"`
	Backend         string        `json:"backend"` // noop | mock | nvidia-smi | rocm-smi | mx-smi
	DeviceIndex     int           `json:"device_index"`
	ExcludePGID     int           `json:"exclude_pgid,omitempty"`
	ExcludePGIDFn   func() int    `json:"-"`
	MaxUtilPct      int           `json:"max_util_pct,omitempty"`
	MaxForeignProcs *int          `json:"max_foreign_procs,omitempty"`
	Timeout         time.Duration `json:"timeout,omitempty"`
	MockEnvKey      string        `json:"mock_env_key,omitempty"`
	MockClockEnvKey string        `json:"mock_clock_env_key,omitempty"`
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

// SwPowerCapMask covers NVML SwPowerCap (0x4): normal TDP power-envelope regulation on loaded GPUs.
const SwPowerCapMask uint64 = 0x4

var firstIntRe = regexp.MustCompile(`\d+`)

// SwPowerCapOnly reports whether reason sets only SwPowerCap (0x4, optionally with benign idle/app-clock bits)
// and zero thermal or hardware slowdown bits.
func SwPowerCapOnly(reason string) bool {
	low := strings.ToLower(strings.TrimSpace(reason))
	if !strings.HasPrefix(low, "0x") {
		return false
	}
	bits, err := strconv.ParseUint(low[2:], 16, 64)
	if err != nil {
		return false
	}
	active := bits &^ BenignThrottleMask
	return active != 0 && (active&^SwPowerCapMask) == 0
}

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
	if cfg.MockClockEnvKey == "" {
		cfg.MockClockEnvKey = "KARSI_MOCK_GPU_CLOCK_MHZ"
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

// SupportsForeignProcs reports whether the backend can list foreign compute processes.
func (g *GPUProbe) SupportsForeignProcs() bool {
	return g.Config.Backend == "nvidia-smi" || g.Config.Backend == "rocm-smi" || g.Config.Backend == "mx-smi"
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
		return parseRocmUseOutput(string(res.Stdout), g.Config.DeviceIndex)
	case "mx-smi":
		res, err := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{"mx-smi", "-i", strconv.Itoa(g.Config.DeviceIndex), "--show-usage"},
			Timeout: g.timeout(),
		})
		if err != nil {
			return 0, fmt.Errorf("mx-smi failed: %w (stderr=%s)", err, strings.TrimSpace(string(res.Stderr)))
		}
		return parseMxSmiUsage(string(res.Stdout), g.Config.DeviceIndex)
	default:
		return 0, fmt.Errorf("unsupported GPU monitor backend %q", g.Config.Backend)
	}
}

var rocmDevTokenRe = regexp.MustCompile(`(?i)\b(?:card\d+|gpu\[\d+\])\b`)

func parsePercentCell(cell string) (int, bool, error) {
	s := strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(cell), "%"))
	if s == "" || strings.EqualFold(s, "n/a") || strings.EqualFold(s, "na") || s == "-" {
		return 0, false, nil
	}
	v, err := strconv.Atoi(s)
	if err != nil {
		return 0, false, fmt.Errorf("invalid utilization %q: %w", cell, err)
	}
	if v < 0 || v > 100 {
		return 0, false, fmt.Errorf("utilization out of range [0, 100]: %d", v)
	}
	return v, true, nil
}

func parseRocmUseOutput(raw string, targetDevice int) (int, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return 0, fmt.Errorf("rocm-smi returned empty output")
	}
	r := csv.NewReader(strings.NewReader(raw))
	r.FieldsPerRecord = -1
	r.TrimLeadingSpace = true
	records, err := r.ReadAll()
	if err == nil && len(records) > 0 {
		headerIdx, useCol, fallbackUseCol, devCol := -1, -1, -1, -1
		for i, rec := range records {
			for j, col := range rec {
				low := strings.ToLower(strings.TrimSpace(col))
				if useCol < 0 && strings.Contains(low, "gpu use") && !strings.Contains(low, "mem") {
					headerIdx = i
					useCol = j
				} else if fallbackUseCol < 0 && !strings.Contains(low, "mem") && (strings.Contains(low, "use (%)") || low == "use%") {
					headerIdx = i
					fallbackUseCol = j
				}
				if devCol < 0 && low == "device" {
					devCol = j
				}
			}
			if useCol >= 0 || fallbackUseCol >= 0 {
				if useCol < 0 {
					useCol = fallbackUseCol
				}
				break
			}
		}
		if headerIdx >= 0 && useCol >= 0 {
			wantDev := ""
			if targetDevice >= 0 {
				wantDev = fmt.Sprintf("card%d", targetDevice)
			}
			foundAny := false
			maxUse := 0
			for _, rec := range records[headerIdx+1:] {
				if useCol >= len(rec) {
					continue
				}
				devName := ""
				if devCol >= 0 && devCol < len(rec) {
					devName = strings.ToLower(strings.TrimSpace(rec[devCol]))
				}
				if wantDev != "" && devCol >= 0 && devName != "" && devName == wantDev {
					v, ok, perr := parsePercentCell(rec[useCol])
					if perr != nil {
						return 0, fmt.Errorf("rocm-smi %s: %w", devName, perr)
					}
					if ok {
						return v, nil
					}
					return 0, fmt.Errorf("rocm-smi %s has empty GPU use cell", devName)
				}
				v, ok, perr := parsePercentCell(rec[useCol])
				if perr != nil {
					return 0, fmt.Errorf("rocm-smi: %w", perr)
				}
				if ok && (!foundAny || v > maxUse) {
					maxUse = v
					foundAny = true
				}
			}
			if foundAny {
				return maxUse, nil
			}
			return 0, fmt.Errorf("could not parse utilization percent from rocm-smi CSV %q", raw)
		}
	}
	lines := strings.Split(raw, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		cleaned := rocmDevTokenRe.ReplaceAllString(lines[i], "")
		if match := firstIntRe.FindString(cleaned); match != "" {
			v, err := strconv.Atoi(match)
			if err == nil && v >= 0 && v <= 100 {
				return v, nil
			}
		}
	}
	return 0, fmt.Errorf("could not parse utilization percent from rocm-smi output %q", raw)
}

func parseLastPercent(backend, raw string) (int, error) {
	if strings.EqualFold(strings.TrimSpace(backend), "rocm-smi") {
		return parseRocmUseOutput(raw, -1)
	}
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

// parseMxSmiUsage reads the compute utilization of deviceIdx from `mx-smi --show-usage` output.
// Real output lists the video engines (VPUE, VPUD) after the GPU line, so the last percentage is not the GPU's.
func parseMxSmiUsage(stdout string, deviceIdx int) (int, error) {
	sec := mxSmiDeviceSection(stdout, deviceIdx)
	if sec == "" {
		return 0, fmt.Errorf("mx-smi usage output has no section for device %d: %q", deviceIdx, strings.TrimSpace(stdout))
	}
	var rest []string
	for _, line := range strings.Split(sec, "\n") {
		key, val, ok := strings.Cut(line, ":")
		low := strings.ToLower(strings.TrimSpace(key))
		if ok && strings.HasPrefix(low, "gpu") && !strings.Contains(low, "mem") {
			v, known, err := parsePercentCell(val)
			if err != nil {
				return 0, fmt.Errorf("mx-smi: %w", err)
			}
			if !known {
				return 0, fmt.Errorf("mx-smi reports no GPU utilization: %q", strings.TrimSpace(line))
			}
			return v, nil
		}
		if !strings.HasPrefix(low, "vpu") {
			rest = append(rest, line)
		}
	}
	return parseLastPercent("mx-smi", strings.Join(rest, "\n"))
}

// ReadTelemetryBestEffort queries extended clock/temp/throttle on nvidia-smi
// and best-effort clock telemetry on rocm-smi / mx-smi / mock backends.
func (g *GPUProbe) ReadTelemetryBestEffort(ctx context.Context) (GPUTelemetry, error) {
	switch g.Config.Backend {
	case "mock":
		u, err := g.ReadUsage(ctx)
		tel := GPUTelemetry{UtilPercent: u}
		clkKey := g.Config.MockClockEnvKey
		if clkKey == "" {
			clkKey = "KARSI_MOCK_GPU_CLOCK_MHZ"
		}
		if raw := strings.TrimSpace(os.Getenv(clkKey)); raw != "" {
			if clk, cerr := strconv.Atoi(raw); cerr == nil && clk > 0 {
				tel.SMClockMHz = &clk
			}
		}
		return tel, err
	case "rocm-smi":
		u, err := g.ReadUsage(ctx)
		tel := GPUTelemetry{UtilPercent: u}
		if res, cerr := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{"rocm-smi", "-d", strconv.Itoa(g.Config.DeviceIndex), "--showsclk"},
			Timeout: g.timeout(),
		}); cerr == nil {
			if clk := parseClockMHz(string(res.Stdout)); clk > 0 {
				tel.SMClockMHz = &clk
			}
		}
		return tel, err
	case "mx-smi":
		u, err := g.ReadUsage(ctx)
		tel := GPUTelemetry{UtilPercent: u}
		if res, cerr := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{"mx-smi", "-i", strconv.Itoa(g.Config.DeviceIndex), "--show-clock"},
			Timeout: g.timeout(),
		}); cerr == nil {
			if clk := ParseMxSmiCoreClockMHz(string(res.Stdout), g.Config.DeviceIndex); clk > 0 {
				tel.SMClockMHz = &clk
			}
		}
		return tel, err
	case "nvidia-smi":
	default:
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

var (
	clockMHzRe       = regexp.MustCompile(`(?i)(\d+)\s*mhz`)
	mxCoreClockLabel = regexp.MustCompile(`(?i)\b(xcore|sclk|core|graphics|shader|sm)\b`)
)

func parseClockMHz(raw string) int {
	matches := clockMHzRe.FindAllStringSubmatch(raw, -1)
	for i := len(matches) - 1; i >= 0; i-- {
		if v, err := strconv.Atoi(matches[i][1]); err == nil && v > 0 {
			return v
		}
	}
	return 0
}

// ParseMxSmiCoreClockMHz extracts the XCORE/compute core clock in MHz for deviceIdx from
// `mx-smi --show-clock` output, avoiding the trailing `MC : 3200 MHz` memory-controller line.
func ParseMxSmiCoreClockMHz(stdout string, deviceIdx int) int {
	sec := mxSmiDeviceSection(stdout, deviceIdx)
	if sec == "" {
		sec = stdout
	}
	for _, line := range strings.Split(sec, "\n") {
		if !mxCoreClockLabel.MatchString(line) {
			continue
		}
		if m := clockMHzRe.FindStringSubmatch(line); len(m) >= 2 {
			if v, err := strconv.Atoi(m[1]); err == nil && v > 0 {
				return v
			}
		}
	}
	return parseClockMHz(sec)
}

// pidBelongsToPGID reports whether pid is in process group pgid (via /proc/<pid>/stat on Linux or syscall.Getpgid).
func pidBelongsToPGID(pid, pgid int) bool {
	if pid <= 0 || pgid <= 0 {
		return false
	}
	if pid == pgid {
		return true
	}
	if b, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid)); err == nil {
		s := string(b)
		if rpar := strings.LastIndexByte(s, ')'); rpar >= 0 && rpar+2 < len(s) {
			fields := strings.Fields(s[rpar+2:])
			// fields[0] = state, fields[1] = ppid, fields[2] = pgrp
			if len(fields) >= 3 {
				if pgrp, perr := strconv.Atoi(fields[2]); perr == nil {
					return pgrp == pgid
				}
			}
		}
	}
	gotPGID, err := syscall.Getpgid(pid)
	return err == nil && gotPGID == pgid
}

func countForeignPIDs(pids []int, excludePGID int) int {
	if excludePGID <= 0 {
		return len(pids)
	}
	n := 0
	for _, pid := range pids {
		if pid <= 0 || pidBelongsToPGID(pid, excludePGID) {
			continue
		}
		n++
	}
	return n
}

func (g *GPUProbe) effectiveExcludePGID() int {
	if g.Config.ExcludePGIDFn != nil {
		if pg := g.Config.ExcludePGIDFn(); pg > 0 {
			return pg
		}
	}
	return g.Config.ExcludePGID
}

// ForeignComputeProcs counts compute processes currently holding a context on the device,
// excluding processes in g.Config.ExcludePGID (or dynamic ExcludePGIDFn) when configured.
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
		cmd = []string{"rocm-smi", "-d", strconv.Itoa(g.Config.DeviceIndex), "--showpids"}
	case "mx-smi":
		// Never pass -o CSV here: mx-smi -o only supports a 9-query whitelist that excludes --show-process.
		cmd = []string{"mx-smi", "--show-process", "-i", strconv.Itoa(g.Config.DeviceIndex)}
	default:
		return 0, fmt.Errorf("%s does not support process listing", g.Config.Backend)
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{Command: cmd, Timeout: g.timeout()})
	if err != nil {
		return 0, fmt.Errorf("%s process query failed: %w (stderr=%s)", g.Config.Backend, err, strings.TrimSpace(string(res.Stderr)))
	}
	var pids []int
	switch g.Config.Backend {
	case "rocm-smi":
		pids, err = ParseRocmPIDList(string(res.Stdout), string(res.Stderr))
	case "mx-smi":
		pids, err = ParseMxSmiPIDList(string(res.Stdout), string(res.Stderr))
	default:
		pids = ParsePIDLines(string(res.Stdout))
	}
	if err != nil {
		return 0, err
	}
	return countForeignPIDs(pids, g.effectiveExcludePGID()), nil
}

// ForeignProcsSettled re-reads up to 3 times so a tearing-down context is not miscounted.
func (g *GPUProbe) ForeignProcsSettled(ctx context.Context) (int, error) {
	n, err := g.ForeignComputeProcs(ctx)
	for range 2 {
		if err != nil || n == 0 {
			return n, err
		}
		time.Sleep(150 * time.Millisecond)
		n, err = g.ForeignComputeProcs(ctx)
	}
	return n, err
}

// ParseRocmPIDList validates `rocm-smi --showpids` output and returns decimal PIDs.
func ParseRocmPIDList(stdout, stderr string) ([]int, error) {
	if strings.Contains(stderr, "Driver not initialized") || strings.Contains(stderr, "ERROR:") || strings.TrimSpace(stdout) == "" {
		return nil, fmt.Errorf("rocm-smi unavailable: %s", strings.TrimSpace(stderr))
	}
	return ParsePIDLines(stdout), nil
}

var (
	mxPidKVRe       = regexp.MustCompile(`(?i)\bpid\s*[:=]\s*(\d+)`)
	mxVFCountRe     = regexp.MustCompile(`(?i)\b(?:vf\s*count|vfs?|num(?:ber)?\s+of\s+vfs?)\s*[:=]\s*(\d+)`)
	mxOpModeValueRe = regexp.MustCompile(`(?i)\b(?:system\s+operation\s+mode|op[-_\s]*mode)\s*[:=]\s*([^\r\n]+)`)
	mxGPUHeaderRe   = regexp.MustCompile(`(?i)^gpu#\s*(\d+)\b`)
	mxWordDisableRe = regexp.MustCompile(`(?i)\bdisabled?\b`)
)

func isMxSmiBannerLine(line string) bool {
	if line == "" || strings.HasPrefix(line, "+") || strings.HasPrefix(line, "-") || strings.HasPrefix(line, "=") {
		return true
	}
	low := strings.ToLower(line)
	if low == "end of log" || strings.Contains(low, "system management interface log") {
		return true
	}
	if strings.HasPrefix(low, "mx-smi") && strings.Contains(low, "version") {
		return true
	}
	if strings.HasPrefix(low, "timestamp") && strings.Contains(line, ":") {
		return true
	}
	if strings.HasPrefix(low, "attached gpus") && strings.Contains(line, ":") {
		return true
	}
	return false
}

// mxSmiDeviceSection strips mx-smi log banners and, when `GPU#<N>` headers are present,
// scopes output to the block for deviceIdx (or the sole GPU# block when only one is printed).
func mxSmiDeviceSection(stdout string, deviceIdx int) string {
	type gpuBlock struct {
		idx   int
		lines []string
	}
	var cleaned []string
	var blocks []gpuBlock
	cur := -1
	for _, rawLine := range strings.Split(stdout, "\n") {
		line := strings.TrimSpace(rawLine)
		if isMxSmiBannerLine(line) {
			continue
		}
		if m := mxGPUHeaderRe.FindStringSubmatch(line); len(m) >= 2 {
			id, err := strconv.Atoi(m[1])
			if err != nil {
				id = -1
			}
			blocks = append(blocks, gpuBlock{idx: id})
			cur = len(blocks) - 1
			continue
		}
		cleaned = append(cleaned, line)
		if cur >= 0 {
			blocks[cur].lines = append(blocks[cur].lines, line)
		}
	}
	if len(blocks) == 0 {
		return strings.Join(cleaned, "\n")
	}
	for _, b := range blocks {
		if b.idx == deviceIdx {
			return strings.Join(b.lines, "\n")
		}
	}
	if len(blocks) == 1 {
		return strings.Join(blocks[0].lines, "\n")
	}
	return ""
}

// ParseMxSmiPIDList validates `mx-smi --show-process -i <idx>` output and returns unique positive PIDs.
func ParseMxSmiPIDList(stdout, stderr string) ([]int, error) {
	errLow := strings.ToLower(stderr)
	if strings.Contains(errLow, "driver not initialized") ||
		strings.Contains(errLow, "error:") ||
		strings.Contains(errLow, "failed to") ||
		strings.Contains(errLow, "unavailable") ||
		strings.TrimSpace(stdout) == "" {
		return nil, fmt.Errorf("mx-smi unavailable: %s", strings.TrimSpace(stderr))
	}
	outLow := strings.ToLower(stdout)
	if strings.Contains(outLow, "no running process") ||
		strings.Contains(outLow, "no process") ||
		strings.Contains(outLow, "no active process") ||
		strings.TrimSpace(outLow) == "none" {
		return nil, nil
	}
	pids := make(map[int]struct{})
	var ordered []int
	add := func(pid int) {
		if pid > 0 {
			if _, ok := pids[pid]; !ok {
				pids[pid] = struct{}{}
				ordered = append(ordered, pid)
			}
		}
	}
	for _, m := range mxPidKVRe.FindAllStringSubmatch(stdout, -1) {
		if pid, err := strconv.Atoi(m[1]); err == nil && pid > 0 {
			add(pid)
		}
	}
	if len(ordered) > 0 {
		return ordered, nil
	}
	inTable, unreadRow := false, ""
	for _, rawLine := range strings.Split(stdout, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "+") || strings.HasPrefix(line, "-") || strings.HasPrefix(line, "=") {
			continue
		}
		if strings.HasPrefix(line, "|==") {
			inTable = true // process rows follow the header rule
			continue
		}
		low := strings.ToLower(line)
		if strings.Contains(low, "pid") && (strings.Contains(low, "process") || strings.Contains(low, "gpu") || strings.Contains(low, "name")) {
			continue
		}
		if strings.Contains(line, "|") {
			cols := strings.Split(line, "|")
			var vals []string
			for _, c := range cols {
				cv := strings.TrimSpace(c)
				if cv != "" {
					vals = append(vals, cv)
				}
			}
			// Typical row: | GPU | PID | Type | Process Name | ...
			if len(vals) >= 2 {
				if pid, err := strconv.Atoi(vals[1]); err == nil && pid > 0 {
					add(pid)
					continue
				}
			}
			if len(vals) == 1 {
				// Real mx-smi rows only have outer bars: |  0      2079252      llama-server      58066  |
				if f := strings.Fields(vals[0]); len(f) >= 2 {
					_, gpuErr := strconv.Atoi(f[0])
					if pid, err := strconv.Atoi(f[1]); gpuErr == nil && err == nil && pid > 0 {
						add(pid)
						continue
					}
				}
			}
			if len(vals) >= 1 {
				if pid, err := strconv.Atoi(vals[0]); err == nil && pid > 0 {
					add(pid)
				} else if inTable && unreadRow == "" {
					unreadRow = line
				}
			}
			continue
		}
		fields := strings.Fields(strings.ReplaceAll(line, ",", " "))
		if len(fields) >= 2 {
			// Skip leading GPU index (often 0) when second field is a positive PID.
			if _, err0 := strconv.Atoi(fields[0]); err0 == nil {
				if pid, err1 := strconv.Atoi(fields[1]); err1 == nil && pid > 0 {
					add(pid)
					continue
				}
			}
		} else if len(fields) == 1 {
			if pid, err := strconv.Atoi(fields[0]); err == nil && pid > 0 {
				add(pid)
			}
		}
	}
	if len(ordered) == 0 && unreadRow != "" {
		return nil, fmt.Errorf("mx-smi process table has a row without a readable PID: %q", unreadRow)
	}
	return ordered, nil
}

// ParseMxSmiOpMode parses `mx-smi misc --show-op-mode -i <idx>` output.
// Returns the raw mode label and whether the device is in maintenance mode (1 / Maintenance).
func ParseMxSmiOpMode(stdout string) (string, bool) {
	text := strings.TrimSpace(stdout)
	if text == "" {
		return "", false
	}
	mode := ""
	if m := mxOpModeValueRe.FindStringSubmatch(text); len(m) >= 2 {
		mode = strings.TrimSpace(m[1])
	} else if sec := strings.TrimSpace(mxSmiDeviceSection(text, 0)); sec != "" {
		mode = strings.TrimSpace(strings.Split(sec, "\n")[0])
	} else {
		mode = text
	}
	low := strings.ToLower(mode)
	if strings.Contains(low, "maintenance") {
		return mode, true
	}
	if strings.Contains(low, "normal") {
		return mode, false
	}
	if f := firstIntRe.FindString(mode); f != "" {
		if n, err := strconv.Atoi(f); err == nil {
			return mode, n == 1
		}
	}
	return mode, false
}

// ParseMxSmiUnavailableReasonForDevice parses `mx-smi --show-unavailable-reason` output scoped to deviceIdx.
func ParseMxSmiUnavailableReasonForDevice(stdout string, deviceIdx int) string {
	sec := mxSmiDeviceSection(stdout, deviceIdx)
	for _, rawLine := range strings.Split(sec, "\n") {
		line := strings.TrimSpace(rawLine)
		if isMxSmiBannerLine(line) {
			continue
		}
		lowLine := strings.ToLower(line)
		if lowLine == "unavailable reason" || lowLine == "unavailable reason:" {
			continue
		}
		val := line
		if idx := strings.IndexAny(line, ":="); idx >= 0 {
			key := strings.ToLower(strings.TrimSpace(line[:idx]))
			if key == "suggestion" {
				continue
			}
			val = strings.TrimSpace(line[idx+1:])
		}
		low := strings.ToLower(val)
		if low == "" || low == "none" || low == "n/a" || low == "na" || low == "normal" ||
			low == "available" || low == "0" || low == "no" || low == "ok" ||
			strings.Contains(low, "not support") {
			continue
		}
		return val
	}
	return ""
}

// ParseMxSmiSGPUSlicedForDevice reports whether `mx-smi sgpu --show-mode` shows active sGPU slicing for deviceIdx.
func ParseMxSmiSGPUSlicedForDevice(stdout string, deviceIdx int) bool {
	sec := strings.TrimSpace(mxSmiDeviceSection(stdout, deviceIdx))
	low := strings.ToLower(sec)
	if low == "" || strings.Contains(low, "not support") || mxWordDisableRe.MatchString(low) ||
		strings.Contains(low, "not enabled") || strings.Contains(low, "no sgpu") ||
		strings.Contains(low, "mode: off") || strings.Contains(low, "mode=off") ||
		strings.Contains(low, "mode: none") || strings.Contains(low, "mode=none") {
		return false
	}
	if strings.Contains(low, "best effort") || strings.Contains(low, "fixed share") ||
		strings.Contains(low, "burst share") || strings.Contains(low, "enabled") {
		return true
	}
	for _, line := range strings.Split(low, "\n") {
		if idx := strings.IndexAny(line, ":="); idx >= 0 && strings.Contains(line[:idx], "mode") {
			val := strings.TrimSpace(line[idx+1:])
			if val == "" || val == "0" || val == "off" || val == "none" || val == "disable" || val == "disabled" {
				return false
			}
			return true
		}
	}
	return false
}

// ParseMxSmiSRIOVActive reports whether `mx-smi vm --show-vf -i <idx>` shows active SR-IOV virtual functions.
func ParseMxSmiSRIOVActive(stdout string) bool {
	low := strings.ToLower(strings.TrimSpace(stdout))
	if low == "" || strings.Contains(low, "not support") || strings.Contains(low, "no vf") ||
		strings.Contains(low, "disabled") || strings.Contains(low, "none") {
		return false
	}
	if m := mxVFCountRe.FindStringSubmatch(stdout); len(m) >= 2 {
		if n, err := strconv.Atoi(m[1]); err == nil {
			return n > 0
		}
	}
	for _, rawLine := range strings.Split(stdout, "\n") {
		line := strings.TrimSpace(rawLine)
		ll := strings.ToLower(line)
		if strings.HasPrefix(ll, "vf") && strings.Contains(line, ":") {
			return true
		}
		if strings.Contains(line, "|") && strings.Contains(ll, "vf") && !strings.Contains(ll, "vf count") && !strings.Contains(ll, "vf id") {
			return true
		}
	}
	return false
}

// MxSmiExclusiveStatus summarizes read-only exclusive-use checks for a MetaX GPU.
type MxSmiExclusiveStatus struct {
	OpMode            string
	Maintenance       bool
	UnavailableReason string
	SGPUSliced        bool
	SRIOVActive       bool
	MissingChecks     []string
}

// CheckMxSmiExclusive runs the read-only mx-smi exclusive-use checks without mutating DPM/power or killing processes.
func (g *GPUProbe) CheckMxSmiExclusive(ctx context.Context) MxSmiExclusiveStatus {
	var st MxSmiExclusiveStatus
	dev := strconv.Itoa(g.Config.DeviceIndex)
	run := func(name string, args ...string) (string, bool) {
		res, err := proc.RunIsolated(ctx, proc.RunOptions{Command: append([]string{"mx-smi"}, args...), Timeout: g.timeout()})
		out := string(res.Stdout)
		combined := strings.ToLower(out + "\n" + string(res.Stderr))
		if err != nil {
			if strings.Contains(combined, "not support") || strings.Contains(combined, "unknown") {
				return "", true
			}
			st.MissingChecks = append(st.MissingChecks, name)
			return "", false
		}
		return out, true
	}

	if out, ok := run("mx_op_mode", "misc", "--show-op-mode", "-i", dev); ok {
		st.OpMode, st.Maintenance = ParseMxSmiOpMode(out)
	}
	if out, ok := run("mx_unavailable_reason", "--show-unavailable-reason", "-i", dev); ok {
		st.UnavailableReason = ParseMxSmiUnavailableReasonForDevice(out, g.Config.DeviceIndex)
	}
	if out, ok := run("mx_sgpu_mode", "sgpu", "--show-mode", "-i", dev); ok {
		st.SGPUSliced = ParseMxSmiSGPUSlicedForDevice(out, g.Config.DeviceIndex)
	}
	if out, ok := run("mx_sriov_vf", "vm", "--show-vf", "-i", dev); ok {
		st.SRIOVActive = ParseMxSmiSRIOVActive(out)
	}
	return st
}

// ParsePIDLines returns positive decimal PIDs from lines whose first field is a PID.
func ParsePIDLines(out string) []int {
	var pids []int
	for _, line := range strings.Split(out, "\n") {
		f := strings.Fields(strings.ReplaceAll(line, ",", " "))
		if len(f) == 0 {
			continue
		}
		if pid, err := strconv.Atoi(f[0]); err == nil && pid > 0 {
			pids = append(pids, pid)
		}
	}
	return pids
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

	if g.Config.Backend == "mx-smi" {
		ex := g.CheckMxSmiExclusive(ctx)
		if ex.OpMode != "" {
			rep.Metrics["mx_op_mode"] = ex.OpMode
		}
		rep.Metrics["mx_sgpu_sliced"] = ex.SGPUSliced
		rep.Metrics["mx_sriov_active"] = ex.SRIOVActive
		if ex.UnavailableReason != "" {
			rep.Metrics["mx_unavailable_reason"] = ex.UnavailableReason
		}
		if ex.Maintenance {
			rep.Status = StatusFail
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("mx-smi op-mode in maintenance: %s", ex.OpMode))
		}
		if ex.UnavailableReason != "" {
			rep.Status = StatusFail
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("mx-smi device unavailable: %s", ex.UnavailableReason))
		}
		if ex.SGPUSliced {
			rep.Status = StatusFail
			rep.Reasons = append(rep.Reasons, "mx-smi sGPU slicing is active (device not exclusive)")
		}
		if ex.SRIOVActive {
			rep.Status = StatusFail
			rep.Reasons = append(rep.Reasons, "mx-smi SR-IOV VF is active (device not exclusive)")
		}
		if len(ex.MissingChecks) > 0 {
			rep.Coverage = CoveragePartial
			rep.MissingDimensions = append(rep.MissingDimensions, ex.MissingChecks...)
			if rep.Status == StatusPass {
				rep.Status = StatusWarn
			}
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("mx-smi auxiliary checks unavailable: %s", strings.Join(ex.MissingChecks, ", ")))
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
			if !SwPowerCapOnly(tel.ThrottleReasons) {
				if rep.Status == StatusPass {
					rep.Status = StatusWarn
				}
				rep.Reasons = append(rep.Reasons, fmt.Sprintf("active throttle: %s", tel.ThrottleReasons))
			}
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
