package probe

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const DefaultMockEnvFingerprintKey = "KARSI_MOCK_ENV_FINGERPRINT_JSON"

// EnvProbeConfig configures hardware and toolchain environment fingerprint collection.
type EnvProbeConfig struct {
	ID          string        `json:"id,omitempty"`
	Backend     string        `json:"backend"` // auto | noop | mock | nvidia-smi | rocm-smi | mx-smi
	DeviceIndex int           `json:"device_index"`
	Timeout     time.Duration `json:"timeout,omitempty"`
	MockEnvKey  string        `json:"mock_env_key,omitempty"`
}

// EnvSnapshot holds a vendor-neutral hardware + toolchain snapshot collected by internal/probe.
// Upper layers (L3/L4) map this directly into internal/memory.EnvFingerprint without L0<->L0 coupling.
type EnvSnapshot struct {
	Backend         string            `json:"backend,omitempty"`
	Vendor          string            `json:"vendor,omitempty"`
	DeviceName      string            `json:"device_name,omitempty"`
	Arch            string            `json:"arch,omitempty"`
	DeviceCount     int               `json:"device_count,omitempty"`
	VRAMBytes       int64             `json:"vram_bytes,omitempty"`
	HostOS          string            `json:"host_os,omitempty"`
	IsWSL           bool              `json:"is_wsl,omitempty"`
	DriverVersion   string            `json:"driver_version,omitempty"`
	RuntimeVersion  string            `json:"runtime_version,omitempty"`
	Compiler        string            `json:"compiler,omitempty"`
	CompilerVersion string            `json:"compiler_version,omitempty"`
	OffloadArch     string            `json:"offload_arch,omitempty"`
	KeyEnv          map[string]string `json:"key_env,omitempty"`
}

// EnvProbe implements Probe for hardware/toolchain environment fingerprinting.
type EnvProbe struct {
	Config EnvProbeConfig
}

func (p EnvProbe) ID() string {
	if p.Config.ID != "" {
		return p.Config.ID
	}
	return fmt.Sprintf("env-gpu-%d", p.Config.DeviceIndex)
}

func (p EnvProbe) Kind() Kind { return KindEnvironment }

func (p EnvProbe) Check(ctx context.Context) Report {
	start := time.Now()
	rep := Report{
		ProbeID:  p.ID(),
		Kind:     KindEnvironment,
		Status:   StatusPass,
		Coverage: CoverageComplete,
		Metrics:  map[string]any{},
	}
	snap, err := CollectEnvSnapshot(ctx, p.Config)
	if err != nil {
		rep.Status = StatusFail
		rep.Coverage = CoveragePartial
		rep.Reasons = []string{err.Error()}
		rep.DurationMs = time.Since(start).Milliseconds()
		rep.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
		return rep
	}
	rep.Metrics["backend"] = snap.Backend
	rep.Metrics["vendor"] = snap.Vendor
	rep.Metrics["device_name"] = snap.DeviceName
	rep.Metrics["arch"] = snap.Arch
	rep.Metrics["device_count"] = snap.DeviceCount
	rep.Metrics["vram_bytes"] = snap.VRAMBytes
	rep.Metrics["host_os"] = snap.HostOS
	rep.Metrics["is_wsl"] = snap.IsWSL
	if snap.DriverVersion != "" {
		rep.Metrics["driver_version"] = snap.DriverVersion
	}
	if snap.Compiler != "" {
		rep.Metrics["compiler"] = snap.Compiler
	}
	if snap.CompilerVersion != "" {
		rep.Metrics["compiler_version"] = snap.CompilerVersion
	}
	if snap.OffloadArch != "" {
		rep.Metrics["offload_arch"] = snap.OffloadArch
	}
	if len(snap.KeyEnv) > 0 {
		rep.Metrics["key_env_count"] = len(snap.KeyEnv)
	}
	if snap.DeviceName == "" {
		rep.Status = StatusWarn
		rep.Coverage = CoveragePartial
		rep.MissingDimensions = append(rep.MissingDimensions, "gpu_identity")
		rep.Reasons = append(rep.Reasons, "no GPU identity detected; returned host/toolchain snapshot only")
	}
	rep.DurationMs = time.Since(start).Milliseconds()
	rep.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	return rep
}

// CollectFilteredKeyEnv returns non-secret GPU/compiler runtime environment variables.
func CollectFilteredKeyEnv(environ []string) map[string]string {
	prefixes := []string{"MACA_", "TRITON_", "HSA_", "HIP_", "CUDA_", "ROCM_"}
	secretSubstrs := []string{"KEY", "TOKEN", "SECRET", "PASS", "AUTH", "COOKIE", "CREDENTIAL"}
	out := map[string]string{}
	for _, kv := range environ {
		k, v, ok := strings.Cut(kv, "=")
		if !ok || k == "" || v == "" {
			continue
		}
		ku := strings.ToUpper(strings.TrimSpace(k))
		matched := false
		for _, pfx := range prefixes {
			if strings.HasPrefix(ku, pfx) {
				matched = true
				break
			}
		}
		if !matched {
			continue
		}
		blocked := false
		for _, s := range secretSubstrs {
			if strings.Contains(ku, s) {
				blocked = true
				break
			}
		}
		if blocked {
			continue
		}
		out[k] = v
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func detectWSL() bool {
	if runtime.GOOS != "linux" {
		return false
	}
	b, err := os.ReadFile("/proc/version")
	if err != nil {
		return false
	}
	low := strings.ToLower(string(b))
	return strings.Contains(low, "microsoft") || strings.Contains(low, "wsl")
}

// CollectEnvSnapshot gathers hardware identity, driver/compiler version, and filtered key env vars.
func CollectEnvSnapshot(ctx context.Context, cfg EnvProbeConfig) (EnvSnapshot, error) {
	backend := strings.ToLower(strings.TrimSpace(cfg.Backend))
	if backend == "" {
		backend = "auto"
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = 5 * time.Second
	}
	mockKey := cfg.MockEnvKey
	if mockKey == "" {
		mockKey = DefaultMockEnvFingerprintKey
	}

	if backend == "mock" {
		raw := strings.TrimSpace(os.Getenv(mockKey))
		if raw == "" {
			return EnvSnapshot{
				Backend: "mock",
				HostOS:  runtime.GOOS,
				KeyEnv:  CollectFilteredKeyEnv(os.Environ()),
			}, nil
		}
		var snap EnvSnapshot
		if err := json.Unmarshal([]byte(raw), &snap); err != nil {
			return EnvSnapshot{}, fmt.Errorf("invalid %s JSON: %w", mockKey, err)
		}
		if snap.HostOS == "" {
			snap.HostOS = runtime.GOOS
		}
		if len(snap.KeyEnv) == 0 {
			snap.KeyEnv = CollectFilteredKeyEnv(os.Environ())
		}
		return snap, nil
	}

	snap := EnvSnapshot{
		Backend: backend,
		HostOS:  runtime.GOOS,
		IsWSL:   detectWSL(),
		KeyEnv:  CollectFilteredKeyEnv(os.Environ()),
	}
	if backend == "noop" {
		return snap, nil
	}

	order := []string{backend}
	if backend == "auto" {
		order = []string{"mx-smi", "nvidia-smi", "rocm-smi"}
	}

	var lastErr error
	for _, b := range order {
		idSnap, ok, err := probeGPUIdentity(ctx, b, cfg.DeviceIndex, timeout)
		if err != nil {
			lastErr = err
			if backend != "auto" {
				return snap, err
			}
			continue
		}
		if ok {
			snap.Backend = idSnap.Backend
			snap.Vendor = idSnap.Vendor
			snap.DeviceName = idSnap.DeviceName
			snap.Arch = idSnap.Arch
			snap.DeviceCount = idSnap.DeviceCount
			snap.VRAMBytes = idSnap.VRAMBytes
			snap.DriverVersion = idSnap.DriverVersion
			snap.OffloadArch = idSnap.OffloadArch
			break
		}
	}
	if backend == "auto" && snap.DeviceName == "" && lastErr != nil {
		// Graceful fallback: return host/toolchain snapshot without error.
		snap.Backend = "cpu"
	}

	comp, compVer := probeCompilerVersion(ctx, snap.Backend, timeout)
	if comp != "" {
		snap.Compiler = comp
		snap.CompilerVersion = compVer
	}
	return snap, nil
}

func probeGPUIdentity(ctx context.Context, backend string, deviceIdx int, timeout time.Duration) (EnvSnapshot, bool, error) {
	switch backend {
	case "nvidia-smi":
		res, err := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{
				"nvidia-smi",
				"--id=" + strconv.Itoa(deviceIdx),
				"--query-gpu=name,driver_version,memory.total,compute_cap,count",
				"--format=csv,noheader,nounits",
			},
			Timeout: timeout,
		})
		if err != nil {
			return EnvSnapshot{}, false, fmt.Errorf("nvidia-smi identity failed: %w", err)
		}
		s, err := ParseNvidiaSMIIdentity(string(res.Stdout))
		if err != nil {
			return EnvSnapshot{}, false, err
		}
		return s, true, nil

	case "rocm-smi":
		res, err := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{"rocm-smi", "-d", strconv.Itoa(deviceIdx), "--showproductname", "--showdriverversion", "--showmeminfo", "vram"},
			Timeout: timeout,
		})
		if err != nil {
			return EnvSnapshot{}, false, fmt.Errorf("rocm-smi identity failed: %w", err)
		}
		s, err := ParseRocmSMIIdentity(string(res.Stdout))
		if err != nil {
			return EnvSnapshot{}, false, err
		}
		return s, true, nil

	case "mx-smi":
		res, err := proc.RunIsolated(ctx, proc.RunOptions{
			Command: []string{"mx-smi", "-i", strconv.Itoa(deviceIdx)},
			Timeout: timeout,
		})
		if err != nil {
			return EnvSnapshot{}, false, fmt.Errorf("mx-smi identity failed: %w", err)
		}
		s, err := ParseMxSMIIdentity(string(res.Stdout))
		if err != nil {
			return EnvSnapshot{}, false, err
		}
		if s.Arch == "" {
			for _, archCmd := range [][]string{{"__metaxgpu_arch"}, {"/opt/maca/bin/__metaxgpu_arch"}} {
				ares, aerr := proc.RunIsolated(ctx, proc.RunOptions{
					Command: archCmd,
					Env:     []string{"MACA_PATH=/opt/maca", "LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/tools/cu-bridge/lib"},
					Timeout: timeout,
				})
				if aerr != nil {
					continue
				}
				if m := mxArchRe.FindStringSubmatch(string(ares.Stdout) + "\n" + string(ares.Stderr)); len(m) == 2 {
					s.Arch = strings.ToLower(m[1])
					s.OffloadArch = s.Arch
					break
				}
			}
		}
		return s, true, nil

	default:
		return EnvSnapshot{}, false, fmt.Errorf("unsupported environment probe backend %q", backend)
	}
}

func probeCompilerVersion(ctx context.Context, backend string, timeout time.Duration) (string, string) {
	var candidates [][]string
	switch backend {
	case "maca":
		candidates = [][]string{{"mxcc", "--version"}, {"/opt/maca/mxgpu_llvm/bin/mxcc", "--version"}, {"nvcc", "--version"}, {"hipcc", "--version"}}
	case "cuda":
		candidates = [][]string{{"nvcc", "--version"}}
	case "rocm":
		candidates = [][]string{{"hipcc", "--version"}}
	default:
		candidates = [][]string{{"mxcc", "--version"}, {"/opt/maca/mxgpu_llvm/bin/mxcc", "--version"}, {"nvcc", "--version"}, {"hipcc", "--version"}}
	}
	for _, cmd := range candidates {
		res, err := proc.RunIsolated(ctx, proc.RunOptions{Command: cmd, Timeout: timeout})
		if err != nil {
			continue
		}
		ver := ParseCompilerVersion(cmd[0], string(res.Stdout)+"\n"+string(res.Stderr))
		if ver != "" {
			return cmd[0], ver
		}
	}
	return "", ""
}

// ParseNvidiaSMIIdentity parses CSV output from:
// `nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,count --format=csv,noheader,nounits`.
func ParseNvidiaSMIIdentity(stdout string) (EnvSnapshot, error) {
	line := strings.TrimSpace(strings.Split(strings.TrimSpace(stdout), "\n")[0])
	if line == "" {
		return EnvSnapshot{}, fmt.Errorf("nvidia-smi identity output is empty")
	}
	parts := strings.Split(line, ",")
	if len(parts) < 2 {
		return EnvSnapshot{}, fmt.Errorf("unexpected nvidia-smi identity CSV: %q", line)
	}
	s := EnvSnapshot{
		Backend:       "cuda",
		Vendor:        "NVIDIA",
		DeviceName:    strings.TrimSpace(parts[0]),
		DriverVersion: strings.TrimSpace(parts[1]),
		DeviceCount:   1,
	}
	if len(parts) >= 3 {
		if mb, err := strconv.ParseInt(strings.TrimSpace(parts[2]), 10, 64); err == nil && mb > 0 {
			s.VRAMBytes = mb * 1024 * 1024
		}
	}
	if len(parts) >= 4 {
		cc := strings.TrimSpace(parts[3])
		if cc != "" && !strings.EqualFold(cc, "[N/A]") {
			s.Arch = "sm_" + strings.ReplaceAll(cc, ".", "")
			s.OffloadArch = s.Arch
		}
	}
	if len(parts) >= 5 {
		if cnt, err := strconv.Atoi(strings.TrimSpace(parts[4])); err == nil && cnt > 0 {
			s.DeviceCount = cnt
		}
	}
	return s, nil
}

var (
	rocmCardSeriesRe = regexp.MustCompile(`(?i)(?:card series|card model)\s*:\s*(.+)`)
	rocmDriverRe     = regexp.MustCompile(`(?i)driver version\s*:\s*(\S+)`)
	rocmGFXRe        = regexp.MustCompile(`(?i)\b(gfx\d+[a-z0-9]*)\b`)
	rocmVRAMRe       = regexp.MustCompile(`(?i)vram total memory\s*\(b\)\s*:\s*(\d+)`)
	mxProductKVRe    = regexp.MustCompile(`(?i)(?:product\s+name|device\s+name|card\s+series|card\s+model)\s*[:=]\s*([^\r\n|]+)`)
	mxTableDevRe     = regexp.MustCompile(`(?i)\|\s*\d+\s+((?:MetaX|MX)[A-Za-z0-9._ -]*?)\s*\|`)
	mxHeaderDevRe    = regexp.MustCompile(`(?i)\bGPU#\s*\d+\s+([A-Za-z0-9._-]+)`)
	mxInlineDevRe    = regexp.MustCompile(`(?i)\b(MetaX\s+[A-Z0-9][A-Za-z0-9._-]*)`)
	mxKernelDriverRe = regexp.MustCompile(`(?i)kernel\s*mode\s*driver\s*version\s*[:=]\s*([0-9][0-9A-Za-z._-]*)`)
	mxDriverRe       = regexp.MustCompile(`(?i)driver\s*version\s*[:=]\s*([0-9][0-9A-Za-z._-]*)`)
	mxToolVersionRe  = regexp.MustCompile(`(?i)mx-smi\s*version\s*[:=]\s*([0-9][0-9A-Za-z._-]*)`)
	mxAttachedGPUsRe = regexp.MustCompile(`(?i)\battached\s+gpus\s*[:=]\s*(\d+)\b`)
	mxVRAMTotalRe    = regexp.MustCompile(`(?i)/\s*(\d+)\s*(MiB|GiB|MB|GB)\b`)
	mxVRAMMBRe       = regexp.MustCompile(`(?i)\b(\d+)\s*(MiB|GiB|MB|GB)\b`)
	mxArchRe         = regexp.MustCompile(`(?i)\b(xcore\d+)\b`)
	macaSDKVerRe     = regexp.MustCompile(`(?i)\bmaca[-_ ]v?(\d+\.\d+(?:\.\d+){0,2})\b`)
	semverRe         = regexp.MustCompile(`\b(?:release\s+|version\s+|V)?(\d+\.\d+(?:\.\d+)?)\b`)
)

// ParseRocmSMIIdentity parses product name, driver version, optional gfx arch, and VRAM bytes.
func ParseRocmSMIIdentity(stdout string) (EnvSnapshot, error) {
	if strings.TrimSpace(stdout) == "" {
		return EnvSnapshot{}, fmt.Errorf("rocm-smi identity output is empty")
	}
	s := EnvSnapshot{
		Backend:     "rocm",
		Vendor:      "AMD",
		DeviceCount: 1,
	}
	if m := rocmCardSeriesRe.FindStringSubmatch(stdout); len(m) == 2 {
		s.DeviceName = strings.TrimSpace(m[1])
	}
	if m := rocmDriverRe.FindStringSubmatch(stdout); len(m) == 2 {
		s.DriverVersion = strings.TrimSpace(m[1])
	}
	if m := rocmGFXRe.FindStringSubmatch(stdout); len(m) == 2 {
		s.Arch = strings.ToLower(m[1])
		s.OffloadArch = s.Arch
	}
	if m := rocmVRAMRe.FindStringSubmatch(stdout); len(m) == 2 {
		if b, err := strconv.ParseInt(m[1], 10, 64); err == nil && b > 0 {
			s.VRAMBytes = b
		}
	}
	if s.DeviceName == "" && s.Arch == "" && s.DriverVersion == "" {
		return EnvSnapshot{}, fmt.Errorf("could not parse rocm-smi identity fields")
	}
	return s, nil
}

func parseMxDeviceName(stdout string) string {
	isBanner := func(cand string) bool {
		low := strings.ToLower(strings.TrimSpace(cand))
		return low == "" || strings.Contains(low, "system") || strings.Contains(low, "management") || strings.Contains(low, "interface")
	}
	for _, re := range []*regexp.Regexp{mxProductKVRe, mxTableDevRe, mxHeaderDevRe, mxInlineDevRe} {
		for _, m := range re.FindAllStringSubmatch(stdout, -1) {
			if len(m) >= 2 && !isBanner(m[1]) {
				return strings.TrimSpace(m[1])
			}
		}
	}
	return ""
}

// ParseMxSMIIdentity parses MetaX mx-smi summary output into an EnvSnapshot.
func ParseMxSMIIdentity(stdout string) (EnvSnapshot, error) {
	if strings.TrimSpace(stdout) == "" {
		return EnvSnapshot{}, fmt.Errorf("mx-smi identity output is empty")
	}
	s := EnvSnapshot{
		Backend:     "maca",
		Vendor:      "MetaX",
		DeviceCount: 1,
	}
	s.DeviceName = parseMxDeviceName(stdout)
	for _, re := range []*regexp.Regexp{mxKernelDriverRe, mxDriverRe, mxToolVersionRe} {
		if m := re.FindStringSubmatch(stdout); len(m) == 2 {
			s.DriverVersion = strings.TrimSpace(m[1])
			break
		}
	}
	if m := mxAttachedGPUsRe.FindStringSubmatch(stdout); len(m) == 2 {
		if cnt, err := strconv.Atoi(strings.TrimSpace(m[1])); err == nil && cnt > 0 {
			s.DeviceCount = cnt
		}
	}
	if m := mxArchRe.FindStringSubmatch(stdout); len(m) == 2 {
		s.Arch = strings.ToLower(m[1])
		s.OffloadArch = s.Arch
	} else if s.DeviceName != "" {
		if cls := verify.ClassifyArch(s.DeviceName); cls.Chip != "" {
			s.Arch = cls.Chip
			s.OffloadArch = cls.Chip
		}
	}
	vramMatch := mxVRAMTotalRe.FindStringSubmatch(stdout)
	if len(vramMatch) != 3 {
		vramMatch = mxVRAMMBRe.FindStringSubmatch(stdout)
	}
	if len(vramMatch) == 3 {
		if n, err := strconv.ParseInt(vramMatch[1], 10, 64); err == nil && n > 0 {
			switch strings.ToUpper(vramMatch[2]) {
			case "GIB", "GB":
				s.VRAMBytes = n * 1024 * 1024 * 1024
			default:
				s.VRAMBytes = n * 1024 * 1024
			}
		}
	}
	if s.DeviceName == "" && s.Arch == "" && s.DriverVersion == "" {
		return EnvSnapshot{}, fmt.Errorf("could not parse mx-smi identity fields")
	}
	return s, nil
}

// ParseCompilerVersion extracts the semantic version number from compiler --version output.
func ParseCompilerVersion(compiler, output string) string {
	lowComp := strings.ToLower(compiler)
	lowOut := strings.ToLower(output)
	if strings.Contains(lowComp, "mxcc") || strings.Contains(lowOut, "mxcc") {
		if m := macaSDKVerRe.FindStringSubmatch(output); len(m) == 2 {
			return m[1]
		}
	}
	for _, line := range strings.Split(output, "\n") {
		ln := strings.TrimSpace(line)
		if ln == "" {
			continue
		}
		if m := semverRe.FindStringSubmatch(ln); len(m) == 2 {
			return m[1]
		}
	}
	return ""
}
