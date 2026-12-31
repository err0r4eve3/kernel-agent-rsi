package memory

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	HardwareProfileSchema = "karsi-hardware-profile/v1"

	HardwareScopeHardware  = "hardware"
	HardwareScopeToolchain = "toolchain"

	HardwareStatusVerified  = "verified"
	HardwareStatusTentative = "tentative"
	HardwareStatusStale     = "stale"
	HardwareStatusRefuted   = "refuted"
)

// HardwareFingerprint identifies the physical accelerator and host properties
// that remain invariant across compiler/driver upgrades.
type HardwareFingerprint struct {
	Backend       string `json:"backend,omitempty"`
	Vendor        string `json:"vendor,omitempty"`
	DeviceName    string `json:"device_name,omitempty"`
	Arch          string `json:"arch,omitempty"`
	DeviceCount   int    `json:"device_count,omitempty"`
	VRAMBytes     int64  `json:"vram_bytes,omitempty"`
	HostOS        string `json:"host_os,omitempty"`
	IsWSL         bool   `json:"is_wsl,omitempty"`
	ClockLockable *bool  `json:"clock_lockable,omitempty"`
	HardwareID    string `json:"hardware_id,omitempty"`
}

// ToolchainFingerprint identifies the software stack whose changes invalidate
// toolchain-scoped empirical measurements and compiler quirks.
type ToolchainFingerprint struct {
	DriverVersion   string            `json:"driver_version,omitempty"`
	RuntimeVersion  string            `json:"runtime_version,omitempty"`
	Compiler        string            `json:"compiler,omitempty"`
	CompilerVersion string            `json:"compiler_version,omitempty"`
	OffloadArch     string            `json:"offload_arch,omitempty"`
	KeyEnv          map[string]string `json:"key_env,omitempty"`
	ToolchainID     string            `json:"toolchain_id,omitempty"`
}

// EnvFingerprint combines physical hardware identity and toolchain identity.
type EnvFingerprint struct {
	Hardware  HardwareFingerprint  `json:"hardware"`
	Toolchain ToolchainFingerprint `json:"toolchain"`
	ProfileID string               `json:"profile_id,omitempty"`
}

// HardwareMetric stores one empirical or datasheet numeric hardware fact.
type HardwareMetric struct {
	Key        string  `json:"key"`
	Value      float64 `json:"value"`
	Unit       string  `json:"unit,omitempty"`
	Scope      string  `json:"scope,omitempty"`  // hardware | toolchain
	Method     string  `json:"method,omitempty"` // datasheet | microbench | profiler | ab_eval | probe
	Status     string  `json:"status,omitempty"` // verified | tentative | stale | refuted
	EpisodeID  string  `json:"episode_id,omitempty"`
	Confidence string  `json:"confidence,omitempty"`
	MeasuredAt string  `json:"measured_at,omitempty"`
	Notes      string  `json:"notes,omitempty"`

	local bool            // read from the runtime directory of this machine, not from a public profile
	under *HardwareMetric // the verified public entry that this one replaced
}

// HardwareFinding stores one qualitative hardware or compiler behavior finding.
type HardwareFinding struct {
	ID         string `json:"id"`
	Category   string `json:"category,omitempty"` // quirk | cliff | compiler | noise | env
	Summary    string `json:"summary"`
	Scope      string `json:"scope,omitempty"`  // hardware | toolchain
	Status     string `json:"status,omitempty"` // verified | tentative | stale | refuted
	EpisodeID  string `json:"episode_id,omitempty"`
	Evidence   string `json:"evidence,omitempty"`
	MeasuredAt string `json:"measured_at,omitempty"`

	local bool             // read from the runtime directory of this machine, not from a public profile
	under *HardwareFinding // the verified public entry that this one replaced
}

// HardwareProfile is the file-backed knowledge record for a GPU/host environment.
type HardwareProfile struct {
	Schema      string                    `json:"schema"`
	ID          string                    `json:"id"`
	Public      bool                      `json:"public,omitempty"`
	Fingerprint EnvFingerprint            `json:"fingerprint"`
	ArchSpec    *verify.ArchSpec          `json:"arch_spec,omitempty"`
	Metrics     map[string]HardwareMetric `json:"metrics,omitempty"`
	Findings    []HardwareFinding         `json:"findings,omitempty"`
	UpdatedAt   string                    `json:"updated_at"`

	hasPublicBase bool // the public profile with the same ID lies under the local entries
}

func isDirPath(path string) bool {
	if strings.TrimSpace(path) == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

// DiscoverPublicHardwareDir resolves the public hardware/profiles directory from an explicit
// override, KARSI_HARDWARE_DIR, ./hardware/profiles, or paths relative to the running executable.
func DiscoverPublicHardwareDir(explicit string) string {
	cwd, _ := os.Getwd()
	exePath, _ := os.Executable()
	return discoverPublicHardwareDirFrom(explicit, os.Getenv("KARSI_HARDWARE_DIR"), cwd, exePath)
}

func discoverPublicHardwareDirFrom(explicit, envDir, cwd, exePath string) string {
	explicit = strings.TrimSpace(explicit)
	if explicit != "" {
		if sub := filepath.Join(explicit, "profiles"); isDirPath(sub) {
			return sub
		}
		return explicit
	}
	envDir = strings.TrimSpace(envDir)
	if envDir != "" && isDirPath(envDir) {
		if sub := filepath.Join(envDir, "profiles"); isDirPath(sub) {
			return sub
		}
		return envDir
	}
	if cwd != "" {
		cand := filepath.Join(cwd, "hardware", "profiles")
		if isDirPath(cand) {
			return cand
		}
	}
	if exePath != "" {
		resolved := exePath
		if r, err := filepath.EvalSymlinks(exePath); err == nil {
			resolved = r
		}
		exeDir := filepath.Dir(resolved)
		for _, cand := range []string{
			filepath.Join(exeDir, "hardware", "profiles"),
			filepath.Join(exeDir, "..", "hardware", "profiles"),
			filepath.Join(exeDir, "..", "share", "kernel-agent-rsi", "hardware", "profiles"),
		} {
			if isDirPath(cand) {
				if abs, err := filepath.Abs(cand); err == nil {
					return abs
				}
				return cand
			}
		}
	}
	return filepath.Join("hardware", "profiles")
}

func shortHash12(raw string) string {
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:])[:12]
}

// ComputeHardwareID computes a deterministic 12-hex ID over physical hardware identity.
func ComputeHardwareID(hw HardwareFingerprint) string {
	parts := []string{
		strings.ToLower(strings.TrimSpace(hw.Backend)),
		strings.ToLower(strings.TrimSpace(hw.Vendor)),
		strings.ToLower(strings.TrimSpace(hw.DeviceName)),
		strings.ToLower(strings.TrimSpace(hw.Arch)),
		strconv.FormatInt(hw.VRAMBytes, 10),
	}
	return shortHash12(strings.Join(parts, "|"))
}

// ComputeToolchainID computes a deterministic 12-hex ID over driver/runtime/compiler/key env.
func ComputeToolchainID(tc ToolchainFingerprint) string {
	parts := []string{
		strings.ToLower(strings.TrimSpace(tc.DriverVersion)),
		strings.ToLower(strings.TrimSpace(tc.RuntimeVersion)),
		strings.ToLower(strings.TrimSpace(tc.Compiler)),
		strings.ToLower(strings.TrimSpace(tc.CompilerVersion)),
		strings.ToLower(strings.TrimSpace(tc.OffloadArch)),
	}
	if len(tc.KeyEnv) > 0 {
		keys := make([]string, 0, len(tc.KeyEnv))
		for k := range tc.KeyEnv {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			parts = append(parts, k+"="+strings.TrimSpace(tc.KeyEnv[k]))
		}
	}
	return shortHash12(strings.Join(parts, "|"))
}

var slugCleanRe = regexp.MustCompile(`[^a-z0-9]+`)

func normalizeSlug(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = slugCleanRe.ReplaceAllString(s, "-")
	s = strings.Trim(s, "-")
	if len(s) > 36 {
		// byte-cut: slugCleanRe keeps ASCII only
		s = strings.Trim(s[:36], "-")
	}
	return s
}

// CanonicalProfileID builds a deterministic, human-readable profile ID from an EnvFingerprint.
func CanonicalProfileID(fp EnvFingerprint) string {
	hwID := fp.Hardware.HardwareID
	if hwID == "" {
		hwID = ComputeHardwareID(fp.Hardware)
	}
	tcID := fp.Toolchain.ToolchainID
	if tcID == "" {
		tcID = ComputeToolchainID(fp.Toolchain)
	}
	label := normalizeSlug(fp.Hardware.Arch)
	if dev := normalizeSlug(fp.Hardware.DeviceName); dev != "" {
		if label != "" && !strings.Contains(dev, label) {
			label = dev + "-" + label
		} else {
			label = dev
		}
	}
	if label == "" {
		label = normalizeSlug(fp.Hardware.Backend)
	}
	if label == "" {
		label = "device"
	}
	hw8 := hwID
	if len(hw8) > 8 {
		hw8 = hw8[:8]
	}
	if hasToolchainData(fp.Toolchain) {
		tc8 := tcID
		if len(tc8) > 8 {
			tc8 = tc8[:8]
		}
		return SafeID(fmt.Sprintf("%s-%s-%s", label, hw8, tc8))
	}
	return SafeID(fmt.Sprintf("%s-%s", label, hw8))
}

func hasToolchainData(tc ToolchainFingerprint) bool {
	return strings.TrimSpace(tc.DriverVersion) != "" ||
		strings.TrimSpace(tc.RuntimeVersion) != "" ||
		strings.TrimSpace(tc.Compiler) != "" ||
		strings.TrimSpace(tc.CompilerVersion) != "" ||
		strings.TrimSpace(tc.OffloadArch) != "" ||
		len(tc.KeyEnv) > 0
}

func normalizeFingerprint(fp EnvFingerprint) EnvFingerprint {
	fp.Hardware.HardwareID = ComputeHardwareID(fp.Hardware)
	fp.Toolchain.ToolchainID = ComputeToolchainID(fp.Toolchain)
	if strings.TrimSpace(fp.ProfileID) == "" {
		fp.ProfileID = CanonicalProfileID(fp)
	}
	return fp
}

func normalizeScope(scope, key string) string {
	s := strings.ToLower(strings.TrimSpace(scope))
	if s == HardwareScopeHardware || s == HardwareScopeToolchain {
		return s
	}
	kl := strings.ToLower(strings.TrimSpace(key))
	if strings.HasPrefix(kl, "topology.") || strings.HasPrefix(kl, "memory.size") || strings.HasPrefix(kl, "cache.") {
		return HardwareScopeHardware
	}
	return HardwareScopeToolchain
}

func normalizeStatus(status string) string {
	switch strings.ToLower(strings.TrimSpace(status)) {
	case HardwareStatusVerified:
		return HardwareStatusVerified
	case HardwareStatusTentative:
		return HardwareStatusTentative
	case HardwareStatusStale:
		return HardwareStatusStale
	case HardwareStatusRefuted:
		return HardwareStatusRefuted
	default:
		return ""
	}
}

func (s *Store) redactFreeText(text string) (string, error) {
	if s == nil || s.Verifier == nil || text == "" {
		return text, nil
	}
	red, _, err := s.Verifier.RedactSecrets(text)
	if err != nil {
		return "", err
	}
	return red, nil
}

func (s *Store) lockHardware() (func(), error) {
	if err := os.MkdirAll(s.hardwareDir(), 0o755); err != nil {
		return nil, err
	}
	return proc.LockFile(context.Background(), filepath.Join(s.hardwareDir(), "hardware.lock"))
}

func loadHardwareProfileFile(path string, fromPublic bool) (HardwareProfile, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return HardwareProfile{}, err
	}
	var p HardwareProfile
	if err := json.Unmarshal(b, &p); err != nil {
		return HardwareProfile{}, fmt.Errorf("parse hardware profile %q: %w", path, err)
	}
	if p.Schema == "" {
		p.Schema = HardwareProfileSchema
	}
	p.Fingerprint = normalizeFingerprint(p.Fingerprint)
	if strings.TrimSpace(p.ID) == "" {
		base := strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
		if base != "" {
			p.ID = base
		} else {
			p.ID = p.Fingerprint.ProfileID
		}
	}
	if fromPublic {
		p.Public = true
	}
	if p.Metrics != nil {
		for k, m := range p.Metrics {
			if m.Key == "" {
				m.Key = k
			}
			m.Scope = normalizeScope(m.Scope, m.Key)
			if m.Status == "" {
				m.Status = HardwareStatusVerified
			}
			m.local = !fromPublic
			p.Metrics[k] = m
		}
	}
	for i := range p.Findings {
		p.Findings[i].Scope = normalizeScope(p.Findings[i].Scope, p.Findings[i].Category)
		if p.Findings[i].Status == "" {
			p.Findings[i].Status = HardwareStatusVerified
		}
		p.Findings[i].local = !fromPublic
	}
	return p, nil
}

func cloneHardwareProfile(p HardwareProfile) HardwareProfile {
	cp := p
	if p.Fingerprint.Hardware.ClockLockable != nil {
		v := *p.Fingerprint.Hardware.ClockLockable
		cp.Fingerprint.Hardware.ClockLockable = &v
	}
	if p.Fingerprint.Toolchain.KeyEnv != nil {
		cp.Fingerprint.Toolchain.KeyEnv = make(map[string]string, len(p.Fingerprint.Toolchain.KeyEnv))
		for k, v := range p.Fingerprint.Toolchain.KeyEnv {
			cp.Fingerprint.Toolchain.KeyEnv[k] = v
		}
	}
	if p.ArchSpec != nil {
		cp.ArchSpec = copyArchSpec(p.ArchSpec)
	}
	if p.Metrics != nil {
		cp.Metrics = make(map[string]HardwareMetric, len(p.Metrics))
		for k, m := range p.Metrics {
			cp.Metrics[k] = m
		}
	}
	if p.Findings != nil {
		cp.Findings = append([]HardwareFinding(nil), p.Findings...)
	}
	return cp
}

func copyArchSpec(src *verify.ArchSpec) *verify.ArchSpec {
	if src == nil {
		return nil
	}
	cp := *src
	dupU := func(p *uint64) *uint64 {
		if p == nil {
			return nil
		}
		v := *p
		return &v
	}
	dupF := func(p *float64) *float64 {
		if p == nil {
			return nil
		}
		v := *p
		return &v
	}
	cp.NumCUs = dupU(src.NumCUs)
	cp.WarpSize = dupU(src.WarpSize)
	cp.MaxThreadsPerCU = dupU(src.MaxThreadsPerCU)
	cp.MaxThreadsPerBlock = dupU(src.MaxThreadsPerBlock)
	cp.MaxRegsPerCU = dupU(src.MaxRegsPerCU)
	cp.MaxSharedMemPerCUBytes = dupU(src.MaxSharedMemPerCUBytes)
	cp.MaxSharedMemPerWorkgroupBytes = dupU(src.MaxSharedMemPerWorkgroupBytes)
	cp.L2CacheBytes = dupU(src.L2CacheBytes)
	cp.NumL2Partitions = dupU(src.NumL2Partitions)
	cp.RegAllocGranularity = dupU(src.RegAllocGranularity)
	cp.MaxBlocksPerCU = dupU(src.MaxBlocksPerCU)
	cp.PeakGFLOPS = dupF(src.PeakGFLOPS)
	cp.CopyBandwidthGBPS = dupF(src.CopyBandwidthGBPS)
	cp.PureReadBandwidthGBPS = dupF(src.PureReadBandwidthGBPS)
	cp.PureWriteBandwidthGBPS = dupF(src.PureWriteBandwidthGBPS)
	cp.LaunchFloorUs = dupF(src.LaunchFloorUs)
	return &cp
}

func uint64Ptr(v uint64) *uint64    { return &v }
func float64Ptr(v float64) *float64 { return &v }

func isValidVerifiedMetric(m HardwareMetric) bool {
	return m.Status == HardwareStatusVerified && !math.IsNaN(m.Value) && !math.IsInf(m.Value, 0) && m.Value > 0
}

// metricAllowsSpecFallback tells whether the value in the arch spec still counts. A tentative metric says nothing
// about it; a stale or refuted one takes it away.
func metricAllowsSpecFallback(metrics map[string]HardwareMetric, key string) bool {
	m, ok := metrics[key]
	return !ok || isTentativeMetric(m) || isValidVerifiedMetric(m)
}

func isTentativeMetric(m HardwareMetric) bool {
	return m.Status == "" || m.Status == HardwareStatusTentative
}

// syncArchSpecFromMetrics updates p.ArchSpec from verified (non-stale, non-refuted)
// canonical topology.* and ceiling.* metrics, clearing fields whose recorded metric
// is stale or refuted. A tentative metric leaves the field as it is.
func syncArchSpecFromMetrics(p *HardwareProfile) {
	if p == nil {
		return
	}
	spec := copyArchSpec(p.ArchSpec)
	if spec == nil {
		spec = &verify.ArchSpec{}
	}
	spec.Name = cmp.Or(spec.Name, p.Fingerprint.Hardware.DeviceName, p.Fingerprint.Hardware.Arch, p.ID)
	changed := p.ArchSpec != nil
	clearOrSetUint := func(key string, dst **uint64) {
		m, ok := p.Metrics[key]
		if !ok || isTentativeMetric(m) {
			return
		}
		if isValidVerifiedMetric(m) {
			*dst = uint64Ptr(uint64(math.Round(m.Value)))
		} else {
			*dst = nil
		}
		changed = true
	}
	clearOrSetFloat := func(key string, dst **float64) {
		m, ok := p.Metrics[key]
		if !ok || isTentativeMetric(m) {
			return
		}
		if isValidVerifiedMetric(m) {
			*dst = float64Ptr(m.Value)
		} else {
			*dst = nil
		}
		changed = true
	}
	clearOrSetUint("topology.num_cus", &spec.NumCUs)
	clearOrSetUint("topology.warp_size", &spec.WarpSize)
	clearOrSetUint("topology.max_threads_per_cu", &spec.MaxThreadsPerCU)
	clearOrSetUint("topology.max_threads_per_block", &spec.MaxThreadsPerBlock)
	clearOrSetUint("topology.max_regs_per_cu", &spec.MaxRegsPerCU)
	clearOrSetUint("topology.max_shared_mem_per_cu_bytes", &spec.MaxSharedMemPerCUBytes)
	clearOrSetUint("topology.l2_cache_bytes", &spec.L2CacheBytes)
	clearOrSetUint("topology.num_l2_partitions", &spec.NumL2Partitions)
	clearOrSetUint("topology.max_blocks_per_cu", &spec.MaxBlocksPerCU)
	clearOrSetFloat("ceiling.peak_gflops", &spec.PeakGFLOPS)
	clearOrSetFloat("ceiling.copy_bandwidth_gbps", &spec.CopyBandwidthGBPS)
	clearOrSetFloat("ceiling.pure_read_bandwidth_gbps", &spec.PureReadBandwidthGBPS)
	clearOrSetFloat("ceiling.pure_write_bandwidth_gbps", &spec.PureWriteBandwidthGBPS)
	clearOrSetFloat("ceiling.launch_floor_us", &spec.LaunchFloorUs)
	if changed {
		p.ArchSpec = spec
	}
}

// MergeArchSpec returns a copy of base overlaid with verified (non-stale, non-refuted)
// topology and ceiling metrics from p.
func (p HardwareProfile) MergeArchSpec(base *verify.ArchSpec) *verify.ArchSpec {
	out := copyArchSpec(base)
	if out == nil {
		out = &verify.ArchSpec{}
	}
	if p.ArchSpec != nil {
		if out.Name == "" {
			out.Name = p.ArchSpec.Name
		}
		if p.ArchSpec.NumCUs != nil && *p.ArchSpec.NumCUs > 0 && metricAllowsSpecFallback(p.Metrics, "topology.num_cus") {
			out.NumCUs = uint64Ptr(*p.ArchSpec.NumCUs)
		}
		if p.ArchSpec.WarpSize != nil && *p.ArchSpec.WarpSize > 0 && metricAllowsSpecFallback(p.Metrics, "topology.warp_size") {
			out.WarpSize = uint64Ptr(*p.ArchSpec.WarpSize)
		}
		if p.ArchSpec.MaxThreadsPerCU != nil && *p.ArchSpec.MaxThreadsPerCU > 0 && metricAllowsSpecFallback(p.Metrics, "topology.max_threads_per_cu") {
			out.MaxThreadsPerCU = uint64Ptr(*p.ArchSpec.MaxThreadsPerCU)
		}
		if p.ArchSpec.MaxThreadsPerBlock != nil && *p.ArchSpec.MaxThreadsPerBlock > 0 && metricAllowsSpecFallback(p.Metrics, "topology.max_threads_per_block") {
			out.MaxThreadsPerBlock = uint64Ptr(*p.ArchSpec.MaxThreadsPerBlock)
		}
		if p.ArchSpec.MaxRegsPerCU != nil && *p.ArchSpec.MaxRegsPerCU > 0 && metricAllowsSpecFallback(p.Metrics, "topology.max_regs_per_cu") {
			out.MaxRegsPerCU = uint64Ptr(*p.ArchSpec.MaxRegsPerCU)
		}
		if p.ArchSpec.MaxSharedMemPerCUBytes != nil && *p.ArchSpec.MaxSharedMemPerCUBytes > 0 && metricAllowsSpecFallback(p.Metrics, "topology.max_shared_mem_per_cu_bytes") {
			out.MaxSharedMemPerCUBytes = uint64Ptr(*p.ArchSpec.MaxSharedMemPerCUBytes)
		}
		if p.ArchSpec.MaxSharedMemPerWorkgroupBytes != nil && *p.ArchSpec.MaxSharedMemPerWorkgroupBytes > 0 {
			out.MaxSharedMemPerWorkgroupBytes = uint64Ptr(*p.ArchSpec.MaxSharedMemPerWorkgroupBytes)
		}
		if p.ArchSpec.L2CacheBytes != nil && *p.ArchSpec.L2CacheBytes > 0 && metricAllowsSpecFallback(p.Metrics, "topology.l2_cache_bytes") {
			out.L2CacheBytes = uint64Ptr(*p.ArchSpec.L2CacheBytes)
		}
		if p.ArchSpec.NumL2Partitions != nil && *p.ArchSpec.NumL2Partitions > 0 && metricAllowsSpecFallback(p.Metrics, "topology.num_l2_partitions") {
			out.NumL2Partitions = uint64Ptr(*p.ArchSpec.NumL2Partitions)
		}
		if p.ArchSpec.RegAllocGranularity != nil && *p.ArchSpec.RegAllocGranularity > 0 {
			out.RegAllocGranularity = uint64Ptr(*p.ArchSpec.RegAllocGranularity)
		}
		if p.ArchSpec.MaxBlocksPerCU != nil && *p.ArchSpec.MaxBlocksPerCU > 0 && metricAllowsSpecFallback(p.Metrics, "topology.max_blocks_per_cu") {
			out.MaxBlocksPerCU = uint64Ptr(*p.ArchSpec.MaxBlocksPerCU)
		}
		if p.ArchSpec.PeakGFLOPS != nil && *p.ArchSpec.PeakGFLOPS > 0 && metricAllowsSpecFallback(p.Metrics, "ceiling.peak_gflops") {
			out.PeakGFLOPS = float64Ptr(*p.ArchSpec.PeakGFLOPS)
		}
		if p.ArchSpec.CopyBandwidthGBPS != nil && *p.ArchSpec.CopyBandwidthGBPS > 0 && metricAllowsSpecFallback(p.Metrics, "ceiling.copy_bandwidth_gbps") {
			out.CopyBandwidthGBPS = float64Ptr(*p.ArchSpec.CopyBandwidthGBPS)
		}
		if p.ArchSpec.PureReadBandwidthGBPS != nil && *p.ArchSpec.PureReadBandwidthGBPS > 0 && metricAllowsSpecFallback(p.Metrics, "ceiling.pure_read_bandwidth_gbps") {
			out.PureReadBandwidthGBPS = float64Ptr(*p.ArchSpec.PureReadBandwidthGBPS)
		}
		if p.ArchSpec.PureWriteBandwidthGBPS != nil && *p.ArchSpec.PureWriteBandwidthGBPS > 0 && metricAllowsSpecFallback(p.Metrics, "ceiling.pure_write_bandwidth_gbps") {
			out.PureWriteBandwidthGBPS = float64Ptr(*p.ArchSpec.PureWriteBandwidthGBPS)
		}
		if p.ArchSpec.LaunchFloorUs != nil && *p.ArchSpec.LaunchFloorUs > 0 && metricAllowsSpecFallback(p.Metrics, "ceiling.launch_floor_us") {
			out.LaunchFloorUs = float64Ptr(*p.ArchSpec.LaunchFloorUs)
		}
	}
	for k, m := range p.Metrics {
		if !isValidVerifiedMetric(m) {
			continue
		}
		switch k {
		case "topology.num_cus":
			out.NumCUs = uint64Ptr(uint64(math.Round(m.Value)))
		case "topology.warp_size":
			out.WarpSize = uint64Ptr(uint64(math.Round(m.Value)))
		case "topology.max_threads_per_cu":
			out.MaxThreadsPerCU = uint64Ptr(uint64(math.Round(m.Value)))
		case "topology.max_threads_per_block":
			out.MaxThreadsPerBlock = uint64Ptr(uint64(math.Round(m.Value)))
		case "topology.max_regs_per_cu":
			out.MaxRegsPerCU = uint64Ptr(uint64(math.Round(m.Value)))
		case "topology.max_shared_mem_per_cu_bytes":
			out.MaxSharedMemPerCUBytes = uint64Ptr(uint64(math.Round(m.Value)))
		case "topology.l2_cache_bytes":
			out.L2CacheBytes = uint64Ptr(uint64(math.Round(m.Value)))
		case "topology.num_l2_partitions":
			out.NumL2Partitions = uint64Ptr(uint64(math.Round(m.Value)))
		case "topology.max_blocks_per_cu":
			out.MaxBlocksPerCU = uint64Ptr(uint64(math.Round(m.Value)))
		case "ceiling.peak_gflops":
			out.PeakGFLOPS = float64Ptr(m.Value)
		case "ceiling.copy_bandwidth_gbps":
			out.CopyBandwidthGBPS = float64Ptr(m.Value)
		case "ceiling.pure_read_bandwidth_gbps":
			out.PureReadBandwidthGBPS = float64Ptr(m.Value)
		case "ceiling.pure_write_bandwidth_gbps":
			out.PureWriteBandwidthGBPS = float64Ptr(m.Value)
		case "ceiling.launch_floor_us":
			out.LaunchFloorUs = float64Ptr(m.Value)
		}
	}
	out.Name = cmp.Or(out.Name, p.Fingerprint.Hardware.DeviceName, p.Fingerprint.Hardware.Arch, p.ID)
	return out
}

// SaveHardwareProfile validates, scrubs only secrets from free-text fields,
// syncs ArchSpec, writes atomically to .karsi/hardware/<id>.json, and indexes it.
func (s *Store) SaveHardwareProfile(p HardwareProfile) (HardwareProfile, error) {
	if s == nil {
		return HardwareProfile{}, errors.New("memory store is nil")
	}
	unlock, err := s.lockHardware()
	if err != nil {
		return HardwareProfile{}, err
	}
	defer unlock()
	return s.saveHardwareProfileLocked(p)
}

func (s *Store) redactHardwareProfileText(p *HardwareProfile) error {
	for k, m := range p.Metrics {
		if m.Notes != "" {
			red, err := s.redactFreeText(m.Notes)
			if err != nil {
				return err
			}
			m.Notes = red
		}
		p.Metrics[k] = m
	}
	for i := range p.Findings {
		f := &p.Findings[i]
		if f.Summary != "" {
			red, err := s.redactFreeText(f.Summary)
			if err != nil {
				return err
			}
			f.Summary = red
		}
		if f.Evidence != "" {
			red, err := s.redactFreeText(f.Evidence)
			if err != nil {
				return err
			}
			f.Evidence = red
		}
	}
	return nil
}

func (s *Store) saveHardwareProfileLocked(p HardwareProfile) (HardwareProfile, error) {
	p = cloneHardwareProfile(p)
	p.Schema = HardwareProfileSchema
	p.Fingerprint = normalizeFingerprint(p.Fingerprint)
	if strings.TrimSpace(p.ID) == "" {
		p.ID = p.Fingerprint.ProfileID
	}
	p.ID = SafeID(p.ID)
	p.UpdatedAt = time.Now().UTC().Format(time.RFC3339)

	for k, m := range p.Metrics {
		m.Key = k
		m.Scope = normalizeScope(m.Scope, k)
		if m.Status == "" {
			m.Status = HardwareStatusTentative
		}
		p.Metrics[k] = m
	}
	for i := range p.Findings {
		f := &p.Findings[i]
		f.Scope = normalizeScope(f.Scope, f.Category)
		if f.Status == "" {
			f.Status = HardwareStatusTentative
		}
	}
	if err := s.redactHardwareProfileText(&p); err != nil {
		return HardwareProfile{}, err
	}
	syncArchSpecFromMetrics(&p)

	target := filepath.Join(s.hardwareDir(), p.ID+".json")
	if err := proc.WriteJSON(target, p, 0o644); err != nil {
		return HardwareProfile{}, err
	}
	if err := s.index.Upsert("hardware", p.ID, hardwareIndexTitle(p), hardwareIndexText(p), hardwareEpisodeSources(p)); err != nil {
		return p, err
	}
	return p, nil
}

func hardwareIndexTitle(p HardwareProfile) string {
	name := p.Fingerprint.Hardware.DeviceName
	if name == "" {
		name = p.Fingerprint.Hardware.Arch
	}
	if name == "" {
		name = p.ID
	}
	return fmt.Sprintf("Hardware Profile: %s (%s)", name, p.ID)
}

func hardwareIndexText(p HardwareProfile) string {
	var sb strings.Builder
	sb.WriteString(p.ID)
	sb.WriteByte(' ')
	sb.WriteString(p.Fingerprint.Hardware.Backend)
	sb.WriteByte(' ')
	sb.WriteString(p.Fingerprint.Hardware.Vendor)
	sb.WriteByte(' ')
	sb.WriteString(p.Fingerprint.Hardware.DeviceName)
	sb.WriteByte(' ')
	sb.WriteString(p.Fingerprint.Hardware.Arch)
	sb.WriteByte(' ')
	sb.WriteString(p.Fingerprint.Toolchain.Compiler)
	sb.WriteByte(' ')
	sb.WriteString(p.Fingerprint.Toolchain.OffloadArch)
	sb.WriteByte('\n')
	for k, m := range p.Metrics {
		fmt.Fprintf(&sb, "%s=%g %s [%s] %s\n", k, m.Value, m.Unit, m.Status, m.Notes)
	}
	for _, f := range p.Findings {
		fmt.Fprintf(&sb, "%s %s [%s] %s\n", f.Category, f.Summary, f.Status, f.Evidence)
	}
	return sb.String()
}

func hardwareEpisodeSources(p HardwareProfile) []string {
	seen := map[string]bool{}
	var out []string
	for _, m := range p.Metrics {
		if m.EpisodeID != "" && !seen[m.EpisodeID] {
			seen[m.EpisodeID] = true
			out = append(out, m.EpisodeID)
		}
	}
	for _, f := range p.Findings {
		if f.EpisodeID != "" && !seen[f.EpisodeID] {
			seen[f.EpisodeID] = true
			out = append(out, f.EpisodeID)
		}
	}
	sort.Strings(out)
	return out
}

func (s *Store) loadLocalHardwareProfile(id string) (HardwareProfile, bool, error) {
	if s == nil {
		return HardwareProfile{}, false, nil
	}
	path := filepath.Join(s.hardwareDir(), SafeID(id)+".json")
	p, err := loadHardwareProfileFile(path, false)
	if errors.Is(err, os.ErrNotExist) {
		return HardwareProfile{}, false, nil
	}
	if err != nil {
		return HardwareProfile{}, false, err
	}
	return p, true, nil
}

func walkPublicHardwareProfiles(publicDirs []string, visit func(entName string, p HardwareProfile) bool) {
	for _, dir := range publicDirs {
		if strings.TrimSpace(dir) == "" || !isDirPath(dir) {
			continue
		}
		if sub := filepath.Join(dir, "profiles"); isDirPath(sub) {
			dir = sub
		}
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".json") {
				continue
			}
			p, err := loadHardwareProfileFile(filepath.Join(dir, ent.Name()), true)
			if err != nil {
				continue
			}
			if !visit(ent.Name(), p) {
				return
			}
		}
	}
}

func findPublicHardwareProfile(id string, publicDirs []string) (HardwareProfile, bool) {
	want := SafeID(id)
	var found HardwareProfile
	var ok bool
	walkPublicHardwareProfiles(publicDirs, func(entName string, p HardwareProfile) bool {
		if SafeID(p.ID) == want || strings.TrimSuffix(entName, ".json") == want {
			found = p
			ok = true
			return false
		}
		return true
	})
	return found, ok
}

// GetHardwareProfile looks up a profile by ID. Local entries lie on top of the public profile with that ID.
func (s *Store) GetHardwareProfile(id string, publicDirs ...string) (HardwareProfile, bool, error) {
	if strings.TrimSpace(id) == "" {
		return HardwareProfile{}, false, nil
	}
	local, haveLocal, err := s.loadLocalHardwareProfile(id)
	if err != nil {
		return HardwareProfile{}, false, err
	}
	public, havePublic := findPublicHardwareProfile(id, publicDirs)
	switch {
	case haveLocal && havePublic:
		return overlayHardwareProfile(public, local), true, nil
	case haveLocal:
		return local, true, nil
	}
	return public, havePublic, nil
}

// namesHardware tells whether the fingerprint says which chip it is about.
func (hw HardwareFingerprint) namesHardware() bool {
	return strings.TrimSpace(hw.Arch) != "" || strings.TrimSpace(hw.DeviceName) != ""
}

// overlayHardwareProfile puts the entries of local on top of those of base. A local file often holds only what one
// machine recorded, so the limits that it lacks must still come from base. A tentative entry never hides a verified
// one, and toolchain entries of base are stale when local names another toolchain.
func overlayHardwareProfile(base, local HardwareProfile) HardwareProfile {
	out := cloneHardwareProfile(local)
	out.Public, out.hasPublicBase = false, true
	if hasToolchainData(local.Fingerprint.Toolchain) &&
		local.Fingerprint.Toolchain.ToolchainID != base.Fingerprint.Toolchain.ToolchainID {
		base = markToolchainStale(base, false)
	}
	if !local.Fingerprint.Hardware.namesHardware() {
		out.Fingerprint = cloneHardwareProfile(base).Fingerprint
	}
	if out.Metrics == nil {
		out.Metrics = make(map[string]HardwareMetric, len(base.Metrics))
	}
	for k, m := range base.Metrics {
		cur, ok := out.Metrics[k]
		if !ok || (m.Status == HardwareStatusVerified && !cur.usable()) {
			out.Metrics[k] = m
		} else if m.Status == HardwareStatusVerified {
			cur.under = &m
			out.Metrics[k] = cur
		}
	}
	findings := append([]HardwareFinding(nil), base.Findings...)
	for _, f := range out.Findings {
		i := slices.IndexFunc(findings, f.sameAs)
		switch {
		case i < 0:
			findings = append(findings, f)
		case findings[i].Status != HardwareStatusVerified:
			findings[i] = f
		case f.usable():
			under := findings[i]
			f.under = &under
			findings[i] = f
		}
	}
	out.Findings = findings
	if base.ArchSpec != nil {
		out.ArchSpec = out.MergeArchSpec(base.ArchSpec)
	}
	return out
}

// usable tells whether the entry may replace a verified one: it is verified itself, or it refutes the other.
func (m HardwareMetric) usable() bool {
	return m.Status == HardwareStatusVerified || m.Status == HardwareStatusRefuted
}

func (f HardwareFinding) usable() bool {
	return f.Status == HardwareStatusVerified || f.Status == HardwareStatusRefuted
}

// sameAs tells whether both entries state the same fact. Older profiles have findings without an ID.
func (f HardwareFinding) sameAs(o HardwareFinding) bool {
	return (f.ID != "" && f.ID == o.ID) || (strings.EqualFold(strings.TrimSpace(f.Category), strings.TrimSpace(o.Category)) &&
		strings.EqualFold(strings.TrimSpace(f.Summary), strings.TrimSpace(o.Summary)))
}

// withPublicFacts completes a local profile from the public profile of the same chip that has another ID, such as
// the profile that hw probe writes under the ID of this machine.
func withPublicFacts(p HardwareProfile, profiles []HardwareProfile) HardwareProfile {
	if p.Public || p.hasPublicBase {
		return p
	}
	dev := strings.TrimSpace(p.Fingerprint.Hardware.DeviceName)
	best := -1
	for i, q := range profiles {
		if !(q.Public || q.hasPublicBase) || !verify.SameArch(p.Fingerprint.Hardware.Arch, q.Fingerprint.Hardware.Arch) {
			continue
		}
		if dev != "" && strings.EqualFold(dev, strings.TrimSpace(q.Fingerprint.Hardware.DeviceName)) {
			best = i
			break
		}
		if best < 0 && dev == "" {
			best = i // no device is named, so the chip decides
		}
	}
	if best < 0 {
		return p
	}
	return overlayHardwareProfile(profiles[best], p)
}

// ListHardwareProfiles returns all profiles from publicDirs overlaid by local .karsi/hardware/.
func (s *Store) ListHardwareProfiles(publicDirs ...string) ([]HardwareProfile, error) {
	byID := make(map[string]HardwareProfile)
	walkPublicHardwareProfiles(publicDirs, func(_ string, p HardwareProfile) bool {
		byID[p.ID] = p
		return true
	})
	if s != nil {
		entries, err := os.ReadDir(s.hardwareDir())
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".json") {
				continue
			}
			p, err := loadHardwareProfileFile(filepath.Join(s.hardwareDir(), ent.Name()), false)
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				return nil, err
			}
			if public, ok := byID[p.ID]; ok {
				p = overlayHardwareProfile(public, p)
			}
			byID[p.ID] = p
		}
	}
	out := make([]HardwareProfile, 0, len(byID))
	for _, p := range byID {
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Public != out[j].Public {
			return !out[i].Public
		}
		return out[i].ID < out[j].ID
	})
	return out, nil
}

// markToolchainStale marks the entries that hold for another toolchain only. keepLocal keeps those of this machine:
// a caller that names no toolchain gives no reason to doubt what was measured here. A stale entry gives way to the
// public hardware fact that it replaced, because that one holds for every toolchain.
func markToolchainStale(p HardwareProfile, keepLocal bool) HardwareProfile {
	cp := cloneHardwareProfile(p)
	for k, m := range cp.Metrics {
		if !(keepLocal && m.local) && normalizeScope(m.Scope, k) == HardwareScopeToolchain && m.Status == HardwareStatusVerified {
			m.Status = HardwareStatusStale
			if m.under != nil && normalizeScope(m.under.Scope, k) == HardwareScopeHardware {
				m = *m.under
			}
			cp.Metrics[k] = m
		}
	}
	for i := range cp.Findings {
		f := &cp.Findings[i]
		if !(keepLocal && f.local) && normalizeScope(f.Scope, f.Category) == HardwareScopeToolchain && f.Status == HardwareStatusVerified {
			f.Status = HardwareStatusStale
			if f.under != nil && normalizeScope(f.under.Scope, f.Category) == HardwareScopeHardware {
				*f = *f.under
			}
		}
	}
	syncArchSpecFromMetrics(&cp)
	return cp
}

// MatchHardwareProfile finds the best profile for fp:
//  1. Exact HardwareID + ToolchainID match (prefer local over public).
//  2. Same HardwareID, different ToolchainID (marks toolchain-scoped items stale).
//  3. Fallback match by normalized Arch or DeviceName (marks toolchain-scoped items stale).
func (s *Store) MatchHardwareProfile(fp EnvFingerprint, publicDirs ...string) (HardwareProfile, bool, error) {
	fp = normalizeFingerprint(fp)
	profiles, err := s.ListHardwareProfiles(publicDirs...)
	if err != nil {
		return HardwareProfile{}, false, err
	}
	if len(profiles) == 0 {
		return HardwareProfile{}, false, nil
	}
	// A profile that names no chip has the hardware ID of every other such profile, so it never matches.
	profiles = slices.DeleteFunc(profiles, func(p HardwareProfile) bool { return !p.Fingerprint.Hardware.namesHardware() })
	// Tier 1: exact hardware + toolchain match.
	for _, p := range profiles {
		if p.Fingerprint.Hardware.HardwareID == fp.Hardware.HardwareID &&
			p.Fingerprint.Toolchain.ToolchainID == fp.Toolchain.ToolchainID {
			return withPublicFacts(p, profiles), true, nil
		}
	}
	// Tier 2: same hardware, drifted toolchain.
	for _, p := range profiles {
		if p.Fingerprint.Hardware.HardwareID == fp.Hardware.HardwareID {
			return markToolchainStale(withPublicFacts(p, profiles), !hasToolchainData(fp.Toolchain)), true, nil
		}
	}
	// Tier 3: normalized arch or device name match.
	wantArch := strings.ToLower(strings.TrimSpace(fp.Hardware.Arch))
	wantDev := strings.ToLower(strings.TrimSpace(fp.Hardware.DeviceName))
	for _, p := range profiles {
		pDev := strings.ToLower(strings.TrimSpace(p.Fingerprint.Hardware.DeviceName))
		if verify.SameArch(wantArch, p.Fingerprint.Hardware.Arch) {
			return markToolchainStale(withPublicFacts(p, profiles), !hasToolchainData(fp.Toolchain)), true, nil
		}
		if wantDev != "" && pDev != "" && (wantDev == pDev || strings.Contains(wantDev, pDev) || strings.Contains(pDev, wantDev)) {
			return markToolchainStale(withPublicFacts(p, profiles), !hasToolchainData(fp.Toolchain)), true, nil
		}
	}
	return HardwareProfile{}, false, nil
}

// MatchHardwareProfileExact enforces "Exact and Fail-Loud" lookup for hardware facts:
//  1. Exact HardwareID + ToolchainID match (prefer local over public).
//  2. Exact HardwareID match with drifted toolchain (marks toolchain-scoped items stale).
//  3. Exact normalized Arch match AND (empty requested DeviceName OR exact normalized DeviceName equality).
//     Substring cross-product fallbacks are explicitly forbidden.
//
// Zero match returns an explicit error listing available profile IDs.
func (s *Store) MatchHardwareProfileExact(fp EnvFingerprint, publicDirs ...string) (HardwareProfile, error) {
	fp = normalizeFingerprint(fp)
	profiles, err := s.ListHardwareProfiles(publicDirs...)
	if err != nil {
		return HardwareProfile{}, err
	}
	wantArch := strings.ToLower(strings.TrimSpace(fp.Hardware.Arch))
	wantDev := strings.ToLower(strings.TrimSpace(fp.Hardware.DeviceName))
	if len(profiles) == 0 {
		return HardwareProfile{}, fmt.Errorf("hardware_wiki exact miss: no profiles loaded for arch=%q device=%q", wantArch, wantDev)
	}
	if fp.Hardware.HardwareID != "" {
		for _, p := range profiles {
			if p.Fingerprint.Hardware.HardwareID == fp.Hardware.HardwareID &&
				p.Fingerprint.Toolchain.ToolchainID == fp.Toolchain.ToolchainID {
				return withPublicFacts(p, profiles), nil
			}
		}
		for _, p := range profiles {
			if p.Fingerprint.Hardware.HardwareID == fp.Hardware.HardwareID {
				return markToolchainStale(withPublicFacts(p, profiles), !hasToolchainData(fp.Toolchain)), nil
			}
		}
	}
	if wantArch != "" {
		for _, p := range profiles {
			pDev := strings.ToLower(strings.TrimSpace(p.Fingerprint.Hardware.DeviceName))
			if verify.SameArch(wantArch, p.Fingerprint.Hardware.Arch) && (wantDev == "" || pDev == wantDev) {
				return markToolchainStale(withPublicFacts(p, profiles), !hasToolchainData(fp.Toolchain)), nil
			}
		}
	}
	if wantArch == "" && wantDev != "" {
		for _, p := range profiles {
			pDev := strings.ToLower(strings.TrimSpace(p.Fingerprint.Hardware.DeviceName))
			if pDev == wantDev {
				return markToolchainStale(withPublicFacts(p, profiles), !hasToolchainData(fp.Toolchain)), nil
			}
		}
	}
	avail := make([]string, 0, len(profiles))
	for _, p := range profiles {
		avail = append(avail, p.ID)
	}
	return HardwareProfile{}, fmt.Errorf("hardware_wiki exact miss: no profile matches arch=%q device=%q (available: %s)", wantArch, wantDev, strings.Join(avail, ", "))
}

func (s *Store) verifyProvenance(status, method, episodeID string) error {
	if status != HardwareStatusVerified {
		return nil
	}
	if strings.EqualFold(strings.TrimSpace(method), "datasheet") {
		return nil
	}
	epID := strings.TrimSpace(episodeID)
	if epID == "" {
		return errors.New("verified hardware entry requires episode_id (or method=datasheet)")
	}
	_, ok, err := s.GetEpisode(epID)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("verified hardware entry references unknown L2 episode %q", epID)
	}
	return nil
}

func (s *Store) loadOrInitProfileLocked(profileID string, fp *EnvFingerprint) (HardwareProfile, error) {
	id := strings.TrimSpace(profileID)
	if id == "" && fp != nil {
		id = CanonicalProfileID(normalizeFingerprint(*fp))
	}
	if id != "" {
		existing, ok, err := s.loadLocalHardwareProfile(id)
		if err != nil {
			return HardwareProfile{}, fmt.Errorf("load hardware profile %q: %w", id, err)
		}
		if ok {
			if fp != nil {
				existing.Fingerprint = normalizeFingerprint(*fp)
			}
			return existing, nil
		}
	}
	var env EnvFingerprint
	if fp != nil {
		env = normalizeFingerprint(*fp)
	}
	if id == "" {
		id = env.ProfileID
	}
	return HardwareProfile{
		Schema:      HardwareProfileSchema,
		ID:          SafeID(id),
		Fingerprint: env,
		Metrics:     make(map[string]HardwareMetric),
	}, nil
}

// RecordHardwareMetric writes a single metric into the profile with L2 provenance gating.
// Tentative writes cannot overwrite an existing verified metric, also not one of the public profile with that ID.
func (s *Store) RecordHardwareMetric(profileID string, fp *EnvFingerprint, m HardwareMetric, publicDirs ...string) (HardwareProfile, error) {
	if s == nil {
		return HardwareProfile{}, errors.New("memory store is nil")
	}
	m.Key = strings.TrimSpace(m.Key)
	if m.Key == "" {
		return HardwareProfile{}, errors.New("hardware metric key must be nonempty")
	}
	if math.IsNaN(m.Value) || math.IsInf(m.Value, 0) {
		return HardwareProfile{}, fmt.Errorf("hardware metric %q has invalid value %v", m.Key, m.Value)
	}
	if m.Method == "" {
		if m.EpisodeID != "" {
			m.Method = "probe"
		} else {
			m.Method = "manual"
		}
	}
	m.Status = normalizeStatus(m.Status)
	if m.Status == "" {
		if m.EpisodeID != "" || strings.EqualFold(m.Method, "datasheet") {
			m.Status = HardwareStatusVerified
		} else {
			m.Status = HardwareStatusTentative
		}
	}
	m.Scope = normalizeScope(m.Scope, m.Key)
	if m.MeasuredAt == "" {
		m.MeasuredAt = time.Now().UTC().Format(time.RFC3339)
	}
	if err := s.verifyProvenance(m.Status, m.Method, m.EpisodeID); err != nil {
		return HardwareProfile{}, err
	}

	unlock, err := s.lockHardware()
	if err != nil {
		return HardwareProfile{}, err
	}
	defer unlock()

	p, err := s.loadOrInitProfileLocked(profileID, fp)
	if err != nil {
		return HardwareProfile{}, err
	}
	if p.Metrics == nil {
		p.Metrics = make(map[string]HardwareMetric)
	}
	prev, ok := p.Metrics[m.Key]
	if public, found := findPublicHardwareProfile(p.ID, publicDirs); found && !ok {
		prev, ok = public.Metrics[m.Key]
	}
	if ok && prev.Status == HardwareStatusVerified && m.Status == HardwareStatusTentative {
		return p, fmt.Errorf("refusing to overwrite verified metric %q with tentative entry", m.Key)
	}
	p.Metrics[m.Key] = m
	return s.saveHardwareProfileLocked(p)
}

// RecordHardwareFinding appends or updates a qualitative hardware/compiler finding with provenance gating.
func (s *Store) RecordHardwareFinding(profileID string, fp *EnvFingerprint, f HardwareFinding, publicDirs ...string) (HardwareProfile, error) {
	if s == nil {
		return HardwareProfile{}, errors.New("memory store is nil")
	}
	f.Summary = strings.TrimSpace(f.Summary)
	if f.Summary == "" {
		return HardwareProfile{}, errors.New("hardware finding summary must be nonempty")
	}
	f.Status = normalizeStatus(f.Status)
	if f.Status == "" {
		if f.EpisodeID != "" {
			f.Status = HardwareStatusVerified
		} else {
			f.Status = HardwareStatusTentative
		}
	}
	if err := s.verifyProvenance(f.Status, "", f.EpisodeID); err != nil {
		return HardwareProfile{}, err
	}
	f.Scope = normalizeScope(f.Scope, f.Category)
	if f.Category == "" {
		f.Category = "quirk"
	}
	if f.MeasuredAt == "" {
		f.MeasuredAt = time.Now().UTC().Format(time.RFC3339)
	}
	if f.ID == "" {
		f.ID = "hf-" + shortHash12(strings.ToLower(f.Category + "|" + f.Summary))[:8]
	}

	unlock, err := s.lockHardware()
	if err != nil {
		return HardwareProfile{}, err
	}
	defer unlock()

	p, err := s.loadOrInitProfileLocked(profileID, fp)
	if err != nil {
		return HardwareProfile{}, err
	}
	if public, ok := findPublicHardwareProfile(p.ID, publicDirs); ok && f.Status == HardwareStatusTentative {
		if i := slices.IndexFunc(public.Findings, f.sameAs); i >= 0 && public.Findings[i].Status == HardwareStatusVerified {
			return p, fmt.Errorf("refusing to overwrite verified finding %q with tentative entry", public.Findings[i].ID)
		}
	}
	replaced := false
	for i := range p.Findings {
		cur := p.Findings[i]
		if cur.sameAs(f) {
			if cur.Status == HardwareStatusVerified && f.Status == HardwareStatusTentative {
				return p, fmt.Errorf("refusing to overwrite verified finding %q with tentative entry", cur.ID)
			}
			p.Findings[i] = f
			replaced = true
			break
		}
	}
	if !replaced {
		p.Findings = append(p.Findings, f)
	}
	return s.saveHardwareProfileLocked(p)
}
