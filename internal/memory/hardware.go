package memory

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"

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
		return safeID(fmt.Sprintf("%s-%s-%s", label, hw8, tc8))
	}
	return safeID(fmt.Sprintf("%s-%s", label, hw8))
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

func (s *Store) lockHardware() (*os.File, error) {
	if err := os.MkdirAll(s.hardwareDir(), 0o755); err != nil {
		return nil, err
	}
	lf, err := os.OpenFile(filepath.Join(s.hardwareDir(), "hardware.lock"), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(lf.Fd()), syscall.LOCK_EX); err != nil {
		_ = lf.Close()
		return nil, err
	}
	return lf, nil
}

func unlockHardware(lf *os.File) {
	if lf == nil {
		return
	}
	_ = syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
	_ = lf.Close()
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
			p.Metrics[k] = m
		}
	}
	for i := range p.Findings {
		p.Findings[i].Scope = normalizeScope(p.Findings[i].Scope, p.Findings[i].Category)
		if p.Findings[i].Status == "" {
			p.Findings[i].Status = HardwareStatusVerified
		}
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
	cp.MaxRegsPerCU = dupU(src.MaxRegsPerCU)
	cp.MaxSharedMemPerCUBytes = dupU(src.MaxSharedMemPerCUBytes)
	cp.MaxSharedMemPerWorkgroupBytes = dupU(src.MaxSharedMemPerWorkgroupBytes)
	cp.L2CacheBytes = dupU(src.L2CacheBytes)
	cp.NumL2Partitions = dupU(src.NumL2Partitions)
	cp.RegAllocGranularity = dupU(src.RegAllocGranularity)
	cp.MaxBlocksPerCU = dupU(src.MaxBlocksPerCU)
	cp.PeakGFLOPS = dupF(src.PeakGFLOPS)
	cp.CopyBandwidthGBPS = dupF(src.CopyBandwidthGBPS)
	cp.LaunchFloorUs = dupF(src.LaunchFloorUs)
	return &cp
}

func uint64Ptr(v uint64) *uint64    { return &v }
func float64Ptr(v float64) *float64 { return &v }

// syncArchSpecFromMetrics updates p.ArchSpec from verified (non-stale, non-refuted)
// canonical topology.* and ceiling.* metrics.
func syncArchSpecFromMetrics(p *HardwareProfile) {
	if p == nil {
		return
	}
	spec := copyArchSpec(p.ArchSpec)
	if spec == nil {
		spec = &verify.ArchSpec{}
	}
	if spec.Name == "" {
		if p.Fingerprint.Hardware.DeviceName != "" {
			spec.Name = p.Fingerprint.Hardware.DeviceName
		} else if p.Fingerprint.Hardware.Arch != "" {
			spec.Name = p.Fingerprint.Hardware.Arch
		} else {
			spec.Name = p.ID
		}
	}
	changed := p.ArchSpec != nil
	for k, m := range p.Metrics {
		if m.Status != HardwareStatusVerified || math.IsNaN(m.Value) || math.IsInf(m.Value, 0) || m.Value <= 0 {
			continue
		}
		switch k {
		case "topology.num_cus":
			spec.NumCUs = uint64Ptr(uint64(math.Round(m.Value)))
			changed = true
		case "topology.warp_size":
			spec.WarpSize = uint64Ptr(uint64(math.Round(m.Value)))
			changed = true
		case "topology.max_threads_per_cu":
			spec.MaxThreadsPerCU = uint64Ptr(uint64(math.Round(m.Value)))
			changed = true
		case "topology.max_regs_per_cu":
			spec.MaxRegsPerCU = uint64Ptr(uint64(math.Round(m.Value)))
			changed = true
		case "topology.max_shared_mem_per_cu_bytes":
			spec.MaxSharedMemPerCUBytes = uint64Ptr(uint64(math.Round(m.Value)))
			changed = true
		case "topology.l2_cache_bytes":
			spec.L2CacheBytes = uint64Ptr(uint64(math.Round(m.Value)))
			changed = true
		case "topology.num_l2_partitions":
			spec.NumL2Partitions = uint64Ptr(uint64(math.Round(m.Value)))
			changed = true
		case "topology.max_blocks_per_cu":
			spec.MaxBlocksPerCU = uint64Ptr(uint64(math.Round(m.Value)))
			changed = true
		case "ceiling.peak_gflops":
			spec.PeakGFLOPS = float64Ptr(m.Value)
			changed = true
		case "ceiling.copy_bandwidth_gbps":
			spec.CopyBandwidthGBPS = float64Ptr(m.Value)
			changed = true
		case "ceiling.launch_floor_us":
			spec.LaunchFloorUs = float64Ptr(m.Value)
			changed = true
		}
	}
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
		if p.ArchSpec.NumCUs != nil && *p.ArchSpec.NumCUs > 0 {
			out.NumCUs = uint64Ptr(*p.ArchSpec.NumCUs)
		}
		if p.ArchSpec.WarpSize != nil && *p.ArchSpec.WarpSize > 0 {
			out.WarpSize = uint64Ptr(*p.ArchSpec.WarpSize)
		}
		if p.ArchSpec.MaxThreadsPerCU != nil && *p.ArchSpec.MaxThreadsPerCU > 0 {
			out.MaxThreadsPerCU = uint64Ptr(*p.ArchSpec.MaxThreadsPerCU)
		}
		if p.ArchSpec.MaxRegsPerCU != nil && *p.ArchSpec.MaxRegsPerCU > 0 {
			out.MaxRegsPerCU = uint64Ptr(*p.ArchSpec.MaxRegsPerCU)
		}
		if p.ArchSpec.MaxSharedMemPerCUBytes != nil && *p.ArchSpec.MaxSharedMemPerCUBytes > 0 {
			out.MaxSharedMemPerCUBytes = uint64Ptr(*p.ArchSpec.MaxSharedMemPerCUBytes)
		}
		if p.ArchSpec.L2CacheBytes != nil && *p.ArchSpec.L2CacheBytes > 0 {
			out.L2CacheBytes = uint64Ptr(*p.ArchSpec.L2CacheBytes)
		}
		if p.ArchSpec.NumL2Partitions != nil && *p.ArchSpec.NumL2Partitions > 0 {
			out.NumL2Partitions = uint64Ptr(*p.ArchSpec.NumL2Partitions)
		}
		if p.ArchSpec.MaxBlocksPerCU != nil && *p.ArchSpec.MaxBlocksPerCU > 0 {
			out.MaxBlocksPerCU = uint64Ptr(*p.ArchSpec.MaxBlocksPerCU)
		}
		if p.ArchSpec.PeakGFLOPS != nil && *p.ArchSpec.PeakGFLOPS > 0 {
			out.PeakGFLOPS = float64Ptr(*p.ArchSpec.PeakGFLOPS)
		}
		if p.ArchSpec.CopyBandwidthGBPS != nil && *p.ArchSpec.CopyBandwidthGBPS > 0 {
			out.CopyBandwidthGBPS = float64Ptr(*p.ArchSpec.CopyBandwidthGBPS)
		}
		if p.ArchSpec.LaunchFloorUs != nil && *p.ArchSpec.LaunchFloorUs > 0 {
			out.LaunchFloorUs = float64Ptr(*p.ArchSpec.LaunchFloorUs)
		}
	}
	tmp := cloneHardwareProfile(p)
	tmp.ArchSpec = out
	syncArchSpecFromMetrics(&tmp)
	return tmp.ArchSpec
}

// SaveHardwareProfile validates, scrubs only secrets from free-text fields,
// syncs ArchSpec, writes atomically to .karsi/memory/hardware/<id>.json, and indexes it.
func (s *Store) SaveHardwareProfile(p HardwareProfile) (HardwareProfile, error) {
	if s == nil {
		return HardwareProfile{}, errors.New("memory store is nil")
	}
	lf, err := s.lockHardware()
	if err != nil {
		return HardwareProfile{}, err
	}
	defer unlockHardware(lf)
	return s.saveHardwareProfileLocked(p)
}

func (s *Store) saveHardwareProfileLocked(p HardwareProfile) (HardwareProfile, error) {
	p = cloneHardwareProfile(p)
	p.Schema = HardwareProfileSchema
	p.Fingerprint = normalizeFingerprint(p.Fingerprint)
	if strings.TrimSpace(p.ID) == "" {
		p.ID = p.Fingerprint.ProfileID
	}
	p.ID = safeID(p.ID)
	p.UpdatedAt = time.Now().UTC().Format(time.RFC3339)

	for k, m := range p.Metrics {
		m.Key = k
		m.Scope = normalizeScope(m.Scope, k)
		if m.Status == "" {
			m.Status = HardwareStatusTentative
		}
		if m.Notes != "" {
			red, err := s.redactFreeText(m.Notes)
			if err != nil {
				return HardwareProfile{}, err
			}
			m.Notes = red
		}
		p.Metrics[k] = m
	}
	for i := range p.Findings {
		f := &p.Findings[i]
		f.Scope = normalizeScope(f.Scope, f.Category)
		if f.Status == "" {
			f.Status = HardwareStatusTentative
		}
		if f.Summary != "" {
			red, err := s.redactFreeText(f.Summary)
			if err != nil {
				return HardwareProfile{}, err
			}
			f.Summary = red
		}
		if f.Evidence != "" {
			red, err := s.redactFreeText(f.Evidence)
			if err != nil {
				return HardwareProfile{}, err
			}
			f.Evidence = red
		}
	}
	syncArchSpecFromMetrics(&p)

	raw, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return HardwareProfile{}, err
	}
	target := filepath.Join(s.hardwareDir(), p.ID+".json")
	if err := atomicWriteFile(target, append(raw, '\n'), 0o644); err != nil {
		return HardwareProfile{}, err
	}
	if s.index != nil {
		_ = s.index.Upsert("hardware", p.ID, hardwareIndexTitle(p), hardwareIndexText(p), hardwareEpisodeSources(p))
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
	path := filepath.Join(s.hardwareDir(), safeID(id)+".json")
	p, err := loadHardwareProfileFile(path, false)
	if errors.Is(err, os.ErrNotExist) {
		return HardwareProfile{}, false, nil
	}
	if err != nil {
		return HardwareProfile{}, false, err
	}
	return p, true, nil
}

// GetHardwareProfile looks up a profile by ID in local memory first, then publicDirs.
func (s *Store) GetHardwareProfile(id string, publicDirs ...string) (HardwareProfile, bool, error) {
	if strings.TrimSpace(id) == "" {
		return HardwareProfile{}, false, nil
	}
	if p, ok, err := s.loadLocalHardwareProfile(id); err != nil || ok {
		return p, ok, err
	}
	want := safeID(id)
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
			if safeID(p.ID) == want || strings.TrimSuffix(ent.Name(), ".json") == want {
				return p, true, nil
			}
		}
	}
	return HardwareProfile{}, false, nil
}

// ListHardwareProfiles returns all profiles from publicDirs overlaid by local .karsi/memory/hardware/.
func (s *Store) ListHardwareProfiles(publicDirs ...string) ([]HardwareProfile, error) {
	byID := make(map[string]HardwareProfile)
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
			byID[p.ID] = p
		}
	}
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
			if err != nil {
				continue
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

func markToolchainStale(p HardwareProfile) HardwareProfile {
	cp := cloneHardwareProfile(p)
	for k, m := range cp.Metrics {
		if normalizeScope(m.Scope, k) == HardwareScopeToolchain && m.Status == HardwareStatusVerified {
			m.Status = HardwareStatusStale
			cp.Metrics[k] = m
		}
	}
	for i := range cp.Findings {
		f := &cp.Findings[i]
		if normalizeScope(f.Scope, f.Category) == HardwareScopeToolchain && f.Status == HardwareStatusVerified {
			f.Status = HardwareStatusStale
		}
	}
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
	// Tier 1: exact hardware + toolchain match.
	for _, p := range profiles {
		if p.Fingerprint.Hardware.HardwareID == fp.Hardware.HardwareID &&
			p.Fingerprint.Toolchain.ToolchainID == fp.Toolchain.ToolchainID {
			return p, true, nil
		}
	}
	// Tier 2: same hardware, drifted toolchain.
	for _, p := range profiles {
		if p.Fingerprint.Hardware.HardwareID == fp.Hardware.HardwareID {
			return markToolchainStale(p), true, nil
		}
	}
	// Tier 3: normalized arch or device name match.
	wantArch := strings.ToLower(strings.TrimSpace(fp.Hardware.Arch))
	wantDev := strings.ToLower(strings.TrimSpace(fp.Hardware.DeviceName))
	for _, p := range profiles {
		pArch := strings.ToLower(strings.TrimSpace(p.Fingerprint.Hardware.Arch))
		pDev := strings.ToLower(strings.TrimSpace(p.Fingerprint.Hardware.DeviceName))
		if wantArch != "" && pArch != "" && wantArch == pArch {
			return markToolchainStale(p), true, nil
		}
		if wantDev != "" && pDev != "" && (wantDev == pDev || strings.Contains(wantDev, pDev) || strings.Contains(pDev, wantDev)) {
			return markToolchainStale(p), true, nil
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
				return p, nil
			}
		}
		for _, p := range profiles {
			if p.Fingerprint.Hardware.HardwareID == fp.Hardware.HardwareID {
				return markToolchainStale(p), nil
			}
		}
	}
	if wantArch != "" {
		for _, p := range profiles {
			pArch := strings.ToLower(strings.TrimSpace(p.Fingerprint.Hardware.Arch))
			pDev := strings.ToLower(strings.TrimSpace(p.Fingerprint.Hardware.DeviceName))
			if pArch == wantArch && (wantDev == "" || pDev == wantDev) {
				return markToolchainStale(p), nil
			}
		}
	}
	if wantArch == "" && wantDev != "" {
		for _, p := range profiles {
			pDev := strings.ToLower(strings.TrimSpace(p.Fingerprint.Hardware.DeviceName))
			if pDev == wantDev {
				return markToolchainStale(p), nil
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

func (s *Store) loadOrInitProfileLocked(profileID string, fp *EnvFingerprint) HardwareProfile {
	id := strings.TrimSpace(profileID)
	if id == "" && fp != nil {
		id = CanonicalProfileID(normalizeFingerprint(*fp))
	}
	if id != "" {
		if existing, ok, err := s.loadLocalHardwareProfile(id); err == nil && ok {
			if fp != nil {
				existing.Fingerprint = normalizeFingerprint(*fp)
			}
			return existing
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
		ID:          safeID(id),
		Fingerprint: env,
		Metrics:     make(map[string]HardwareMetric),
	}
}

// RecordHardwareMetric writes a single metric into the profile with L2 provenance gating.
// Tentative writes cannot overwrite an existing verified metric.
func (s *Store) RecordHardwareMetric(profileID string, fp *EnvFingerprint, m HardwareMetric) (HardwareProfile, error) {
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

	lf, err := s.lockHardware()
	if err != nil {
		return HardwareProfile{}, err
	}
	defer unlockHardware(lf)

	p := s.loadOrInitProfileLocked(profileID, fp)
	if p.Metrics == nil {
		p.Metrics = make(map[string]HardwareMetric)
	}
	if prev, ok := p.Metrics[m.Key]; ok && prev.Status == HardwareStatusVerified && m.Status == HardwareStatusTentative {
		return p, fmt.Errorf("refusing to overwrite verified metric %q with tentative entry", m.Key)
	}
	p.Metrics[m.Key] = m
	return s.saveHardwareProfileLocked(p)
}

// RecordHardwareFinding appends or updates a qualitative hardware/compiler finding with provenance gating.
func (s *Store) RecordHardwareFinding(profileID string, fp *EnvFingerprint, f HardwareFinding) (HardwareProfile, error) {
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

	lf, err := s.lockHardware()
	if err != nil {
		return HardwareProfile{}, err
	}
	defer unlockHardware(lf)

	p := s.loadOrInitProfileLocked(profileID, fp)
	normKey := strings.ToLower(strings.TrimSpace(f.Category) + "|" + strings.TrimSpace(f.Summary))
	replaced := false
	for i := range p.Findings {
		cur := p.Findings[i]
		curKey := strings.ToLower(strings.TrimSpace(cur.Category) + "|" + strings.TrimSpace(cur.Summary))
		if cur.ID == f.ID || curKey == normKey {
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

// ExportHardwareProfile writes a public-ready JSON snapshot of profile id to outPath,
// scrubbing only secrets from free-text notes/evidence while keeping real hardware numbers intact.
func (s *Store) ExportHardwareProfile(id, outPath string, publicDirs ...string) error {
	p, ok, err := s.GetHardwareProfile(id, publicDirs...)
	if err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("hardware profile %q not found", id)
	}
	p = cloneHardwareProfile(p)
	p.Public = true
	p.Schema = HardwareProfileSchema
	p.Fingerprint = normalizeFingerprint(p.Fingerprint)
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
		if p.Findings[i].Summary != "" {
			red, err := s.redactFreeText(p.Findings[i].Summary)
			if err != nil {
				return err
			}
			p.Findings[i].Summary = red
		}
		if p.Findings[i].Evidence != "" {
			red, err := s.redactFreeText(p.Findings[i].Evidence)
			if err != nil {
				return err
			}
			p.Findings[i].Evidence = red
		}
	}
	syncArchSpecFromMetrics(&p)
	raw, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	return atomicWriteFile(outPath, append(raw, '\n'), 0o644)
}

var (
	kvMetricRe = regexp.MustCompile(`(?i)\b([a-z][a-z0-9_.-]{1,63})\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(GB/s|TB/s|GFLOPS|TFLOPS|KiB|MiB|GiB|bytes|B|cycles|ns|us|ms|MHz|GHz|%|)?`)
)

// knownProbeMetricKeys maps Day-0 probe key aliases into canonical hardware metric keys & units.
var knownProbeMetricKeys = map[string]struct {
	key   string
	unit  string
	scope string
}{
	"num_cus":                     {key: "topology.num_cus", unit: "count", scope: HardwareScopeHardware},
	"num_aps":                     {key: "topology.num_cus", unit: "count", scope: HardwareScopeHardware},
	"cu_count":                    {key: "topology.num_cus", unit: "count", scope: HardwareScopeHardware},
	"warp_size":                   {key: "topology.warp_size", unit: "lanes", scope: HardwareScopeHardware},
	"wave_size":                   {key: "topology.warp_size", unit: "lanes", scope: HardwareScopeHardware},
	"max_threads_per_cu":          {key: "topology.max_threads_per_cu", unit: "threads", scope: HardwareScopeHardware},
	"max_threads_per_ap":          {key: "topology.max_threads_per_cu", unit: "threads", scope: HardwareScopeHardware},
	"max_regs_per_cu":             {key: "topology.max_regs_per_cu", unit: "regs", scope: HardwareScopeHardware},
	"max_shared_mem_per_cu_bytes": {key: "topology.max_shared_mem_per_cu_bytes", unit: "bytes", scope: HardwareScopeHardware},
	"shared_mem_per_block_bytes":  {key: "topology.max_shared_mem_per_cu_bytes", unit: "bytes", scope: HardwareScopeHardware},
	"max_blocks_per_cu":           {key: "topology.max_blocks_per_cu", unit: "blocks", scope: HardwareScopeHardware},
	"l2_cache_bytes":              {key: "cache.l2_bytes", unit: "bytes", scope: HardwareScopeHardware},
	"num_l2_partitions":           {key: "topology.num_l2_partitions", unit: "count", scope: HardwareScopeHardware},
	"l1_latency_cycles":           {key: "latency.vl1_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"vl1_latency_cycles":          {key: "latency.vl1_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"l2_latency_cycles":           {key: "latency.l2_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"hbm_latency_cycles":          {key: "latency.hbm_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"copy_bandwidth_gbps":         {key: "ceiling.copy_bandwidth_gbps", unit: "GB/s", scope: HardwareScopeToolchain},
	"dram_copy_gbps":              {key: "ceiling.copy_bandwidth_gbps", unit: "GB/s", scope: HardwareScopeToolchain},
	"peak_gflops":                 {key: "ceiling.peak_gflops", unit: "GFLOPS", scope: HardwareScopeToolchain},
	"mma_peak_gflops":             {key: "ceiling.peak_gflops", unit: "GFLOPS", scope: HardwareScopeToolchain},
	"mma_cycles_16x16x16":         {key: "latency.mma_16x16x16_cycles", unit: "cycles", scope: HardwareScopeToolchain},
	"launch_floor_us":             {key: "ceiling.launch_floor_us", unit: "us", scope: HardwareScopeToolchain},
	"global_to_lds_gbps":          {key: "ceiling.global_to_lds_gbps", unit: "GB/s", scope: HardwareScopeToolchain},
	"register_spill_bytes":        {key: "compiler.spill_bytes", unit: "bytes", scope: HardwareScopeToolchain},
}

// ParseProbeOutput extracts structured metrics and findings from Day-0 micro-benchmark stdout
// (JSON arrays/objects or key=value lines from probe_1a/1b/1c).
func ParseProbeOutput(raw string) ([]HardwareMetric, []HardwareFinding) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil
	}
	// Try direct JSON array of HardwareMetric.
	if strings.HasPrefix(trimmed, "[") {
		var arr []HardwareMetric
		if err := json.Unmarshal([]byte(trimmed), &arr); err == nil && len(arr) > 0 && arr[0].Key != "" {
			return arr, nil
		}
	}
	// Try JSON object containing metrics/findings or single metric.
	if strings.HasPrefix(trimmed, "{") {
		var bundle struct {
			Metrics  []HardwareMetric  `json:"metrics"`
			Findings []HardwareFinding `json:"findings"`
		}
		if err := json.Unmarshal([]byte(trimmed), &bundle); err == nil && (len(bundle.Metrics) > 0 || len(bundle.Findings) > 0) {
			return bundle.Metrics, bundle.Findings
		}
		var single HardwareMetric
		if err := json.Unmarshal([]byte(trimmed), &single); err == nil && single.Key != "" {
			return []HardwareMetric{single}, nil
		}
	}

	seen := map[string]int{}
	var metrics []HardwareMetric
	var findings []HardwareFinding
	for _, line := range strings.Split(trimmed, "\n") {
		ln := strings.TrimSpace(line)
		if ln == "" {
			continue
		}
		low := strings.ToLower(ln)
		if strings.HasPrefix(low, "finding:") || strings.HasPrefix(low, "quirk:") {
			idx := strings.IndexByte(ln, ':')
			summary := strings.TrimSpace(ln[idx+1:])
			if summary != "" {
				findings = append(findings, HardwareFinding{
					Category: "quirk",
					Summary:  summary,
					Scope:    HardwareScopeToolchain,
					Status:   HardwareStatusVerified,
				})
			}
			continue
		}
		for _, m := range kvMetricRe.FindAllStringSubmatch(ln, -1) {
			rawKey := strings.ToLower(strings.TrimSpace(m[1]))
			spec, ok := knownProbeMetricKeys[rawKey]
			if !ok {
				if !strings.Contains(rawKey, ".") {
					continue
				}
				spec = struct {
					key   string
					unit  string
					scope string
				}{
					key:   rawKey,
					unit:  strings.TrimSpace(m[3]),
					scope: normalizeScope("", rawKey),
				}
			}
			val, err := strconv.ParseFloat(m[2], 64)
			if err != nil || math.IsNaN(val) || math.IsInf(val, 0) {
				continue
			}
			unit := spec.unit
			if unit == "" {
				unit = strings.TrimSpace(m[3])
			}
			hm := HardwareMetric{
				Key:    spec.key,
				Value:  val,
				Unit:   unit,
				Scope:  spec.scope,
				Method: "microbench",
				Status: HardwareStatusVerified,
			}
			if idx, exists := seen[hm.Key]; exists {
				metrics[idx] = hm
			} else {
				seen[hm.Key] = len(metrics)
				metrics = append(metrics, hm)
			}
		}
	}
	return metrics, findings
}

// CompactSummary renders a deterministic, byte-capped Markdown summary of verified facts
// for APC-stable ImmutablePrefix injection. Refuted entries are omitted; stale entries are
// summarized as a count so the model re-verifies after toolchain upgrades.
func (p HardwareProfile) CompactSummary(maxBytes int) string {
	if maxBytes <= 0 {
		maxBytes = 1200
	}
	var sb strings.Builder
	name := p.Fingerprint.Hardware.DeviceName
	if name == "" {
		name = p.Fingerprint.Hardware.Arch
	}
	if name == "" {
		name = p.ID
	}
	fmt.Fprintf(&sb, "- profile: `%s`", p.ID)
	if name != "" && name != p.ID {
		fmt.Fprintf(&sb, " | device: %s", name)
	}
	if p.Fingerprint.Hardware.Arch != "" {
		fmt.Fprintf(&sb, " | arch: %s", p.Fingerprint.Hardware.Arch)
	}
	if p.Fingerprint.Hardware.Backend != "" {
		fmt.Fprintf(&sb, " | backend: %s", p.Fingerprint.Hardware.Backend)
	}
	if p.Fingerprint.Toolchain.Compiler != "" || p.Fingerprint.Toolchain.CompilerVersion != "" {
		fmt.Fprintf(&sb, " | compiler: %s %s", p.Fingerprint.Toolchain.Compiler, p.Fingerprint.Toolchain.CompilerVersion)
	}
	sb.WriteByte('\n')

	var metricKeys []string
	staleCount := 0
	for k, m := range p.Metrics {
		switch m.Status {
		case HardwareStatusVerified:
			metricKeys = append(metricKeys, k)
		case HardwareStatusStale:
			staleCount++
		}
	}
	sort.Strings(metricKeys)
	for _, k := range metricKeys {
		m := p.Metrics[k]
		line := fmt.Sprintf("- %s: %g", k, m.Value)
		if m.Unit != "" {
			line += " " + m.Unit
		}
		if m.Method != "" {
			line += " (" + m.Method + ")"
		}
		line += "\n"
		if sb.Len()+len(line) > maxBytes {
			break
		}
		sb.WriteString(line)
	}

	var findings []HardwareFinding
	for _, f := range p.Findings {
		switch f.Status {
		case HardwareStatusVerified:
			findings = append(findings, f)
		case HardwareStatusStale:
			staleCount++
		}
	}
	sort.Slice(findings, func(i, j int) bool {
		if findings[i].Category != findings[j].Category {
			return findings[i].Category < findings[j].Category
		}
		return findings[i].ID < findings[j].ID
	})
	for _, f := range findings {
		line := fmt.Sprintf("- [%s] %s\n", f.Category, strings.Join(strings.Fields(f.Summary), " "))
		if sb.Len()+len(line) > maxBytes {
			break
		}
		sb.WriteString(line)
	}
	if staleCount > 0 {
		line := fmt.Sprintf("- stale_toolchain_entries: %d (re-run microbench/probe after toolchain change)\n", staleCount)
		if sb.Len()+len(line) <= maxBytes {
			sb.WriteString(line)
		}
	}
	out := strings.TrimSpace(sb.String())
	if len(out) <= maxBytes {
		return out
	}
	n := maxBytes
	for n > 0 && !utf8.RuneStart(out[n]) {
		n--
	}
	return out[:n]
}
