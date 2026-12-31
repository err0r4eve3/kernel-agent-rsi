package store

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

const (
	// DefaultRuntimeDir is the single canonical workspace runtime root directory.
	DefaultRuntimeDir = ".karsi"
	// RuntimeRootEnv overrides the runtime root directory across all control-plane commands.
	RuntimeRootEnv = "KARSI_ROOT"
	// SharedDatasetEnv names the datasets (a path list) that recall searches next to the one of the run root.
	SharedDatasetEnv = "KARSI_DATASET_DIR"
	// HomeEnv names the directory of the installation that the client configuration starts.
	HomeEnv = "KARSI_HOME"
	// CampaignsDBFile is the canonical SQLite ledger file name.
	CampaignsDBFile = "campaigns.db"
	// EnforcersFile is the canonical rule->enforcer registry JSON file name.
	EnforcersFile = "enforcers.json"
	// VerifierRulesFile is the canonical evolved T0 verifier rules JSON file name.
	VerifierRulesFile = "verifier_rules.json"
	// RatchetPoolFile is the canonical active ratchet pool file name.
	RatchetPoolFile = "ratchet_pool.json"
	// RatchetEvictedFile is the canonical evicted ratchet card list file name.
	RatchetEvictedFile = "ratchet_evicted.json"
	// UsageStatsFile is the canonical L1/L2 memory lookup and outcome statistics file name.
	UsageStatsFile = "usage_stats.json"
	// DreamWatermarksFile is the canonical Dream consolidation high-water mark file name.
	DreamWatermarksFile = "dream_watermarks.json"
	// ConsolidateLockFile is the canonical cross-process Dream consolidation flock file name.
	ConsolidateLockFile = "consolidate.lock"
	// KBEvidenceFile is the canonical KB empirical evidence ledger file name inside kb/.
	KBEvidenceFile = "evidence.jsonl"
)

var unsafeTaskSlugRe = regexp.MustCompile(`[^a-zA-Z0-9._-]+`)

// StorageTopology describes the five canonical domains separating Git-tracked static
// contract assets from runtime state under KARSI_ROOT (.karsi/).
type StorageTopology struct {
	RuntimeRoot string             `json:"runtime_root"`
	Records     RecordsTopology    `json:"records"`
	Memory      MemoryTopology     `json:"memory"`
	Contracts   ContractsTopology  `json:"contracts"`
	Indexes     IndexesTopology    `json:"indexes"`
	LintAndRSI  LintAndRSITopology `json:"lint_and_rsi"`
}

type RecordsTopology struct {
	CampaignsDB string `json:"campaigns_db"`
	DatasetDir  string `json:"dataset_dir"`
}

type MemoryTopology struct {
	MemoryDir          string `json:"memory_dir"`
	RuntimeHardwareDir string `json:"runtime_hardware_dir"`
	KBEvidencePath     string `json:"kb_evidence_path"`
}

type ContractsTopology struct {
	ContractsDir string `json:"contracts_dir"`
}

type IndexesTopology struct {
	IndexDir            string `json:"index_dir"`
	MemoryIndexCacheDir string `json:"memory_index_cache_dir"`
}

type LintAndRSITopology struct {
	RSIDir             string `json:"rsi_dir"`
	EnforcersPath      string `json:"enforcers_path"`
	VerifierRulesPath  string `json:"verifier_rules_path"`
	RatchetPoolPath    string `json:"ratchet_pool_path"`
	RatchetEvictedPath string `json:"ratchet_evicted_path"`
	HardwarePolicies   string `json:"hardware_policies_dir"`
}

// DescribeTopology returns the canonical five-domain storage layout for root.
func DescribeTopology(root, kbDir, hwDir string) StorageTopology {
	r := ResolveRoot(root)
	rsiDir := RSIDir(r)
	return StorageTopology{
		RuntimeRoot: r,
		Records: RecordsTopology{
			CampaignsDB: CampaignsDBPath(r),
			DatasetDir:  DatasetDir(r),
		},
		Memory: MemoryTopology{
			MemoryDir:          MemoryDir(r),
			RuntimeHardwareDir: RuntimeHardwareDir(r),
			KBEvidencePath:     KBEvidencePath(kbDir),
		},
		Contracts: ContractsTopology{
			ContractsDir: ContractsDir(r),
		},
		Indexes: IndexesTopology{
			IndexDir:            IndexDir(r),
			MemoryIndexCacheDir: MemoryIndexCacheDir(r),
		},
		LintAndRSI: LintAndRSITopology{
			RSIDir:             rsiDir,
			EnforcersPath:      EnforcersPath(r),
			VerifierRulesPath:  VerifierRulesPath(r),
			RatchetPoolPath:    RatchetPoolPath(rsiDir),
			RatchetEvictedPath: RatchetEvictedPath(rsiDir),
			HardwarePolicies:   PublicHardwarePoliciesDir(hwDir),
		},
	}
}

// DefaultRoot resolves the workspace runtime root from KARSI_ROOT (or KARSI_CAMPAIGN_ROOT)
// and defaults to ".karsi".
func DefaultRoot() string {
	if v := strings.TrimSpace(os.Getenv(RuntimeRootEnv)); v != "" {
		return v
	}
	if v := strings.TrimSpace(os.Getenv("KARSI_CAMPAIGN_ROOT")); v != "" {
		return v
	}
	return DefaultRuntimeDir
}

// ResolveRoot returns explicit when non-empty, otherwise DefaultRoot().
func ResolveRoot(explicit string) string {
	if v := strings.TrimSpace(explicit); v != "" {
		return v
	}
	return DefaultRoot()
}

// CampaignsDBPath returns the canonical SQLite ledger path under root.
func CampaignsDBPath(root string) string {
	return filepath.Join(ResolveRoot(root), CampaignsDBFile)
}

// DatasetDir returns the canonical unified dataset & benchmark directory under root.
func DatasetDir(root string) string {
	return filepath.Join(ResolveRoot(root), "dataset")
}

// SharedDatasetDirs returns the datasets of past campaigns outside a run root. KARSI_DATASET_DIR names them, and
// "none" turns them off. By default they are the dataset of the working directory and that of the installation: a
// project gets a dataset of its own with its first finished campaign, and that one must not hide the installed one.
func SharedDatasetDirs() []string {
	if named := strings.TrimSpace(os.Getenv(SharedDatasetEnv)); named != "" {
		if IsDisabledPath(named) {
			return nil
		}
		return filepath.SplitList(named)
	}
	bases := []string{"."}
	if home := strings.TrimSpace(os.Getenv(HomeEnv)); home != "" && !IsDisabledPath(home) {
		bases = append(bases, home)
	}
	if exe, err := os.Executable(); err == nil { // <installation>/bin/kernel-agent-rsi, often behind a link
		if real, rerr := filepath.EvalSymlinks(exe); rerr == nil {
			bases = append(bases, filepath.Dir(filepath.Dir(real)))
		}
	}
	var dirs []string
	for _, base := range bases {
		dir := filepath.Join(base, DefaultRuntimeDir, "dataset")
		if fi, err := os.Stat(dir); err == nil && fi.IsDir() {
			dirs = append(dirs, dir)
		}
	}
	return uniqueDirs(dirs)
}

// uniqueDirs drops the paths that lead to a directory that an earlier path already names.
func uniqueDirs(dirs []string) []string {
	seen := make(map[string]bool, len(dirs))
	var out []string
	for _, dir := range dirs {
		key := dir
		if abs, err := filepath.Abs(dir); err == nil {
			key = abs
		}
		if real, err := filepath.EvalSymlinks(key); err == nil {
			key = real
		}
		if !seen[key] {
			seen[key] = true
			out = append(out, dir)
		}
	}
	return out
}

// DatasetDirs returns the datasets that recall searches: the one of root, then the shared ones.
func DatasetDirs(root string) []string {
	return uniqueDirs(append([]string{DatasetDir(root)}, SharedDatasetDirs()...))
}

// MemoryDir returns the canonical L2/L1/L0 memory directory under root.
func MemoryDir(root string) string {
	return filepath.Join(ResolveRoot(root), "memory")
}

// RuntimeHardwareDir returns the canonical machine-local empirical hardware profiles directory under root.
func RuntimeHardwareDir(root string) string {
	return filepath.Join(ResolveRoot(root), "hardware")
}

// ResolveRuntimeHardwareDir maps <root>/memory -> <root>/hardware while keeping standalone
// non-"memory" store directories (such as isolated unit test temp dirs) self-contained.
func ResolveRuntimeHardwareDir(memRoot string) string {
	clean := filepath.Clean(strings.TrimSpace(memRoot))
	if filepath.Base(clean) == "memory" {
		return filepath.Join(filepath.Dir(clean), "hardware")
	}
	return filepath.Join(clean, "hardware")
}

// ContractsDir returns the canonical operator formal precondition & micro-counterexample directory under root.
func ContractsDir(root string) string {
	return filepath.Join(ResolveRoot(root), "contracts")
}

// ContractPath returns the canonical JSON contract path for operator task under <root>/contracts.
func ContractPath(root, task string) string {
	slug := unsafeTaskSlugRe.ReplaceAllString(strings.ToLower(strings.TrimSpace(task)), "_")
	slug = strings.Trim(slug, "._-")
	if slug == "" {
		slug = "default_op"
	}
	return filepath.Join(ContractsDir(root), slug+".json")
}

// ContractKillCacheDir holds the sources of the escaped kernels that generated probes refute, next to their contract.
func ContractKillCacheDir(contractPath string) string {
	return filepath.Join(filepath.Dir(contractPath), ".kill-cache")
}

// IndexDir returns the canonical centralized rebuildable search index cache root under <root>/index.
func IndexDir(root string) string {
	return filepath.Join(ResolveRoot(root), "index")
}

// MemoryIndexCacheDir returns the canonical rebuildable BM25 index directory for L2/L1 memory under <root>/index/memory.
func MemoryIndexCacheDir(root string) string {
	return filepath.Join(IndexDir(root), "memory")
}

// ResolveMemoryIndexCacheDir maps <root>/memory -> <root>/index/memory while keeping standalone
// non-"memory" store directories self-contained under <memRoot>/cache.
func ResolveMemoryIndexCacheDir(memRoot string) string {
	clean := filepath.Clean(strings.TrimSpace(memRoot))
	if filepath.Base(clean) == "memory" {
		return filepath.Join(filepath.Dir(clean), "index", "memory")
	}
	return filepath.Join(clean, "cache")
}

// MemoryUsageStatsPath returns the canonical usage_stats.json path for a memory store root.
func MemoryUsageStatsPath(memRoot string) string {
	return filepath.Join(filepath.Clean(strings.TrimSpace(memRoot)), "cache", UsageStatsFile)
}

// DreamWatermarksPath returns the canonical dream_watermarks.json path for a memory store root.
func DreamWatermarksPath(memRoot string) string {
	return filepath.Join(filepath.Clean(strings.TrimSpace(memRoot)), "cache", DreamWatermarksFile)
}

// DreamConsolidateLockPath returns the canonical consolidate.lock path for a memory store root.
func DreamConsolidateLockPath(memRoot string) string {
	return filepath.Join(filepath.Clean(strings.TrimSpace(memRoot)), "cache", ConsolidateLockFile)
}

// QueueDir returns the canonical background worker queue directory under root.
func QueueDir(root string) string {
	return filepath.Join(ResolveRoot(root), "queue")
}

// RSIDir returns the canonical evolved verifier-rules and RSI state directory under root.
func RSIDir(root string) string {
	return filepath.Join(ResolveRoot(root), "rsi")
}

// EnforcersPath returns the canonical enforcer registry JSON path under <root>/rsi.
func EnforcersPath(root string) string {
	return filepath.Join(RSIDir(root), EnforcersFile)
}

// EnforcersPathInDir returns <stateDir>/enforcers.json for an explicit RSI state directory.
func EnforcersPathInDir(stateDir string) string {
	return filepath.Join(filepath.Clean(stateDir), EnforcersFile)
}

// ResolveEnforcersPath resolves the canonical enforcers.json path without multi-level root guessing.
func ResolveEnforcersPath(root, stateDir, explicitPath string, stateDirExplicit bool) string {
	if p := strings.TrimSpace(explicitPath); p != "" {
		return p
	}
	if stateDirExplicit && strings.TrimSpace(stateDir) != "" {
		return EnforcersPathInDir(stateDir)
	}
	clean := filepath.Clean(ResolveRoot(root))
	switch filepath.Base(clean) {
	case "memory":
		return EnforcersPath(filepath.Dir(clean))
	case "rsi":
		return EnforcersPathInDir(clean)
	default:
		return EnforcersPath(clean)
	}
}

// VerifierRulesPath returns the canonical evolved T0 verifier_rules.json path under <root>/rsi.
func VerifierRulesPath(root string) string {
	return filepath.Join(RSIDir(root), VerifierRulesFile)
}

// VerifierRulesPathInDir returns <stateDir>/verifier_rules.json for an explicit RSI state directory.
func VerifierRulesPathInDir(stateDir string) string {
	return filepath.Join(filepath.Clean(stateDir), VerifierRulesFile)
}

// RatchetPoolPath returns the canonical ratchet_pool.json path under rsiDir.
func RatchetPoolPath(rsiDir string) string {
	return filepath.Join(rsiDir, RatchetPoolFile)
}

// RatchetEvictedPath returns the canonical ratchet_evicted.json path under rsiDir.
func RatchetEvictedPath(rsiDir string) string {
	return filepath.Join(rsiDir, RatchetEvictedFile)
}

// KBEvidencePath returns the canonical empirical evidence JSONL path inside kbDir.
func KBEvidencePath(kbDir string) string {
	if strings.TrimSpace(kbDir) == "" {
		kbDir = "kb"
	}
	return filepath.Join(kbDir, KBEvidenceFile)
}

// PublicHardwarePoliciesDir derives the canonical hardware/policies directory from a public hardware/profiles dir.
func PublicHardwarePoliciesDir(hwProfilesDir string) string {
	clean := filepath.Clean(strings.TrimSpace(hwProfilesDir))
	if clean == "." {
		return filepath.Join("hardware", "policies")
	}
	if filepath.Base(clean) == "profiles" {
		return filepath.Join(filepath.Dir(clean), "policies")
	}
	return filepath.Join(clean, "policies")
}

// IsDisabledPath reports whether a configured directory is one of the words that switch it off.
// An empty value is not disabled: it means the default directory.
func IsDisabledPath(p string) bool {
	switch strings.ToLower(strings.TrimSpace(p)) {
	case "none", "off", "false", "disabled", "/dev/null":
		return true
	}
	return false
}

// GatewayAuditPath is shared by the launcher and campaign trace reader.
func GatewayAuditPath(campaignDir string, workerID int) string {
	name := "gateway_audit"
	if workerID > 0 {
		name += "-w" + strconv.Itoa(workerID)
	}
	return filepath.Join(campaignDir, "sessions", name+".jsonl")
}

func gatewayWorkerID(name string) string {
	raw := strings.TrimSuffix(strings.TrimPrefix(name, "gateway_audit-w"), ".jsonl")
	id, err := strconv.Atoi(raw)
	if err != nil || id <= 0 || filepath.Base(GatewayAuditPath("", id)) != name {
		return ""
	}
	return raw
}

// GatewayAuditPaths includes the legacy single-worker log if it predates sessions/.
func GatewayAuditPaths(dir string) ([]string, error) {
	single := GatewayAuditPath(dir, 0)
	if _, err := os.Stat(single); os.IsNotExist(err) {
		single = filepath.Join(dir, filepath.Base(single))
	} else if err != nil {
		return nil, err
	}
	paths := []string{single}
	sessions := filepath.Dir(GatewayAuditPath(dir, 0))
	entries, err := os.ReadDir(sessions)
	if err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	for _, e := range entries {
		if !e.IsDir() && gatewayWorkerID(e.Name()) != "" {
			paths = append(paths, filepath.Join(sessions, e.Name()))
		}
	}
	return paths, nil
}
