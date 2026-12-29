package store

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const (
	// DefaultRuntimeDir is the single canonical workspace runtime root directory.
	DefaultRuntimeDir = ".karsi"
	// RuntimeRootEnv overrides the runtime root directory across all control-plane commands.
	RuntimeRootEnv = "KARSI_ROOT"
	// CampaignsDBFile is the canonical SQLite ledger file name.
	CampaignsDBFile = "campaigns.db"
	// RatchetPoolFile is the canonical active ratchet pool file name.
	RatchetPoolFile = "ratchet_pool.json"
	// RatchetEvictedFile is the canonical evicted ratchet card list file name.
	RatchetEvictedFile = "ratchet_evicted.json"
)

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

// RatchetPoolPath returns the canonical ratchet_pool.json path under rsiDir.
func RatchetPoolPath(rsiDir string) string {
	return filepath.Join(rsiDir, RatchetPoolFile)
}

// RatchetEvictedPath returns the canonical ratchet_evicted.json path under rsiDir.
func RatchetEvictedPath(rsiDir string) string {
	return filepath.Join(rsiDir, RatchetEvictedFile)
}

// MemoryDir returns the canonical L2/L1 memory directory under root.
func MemoryDir(root string) string {
	return filepath.Join(ResolveRoot(root), "memory")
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
	return filepath.Join(RSIDir(root), "enforcers.json")
}

// DatasetDir returns the canonical unified dataset & benchmark directory under root.
func DatasetDir(root string) string {
	return filepath.Join(ResolveRoot(root), "dataset")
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
