package store

import (
	"os"
	"path/filepath"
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

// IsDisabledPath reports whether a configured directory is one of the words that switch it off.
// An empty value is not disabled: it means the default directory.
func IsDisabledPath(p string) bool {
	switch strings.ToLower(strings.TrimSpace(p)) {
	case "none", "off", "false", "disabled", "/dev/null":
		return true
	}
	return false
}
