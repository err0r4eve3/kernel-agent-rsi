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
	return filepath.Join(ResolveRoot(root), "campaigns.db")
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

// LocksDir returns the canonical cross-process device lock directory under root.
func LocksDir(root string) string {
	return filepath.Join(ResolveRoot(root), "locks")
}
