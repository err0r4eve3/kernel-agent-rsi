package funnel

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

func atomicLockedWrite(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	unlock, err := proc.LockFile(context.Background(), path+".lock")
	if err != nil {
		return err
	}
	defer unlock()
	return proc.WriteFileDurable(path, data, 0o600)
}

// BaselineEntry caches a T1 fast-screen control measurement ONLY (never used for T2).
type BaselineEntry struct {
	MedianUs            float64   `json:"median_us"`
	NativeSignature     *string   `json:"native_signature,omitempty"`
	CompileLog          string    `json:"compile_log,omitempty"`
	HotPathAllocs       *int      `json:"hot_path_allocs,omitempty"`
	ExpectedDigest      string    `json:"expected_digest,omitempty"`
	OracleControlOutput []float64 `json:"oracle_control_output,omitempty"`
	Correct             bool      `json:"correct"`
	Timestamp           string    `json:"timestamp"`
}

// BaselineCache persists T1 baseline timings keyed by source, case, protocol, and env fingerprint.
type BaselineCache struct {
	path    string
	Entries map[string]BaselineEntry `json:"entries"`
}

func LoadBaselineCache(path string) (*BaselineCache, error) {
	c := &BaselineCache{
		path:    path,
		Entries: make(map[string]BaselineEntry),
	}
	if path == "" {
		return c, nil
	}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &c.Entries)
	}
	if c.Entries == nil { // a JSON null replaces the map
		c.Entries = make(map[string]BaselineEntry)
	}
	return c, nil
}

func (c *BaselineCache) Save() error {
	if c.path == "" {
		return nil
	}
	b, err := json.MarshalIndent(c.Entries, "", "  ")
	if err != nil {
		return err
	}
	return atomicLockedWrite(c.path, append(b, '\n'))
}

func CacheKey(sourceSHA string, caseID int, mode string, seed int, timingMode string, flushBytes int64, envFP string) string {
	raw := fmt.Sprintf("%s|%d|%s|%d|%s|%d|%s", sourceSHA, caseID, mode, seed, timingMode, flushBytes, envFP)
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:])
}

// UQState persists online CRC calibration history and BettingEProcessMonitor losses
// across screens, resetting the sliding window whenever drift alarms fire.
type UQState struct {
	Alpha       float64     `json:"alpha"`
	Delta       float64     `json:"delta"`
	CRCLosses   [][]float64 `json:"crc_losses,omitempty"`
	AuditLosses []float64   `json:"audit_losses,omitempty"`
	ResetCount  int         `json:"reset_count,omitempty"`
	LastK       int         `json:"last_k,omitempty"`
}

func loadUQState(path string) UQState {
	st := UQState{Alpha: 0.10, Delta: 0.05}
	if path == "" {
		return st
	}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st)
	}
	if st.Alpha <= 0 {
		st.Alpha = 0.10
	}
	if st.Delta <= 0 {
		st.Delta = 0.05
	}
	return st
}

func saveUQState(path string, st UQState) {
	if path == "" {
		return
	}
	if b, err := json.MarshalIndent(st, "", "  "); err == nil {
		_ = atomicLockedWrite(path, append(b, '\n'))
	}
}
