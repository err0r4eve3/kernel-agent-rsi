package memory

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// LoadHardwareLintPolicy loads the canonical preflight lint policy JSON for backendOrArch
// from hardware/policies/ (derived from hwProfilesDir via store.PublicHardwarePoliciesDir).
func LoadHardwareLintPolicy(hwProfilesDir, backendOrArch string) (*verify.PreflightPolicy, string, error) {
	polDir := store.PublicHardwarePoliciesDir(hwProfilesDir)
	key := strings.ToLower(strings.TrimSpace(backendOrArch))
	var filename string
	switch {
	case strings.Contains(key, "maca") || strings.Contains(key, "xcore") || strings.Contains(key, "c600"):
		filename = "maca-warp64.json"
	case strings.Contains(key, "rocm") || strings.Contains(key, "hip") || strings.Contains(key, "gfx"):
		filename = "rocm-gfx1100.json"
	case strings.Contains(key, "cuda") || strings.Contains(key, "nvidia") || strings.Contains(key, "sm_"):
		filename = "cuda-strict.json"
	default:
		return nil, "", nil
	}
	path := filepath.Join(polDir, filename)
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, "", nil
		}
		return nil, path, err
	}
	var pol verify.PreflightPolicy
	if err := json.Unmarshal(raw, &pol); err != nil {
		return nil, path, fmt.Errorf("parse hardware lint policy %s: %w", path, err)
	}
	return &pol, path, nil
}
