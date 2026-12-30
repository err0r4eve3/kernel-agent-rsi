package memory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// UsageStat tracks lookup frequency and settled outcome feedback for one L1 note or L2 episode.
type UsageStat struct {
	UsageCount    int    `json:"usage_count"`              // explicit reads by ID
	ExposureCount int    `json:"exposure_count,omitempty"` // search hits; never raises the rank
	HelpfulCount  int    `json:"helpful_count"`
	HarmfulCount  int    `json:"harmful_count"`
	LastUsedAt    string `json:"last_used_at,omitempty"`
	// Deliveries names the outcomes that are already in the two counts, so that a repeated delivery adds nothing.
	Deliveries []string `json:"deliveries,omitempty"`
}

// maxUnusedAge is how long a read keeps lifting the rank of an item. Settled outcomes do not expire.
const maxUnusedAge = 30 * 24 * time.Hour

// RecentUsage returns UsageCount, or 0 once the item was not used for maxUnusedAge.
func (st UsageStat) RecentUsage(now time.Time) int {
	if last, err := time.Parse(time.RFC3339, st.LastUsedAt); err == nil && now.Sub(last) > maxUnusedAge {
		return 0
	}
	return st.UsageCount
}

func (st UsageStat) net() int {
	return st.HelpfulCount - st.HarmfulCount
}

func utilityMultiplier(st UsageStat) float64 {
	net := st.net()
	if net < 0 {
		m := 1.0 + 0.10*float64(net)
		if m < 0.60 {
			return 0.60
		}
		return m
	}
	return 1.0 + 0.08*float64(min(net, 5)) + 0.02*float64(min(st.RecentUsage(time.Now()), 10))
}

func (s *Store) usageStatsPath() string {
	return store.MemoryUsageStatsPath(s.Root)
}

// NormalizeUsageKey canonicalizes note and episode references to "note:<slug>" or "ep:<id>".
func NormalizeUsageKey(raw string) string {
	k := strings.TrimSpace(raw)
	if k == "" {
		return ""
	}
	switch {
	case strings.HasPrefix(k, "note:"):
		slug := strings.TrimSuffix(strings.TrimSpace(strings.TrimPrefix(k, "note:")), ".md")
		if slug == "" {
			return ""
		}
		return "note:" + slug
	case strings.HasPrefix(k, "ep:"):
		id := strings.TrimSpace(strings.TrimPrefix(k, "ep:"))
		if id == "" {
			return ""
		}
		return "ep:" + id
	case strings.HasPrefix(k, "exp:"):
		id := strings.TrimSpace(strings.TrimPrefix(k, "exp:"))
		if id == "" {
			return ""
		}
		return "ep:" + id
	case strings.HasSuffix(strings.ToLower(k), ".md"):
		return "note:" + strings.TrimSuffix(k, ".md")
	default:
		return k
	}
}

var errCorruptUsageStats = errors.New("corrupt usage_stats.json")

func readUsageStatsFile(path string) (map[string]UsageStat, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return map[string]UsageStat{}, nil
	}
	if err != nil {
		return nil, err
	}
	if len(strings.TrimSpace(string(b))) == 0 {
		return map[string]UsageStat{}, nil
	}
	var out map[string]UsageStat
	if err := json.Unmarshal(b, &out); err != nil {
		return nil, fmt.Errorf("%w: %w", errCorruptUsageStats, err)
	}
	if out == nil {
		out = map[string]UsageStat{}
	}
	return out, nil
}

func writeUsageStatsFile(path string, stats map[string]UsageStat) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(stats, "", "  ")
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(path, append(b, '\n'), 0o644)
}

// UsageStats reads the persisted usage and outcome attribution statistics.
func (s *Store) UsageStats() (map[string]UsageStat, error) {
	return readUsageStatsFile(s.usageStatsPath())
}

// RecordExposure counts search hits. A hit is not a use: if it raised the rank, items that rank high
// would keep themselves there.
func (s *Store) RecordExposure(keys ...string) error {
	return s.updateUsageStats(keys, func(st *UsageStat, _ string) {
		st.ExposureCount++
	})
}

// RecordLookup increments UsageCount and refreshes LastUsedAt for notes and episodes that were read by ID.
func (s *Store) RecordLookup(keys ...string) error {
	return s.updateUsageStats(keys, func(st *UsageStat, now string) {
		st.UsageCount++
		st.LastUsedAt = now
	})
}

// RecordOutcomeAtRoot updates cache/usage_stats.json under root without spawning a verifier subprocess. The
// delivery ID and the counts are stored in one write, so repeating a delivery is safe.
func RecordOutcomeAtRoot(root, delivery string, keys []string, helpful bool) error {
	if strings.TrimSpace(root) == "" || len(keys) == 0 {
		return nil
	}
	if delivery == "" {
		return errors.New("a memory outcome needs its delivery ID")
	}
	return updateUsageStatsFile(store.MemoryUsageStatsPath(root), keys, func(st *UsageStat, now string) {
		if slices.Contains(st.Deliveries, delivery) {
			return
		}
		st.Deliveries = append(st.Deliveries, delivery)
		if helpful {
			st.HelpfulCount++
		} else {
			st.HarmfulCount++
		}
		st.LastUsedAt = now
	})
}

func (s *Store) updateUsageStats(keys []string, apply func(st *UsageStat, now string)) error {
	return updateUsageStatsFile(s.usageStatsPath(), keys, apply)
}

func updateUsageStatsFile(path string, keys []string, apply func(st *UsageStat, now string)) error {
	if len(keys) == 0 {
		return nil
	}
	uniq := make([]string, 0, len(keys))
	seen := make(map[string]bool, len(keys))
	for _, raw := range keys {
		k := NormalizeUsageKey(raw)
		if k == "" || seen[k] {
			continue
		}
		seen[k] = true
		uniq = append(uniq, k)
	}
	if len(uniq) == 0 {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	unlock, err := proc.LockFile(context.Background(), path+".lock")
	if err != nil {
		return err
	}
	defer unlock()
	stats, err := readUsageStatsFile(path)
	if errors.Is(err, errCorruptUsageStats) {
		// Keep the damaged file for repair, and go on counting.
		if err = os.Rename(path, path+".corrupt"); err == nil {
			stats = map[string]UsageStat{}
		}
	}
	if err != nil {
		return err
	}
	now := time.Now().UTC().Format(time.RFC3339)
	for _, k := range uniq {
		st := stats[k]
		apply(&st, now)
		stats[k] = st
	}
	return writeUsageStatsFile(path, stats)
}
