package rsi

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// DreamWatermark records the high-water mark of the last successful Dream apply.
type DreamWatermark struct {
	LastConsolidatedAt string `json:"last_consolidated_at"`
	EligibleEpisodes   int    `json:"eligible_episodes"`
	LastEpisodeID      string `json:"last_episode_id,omitempty"`
	LastRunID          string `json:"last_run_id,omitempty"`
}

func dreamWatermarkPath(root string) string {
	return store.DreamWatermarksPath(root)
}

// ReadDreamWatermark loads the persisted Dream high-water mark from cache/dream_watermarks.json.
func ReadDreamWatermark(root string) (DreamWatermark, bool, error) {
	b, err := os.ReadFile(dreamWatermarkPath(root))
	if errors.Is(err, fs.ErrNotExist) {
		return DreamWatermark{}, false, nil
	}
	if err != nil {
		return DreamWatermark{}, false, err
	}
	if len(strings.TrimSpace(string(b))) == 0 {
		return DreamWatermark{}, false, nil
	}
	var wm DreamWatermark
	if err := json.Unmarshal(b, &wm); err != nil {
		return DreamWatermark{}, false, err
	}
	return wm, true, nil
}

// WriteDreamWatermark atomically persists the high-water mark after a successful Dream apply.
func WriteDreamWatermark(root string, wm DreamWatermark) error {
	path := dreamWatermarkPath(root)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	if strings.TrimSpace(wm.LastConsolidatedAt) == "" {
		wm.LastConsolidatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	b, err := json.MarshalIndent(wm, "", "  ")
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(path, append(b, '\n'), 0o644)
}

// TryAcquireDreamLock attempts a non-blocking cross-process flock on cache/consolidate.lock.
func TryAcquireDreamLock(root string) (unlock func(), acquired bool, err error) {
	lockPath := store.DreamConsolidateLockPath(root)
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return nil, false, err
	}
	u, lerr := proc.TryLockFile(lockPath)
	if lerr != nil {
		if errors.Is(lerr, proc.ErrLockHeld) {
			return nil, false, nil
		}
		return nil, false, lerr
	}
	return u, true, nil
}

func acquireDreamLock(root string) (func(), error) {
	lockPath := store.DreamConsolidateLockPath(root)
	if err := os.MkdirAll(filepath.Dir(lockPath), 0o755); err != nil {
		return nil, err
	}
	return proc.LockFile(context.Background(), lockPath)
}

// CurrentDreamWatermark computes the eligible-episode count and latest eligible episode ID.
func CurrentDreamWatermark(store *memory.Store) (DreamWatermark, error) {
	eps, err := store.ListEpisodes()
	if err != nil {
		return DreamWatermark{}, err
	}
	effective := memory.EffectiveEpisodes(eps)
	wm := DreamWatermark{
		LastConsolidatedAt: time.Now().UTC().Format(time.RFC3339),
	}
	for _, ep := range effective {
		if !IsDreamEligibleEpisode(ep) {
			continue
		}
		wm.EligibleEpisodes++
		if id := oneLineField(ep.ID); id != "" {
			wm.LastEpisodeID = id
		}
	}
	return wm, nil
}

func hasPendingNoteRevocations(st *memory.Store) (bool, error) {
	eps, err := st.ListEpisodes()
	if err != nil {
		return false, err
	}
	_, liveNotes, err := st.ListNotes()
	if err != nil {
		return false, err
	}
	if len(liveNotes) == 0 {
		return false, nil
	}
	dead := deadEpisodeIDs(eps)
	if len(dead) == 0 {
		return false, nil
	}
	for name, raw := range liveNotes {
		if pn, ok := parseParentLiveNote(name, raw); ok {
			if _, changed, _ := revokeNote(pn, dead); changed {
				return true, nil
			}
		}
	}
	return false, nil
}

// ShouldAutoDream reports whether Dream should run based on new eligible episodes
// (including fresh-seed confirmations or new ad-hoc notes), pending revocations on live notes,
// or a missing index.md.
func ShouldAutoDream(store *memory.Store) (bool, DreamWatermark, error) {
	cur, err := CurrentDreamWatermark(store)
	if err != nil {
		return false, DreamWatermark{}, err
	}
	pendingRevoke, err := hasPendingNoteRevocations(store)
	if err != nil {
		return false, cur, err
	}
	if pendingRevoke {
		return true, cur, nil
	}
	if cur.EligibleEpisodes == 0 {
		return false, cur, nil
	}
	prev, ok, err := ReadDreamWatermark(store.Root)
	if err != nil {
		return false, cur, err
	}
	if !ok {
		return true, cur, nil
	}
	if _, statErr := os.Stat(filepath.Join(store.Root, "index.md")); statErr != nil {
		return true, cur, nil
	}
	if prev.EligibleEpisodes == cur.EligibleEpisodes && prev.LastEpisodeID == cur.LastEpisodeID {
		return false, cur, nil
	}
	return true, cur, nil
}
