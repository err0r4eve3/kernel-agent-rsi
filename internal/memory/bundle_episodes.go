package memory

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// Keep the append lock through SQLite COMMIT. A failed import owns exactly the
// JSONL suffix past offset, its new index entries and its newly reserved blob dirs.
type bundleEpisodeBatch struct {
	unlock    func()
	offset    int64
	ids, dirs []string
}

func (b *bundleEpisodeBatch) append(ctx context.Context, s *Store, episodes []bundleEpisode, rep *BundleImportReport) error {
	if s.holding {
		return errors.New("cannot import episodes while appends are held")
	}
	unlock, err := proc.LockFile(ctx, filepath.Join(s.Root, "episodes", "episodes.lock"))
	if err != nil {
		return err
	}
	b.unlock = unlock
	info, err := os.Stat(s.episodesPath())
	if err == nil {
		b.offset = info.Size()
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	existing, err := s.ListEpisodes()
	if err != nil {
		return err
	}
	seen := make(map[string]bool, len(existing))
	for _, e := range existing {
		seen[safeID(e.ID)] = true
	}
	for _, ep := range episodes {
		if err := ctx.Err(); err != nil {
			return err
		}
		id := strings.TrimSpace(ep.ID)
		if id == "" || seen[safeID(id)] {
			rep.SkippedEpisodes++
			continue
		}
		if ep.Diff != "" || ep.Trace != "" || ep.PairedJSON != "" {
			dir := s.blobsDir(id)
			if err := os.Mkdir(dir, 0755); err != nil {
				return fmt.Errorf("reserve bundle episode blobs: %w", err)
			}
			b.dirs = append(b.dirs, dir)
		}
		b.ids = append(b.ids, id)
		if _, err := s.appendEpisodeLocked(EpisodeInput{
			ID: id, Timestamp: ep.Timestamp, Kind: ep.Kind, Parent: ep.Parent, Cases: ep.Cases, Family: ep.Family,
			Verdict: ep.Verdict, OracleVersion: ep.OracleVersion, Summary: ep.Summary, Content: ep.Content,
			Diff: ep.Diff, Trace: ep.Trace, PairedJSON: []byte(ep.PairedJSON), Metadata: ep.Metadata,
		}); err != nil {
			return err
		}
		seen[safeID(id)] = true
		rep.ImportedEpisodes++
	}
	return nil
}

func (b *bundleEpisodeBatch) rollback(s *Store) error {
	if len(b.ids) == 0 {
		return nil
	}
	s.epMu.Lock()
	s.epCacheValid = false
	s.epMu.Unlock()
	if err := os.Truncate(s.episodesPath(), b.offset); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("rollback bundle episodes: %w", err)
	}
	var errs []error
	if s.index != nil {
		for _, id := range b.ids {
			errs = append(errs, s.index.Delete("episode", id))
		}
	}
	for _, dir := range b.dirs {
		for _, file := range []string{BlobChangeDiff, BlobTraceLog, BlobPairedJSON} {
			if err := os.Remove(filepath.Join(dir, file)); err != nil && !errors.Is(err, os.ErrNotExist) {
				errs = append(errs, err)
			}
		}
		errs = append(errs, os.Remove(dir))
	}
	return errors.Join(errs...)
}
