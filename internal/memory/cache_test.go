package memory

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestEpisodeGenerationCacheAndPairedCache(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(dir, nil)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	paired := []byte(`{"verdicts":[{"case":1,"verdict":"GAIN"},{"case":2,"verdict":"REGRESSION"}]}`)
	const n = 500
	for i := 0; i < n; i++ {
		_, err := st.AppendEpisode(EpisodeInput{
			ID:         fmt.Sprintf("ep-%04d", i),
			Kind:       "experiment",
			Family:     fmt.Sprintf("fam-%d", i%5),
			Cases:      []string{"1", "2"},
			Verdict:    "MIXED",
			Summary:    fmt.Sprintf("trial %d", i),
			PairedJSON: paired,
		})
		if err != nil {
			t.Fatalf("AppendEpisode %d: %v", i, err)
		}
	}

	readsBefore := st.epDiskReads.Load()
	for i := 0; i < 50; i++ {
		eps, err := st.ListEpisodes()
		if err != nil || len(eps) != n {
			t.Fatalf("ListEpisodes iter %d: len=%d err=%v", i, len(eps), err)
		}
		if _, err := st.ClosedIndex(ClosedIndexOptions{ClosedOnly: true}); err != nil {
			t.Fatalf("ClosedIndex iter %d: %v", i, err)
		}
		hits, err := st.FindMixedEffects()
		if err != nil || len(hits) != n {
			t.Fatalf("FindMixedEffects iter %d: len=%d err=%v", i, len(hits), err)
		}
	}
	readsDelta := st.epDiskReads.Load() - readsBefore
	if readsDelta > 0 {
		t.Fatalf("expected 0 extra disk reads across 150 cached calls after appends, got %d", readsDelta)
	}

	// Verify O(1) lookup via GetEpisode.
	ep, ok, err := st.GetEpisode("ep-0250")
	if err != nil || !ok || ep.ID != "ep-0250" {
		t.Fatalf("GetEpisode(ep-0250): ok=%v ep=%v err=%v", ok, ep.ID, err)
	}

	// Out-of-band file modification must invalidate cache and reload from disk.
	raw, err := os.ReadFile(filepath.Join(dir, "episodes", "episodes.jsonl"))
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	// Re-write same content with extra trailing newline to bump file size.
	if err := os.WriteFile(filepath.Join(dir, "episodes", "episodes.jsonl"), append(raw, '\n'), 0o644); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	eps2, err := st.ListEpisodes()
	if err != nil || len(eps2) != n {
		t.Fatalf("ListEpisodes after out-of-band write: len=%d err=%v", len(eps2), err)
	}
	if st.epDiskReads.Load() <= readsBefore {
		t.Fatalf("expected cache invalidation disk read after out-of-band file size change")
	}
}

func BenchmarkClosedIndex500(b *testing.B) {
	dir := b.TempDir()
	st, err := Open(dir, nil)
	if err != nil {
		b.Fatalf("Open: %v", err)
	}
	defer st.Close()

	paired := []byte(`{"verdicts":[{"case":1,"verdict":"GAIN"},{"case":2,"verdict":"REGRESSION"}]}`)
	for i := 0; i < 500; i++ {
		if _, err := st.AppendEpisode(EpisodeInput{
			ID:         fmt.Sprintf("ep-%04d", i),
			Kind:       "experiment",
			Family:     fmt.Sprintf("fam-%d", i%5),
			Cases:      []string{"1", "2"},
			Verdict:    "MIXED",
			Summary:    fmt.Sprintf("trial %d", i),
			PairedJSON: paired,
		}); err != nil {
			b.Fatalf("AppendEpisode: %v", err)
		}
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := st.ClosedIndex(ClosedIndexOptions{ClosedOnly: true}); err != nil {
			b.Fatalf("ClosedIndex: %v", err)
		}
	}
}

func TestEpisodeLineLimitAndConcurrentAppendListNoDuplicates(t *testing.T) {
	dir := t.TempDir()
	st, err := Open(dir, nil)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	// DA180: reject >16 MiB serialized episode before corrupting episodes.jsonl.
	huge := strings.Repeat("x", maxEpisodeLineBytes)
	if _, err := st.AppendEpisode(EpisodeInput{
		ID:      "ep-too-big",
		Summary: huge,
	}); err == nil {
		t.Fatalf("expected AppendEpisode to reject oversized >16 MiB JSONL line")
	}
	if eps, err := st.ListEpisodes(); err != nil || len(eps) != 0 {
		t.Fatalf("expected episodes.jsonl untouched after oversized rejection, got len=%d err=%v", len(eps), err)
	}

	// DA179: concurrent AppendEpisode + ListEpisodes must never duplicate episodes in cache.
	const total = 40
	var wg sync.WaitGroup
	errCh := make(chan error, total*2)
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < total; i++ {
			if _, err := st.AppendEpisode(EpisodeInput{
				ID:      fmt.Sprintf("ep-conc-%02d", i),
				Summary: fmt.Sprintf("concurrent episode %d", i),
			}); err != nil {
				errCh <- err
				return
			}
		}
	}()
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < total*4; i++ {
			eps, err := st.ListEpisodes()
			if err != nil {
				errCh <- err
				return
			}
			seen := make(map[string]bool, len(eps))
			for _, ep := range eps {
				if seen[ep.ID] {
					errCh <- fmt.Errorf("duplicate episode %q observed in ListEpisodes", ep.ID)
					return
				}
				seen[ep.ID] = true
			}
		}
	}()
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
	final, err := st.ListEpisodes()
	if err != nil || len(final) != total {
		t.Fatalf("expected %d final episodes, got %d (err=%v)", total, len(final), err)
	}
}
