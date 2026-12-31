package memory

import (
	"os"
	"path/filepath"
	"testing"
)

// A note that did not reach the index must stay due for the next sync. Else recall misses it as long as the process runs.
func TestSyncNotesRetriesANoteThatDidNotReachTheIndex(t *testing.T) {
	s := openTestMemoryStore(t)
	if err := os.WriteFile(filepath.Join(s.Root, "notes", "stall.md"), []byte("# zebrastall\n\nzebrastall text\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	index := filepath.Join(s.indexCacheDir(), "bm25-index.json")
	_ = os.Remove(index)
	if err := os.MkdirAll(filepath.Join(index, "blocker"), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SyncNotes(); err == nil && len(s.quarantined) == 0 {
		t.Fatal("the index write failed and SyncNotes reported nothing")
	}
	if err := os.RemoveAll(index); err != nil {
		t.Fatal(err)
	}
	if _, err := s.SyncNotes(); err != nil {
		t.Fatal(err)
	}
	if len(s.quarantined) != 0 {
		t.Fatalf("the test note must pass the note rules: %+v", s.quarantined)
	}
	raw, err := os.ReadFile(index)
	if err != nil || len(raw) < 10 {
		t.Fatalf("the note is not in the index after the retry: %q %v", raw, err)
	}
}
