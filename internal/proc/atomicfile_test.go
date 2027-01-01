package proc

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
)

func TestWriteFileAtomicKeepsWholeFilesUnderParallelWriters(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "state.json")
	validPayloads := make(map[int][]byte, 16)
	for i := range 16 {
		validPayloads[i] = []byte(fmt.Sprintf("%0*d", 1000+i, i))
	}
	done := make(chan struct{})
	var reads atomic.Int64
	var readerWG sync.WaitGroup
	for range 4 {
		readerWG.Go(func() {
			for {
				select {
				case <-done:
					return
				default:
				}
				b, err := os.ReadFile(path)
				if errors.Is(err, os.ErrNotExist) {
					continue
				}
				if err != nil {
					t.Errorf("concurrent read failed: %v", err)
					return
				}
				var id int
				if _, err := fmt.Sscanf(string(b), "%d", &id); err != nil {
					t.Errorf("concurrent reader observed torn content (%d bytes): %v", len(b), err)
					return
				}
				want, ok := validPayloads[id]
				if !ok || !bytes.Equal(b, want) {
					t.Errorf("concurrent reader observed partial/mixed write for writer %d: got %d bytes", id, len(b))
					return
				}
				reads.Add(1)
			}
		})
	}

	var wg sync.WaitGroup
	for i := range 16 {
		wg.Go(func() {
			data := validPayloads[i]
			for range 20 {
				if err := WriteFileAtomic(path, data, 0o644); err != nil {
					t.Error(err)
				}
			}
		})
	}
	wg.Wait()
	close(done)
	readerWG.Wait()
	if reads.Load() == 0 {
		t.Fatal("expected concurrent readers to observe at least one write")
	}

	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var i int
	if _, err := fmt.Sscanf(string(b), "%d", &i); err != nil || len(b) != 1000+i {
		t.Fatalf("mixed content: %d bytes for writer %d (%v)", len(b), i, err)
	}
	if fi, _ := os.Stat(path); fi.Mode().Perm() != 0o644 {
		t.Errorf("mode %v, want 0644", fi.Mode().Perm())
	}
	if left, _ := os.ReadDir(filepath.Dir(path)); len(left) != 1 {
		t.Errorf("temporary files stay behind: %v", left)
	}
}

func TestTryLockFileReportsAHolder(t *testing.T) {
	path := filepath.Join(t.TempDir(), "l")
	unlock, err := TryLockFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := TryLockFile(path); err == nil {
		t.Fatal("a held lock was taken twice")
	}
	unlock()
	again, err := TryLockFile(path)
	if err != nil {
		t.Fatalf("a released lock stays held: %v", err)
	}
	again()
}

func TestAppendLineKeepsEveryLineWhole(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "log.jsonl")
	if err := AppendLine(path, []byte(`{"n":1}`), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(`{"n":2,"cut`); err != nil { // a crash in the middle of a line
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	if err := AppendLine(path, []byte(`{"n":3}`), 0o600); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if want := "{\"n\":1}\n{\"n\":2,\"cut\n{\"n\":3}\n"; string(got) != want {
		t.Fatalf("log = %q, want %q", got, want)
	}
	if st, err := os.Stat(path); err != nil || st.Mode().Perm() != 0o600 {
		t.Fatalf("mode = %v, %v", st.Mode(), err)
	}
}

// TestSHA256FileReadsALargeFileInPieces hashes 64 MiB and permits 1 MiB of memory for it.
func TestSHA256FileReadsALargeFileInPieces(t *testing.T) {
	p := filepath.Join(t.TempDir(), "reference.bin")
	if err := os.WriteFile(p, []byte("reference"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(p, 64<<20); err != nil {
		t.Fatal(err)
	}
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	got, err := SHA256File(p)
	runtime.ReadMemStats(&after)
	if err != nil {
		t.Fatal(err)
	}
	if used := after.TotalAlloc - before.TotalAlloc; used > 1<<20 {
		t.Errorf("hashing a 64 MiB file allocated %d bytes", used)
	}
	whole := sha256.Sum256(append([]byte("reference"), make([]byte, 64<<20-len("reference"))...))
	if want := hex.EncodeToString(whole[:]); got != want {
		t.Errorf("hash %s, want %s", got, want)
	}
}
