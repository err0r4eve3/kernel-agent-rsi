package proc

import (
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestWriteFileAtomicKeepsWholeFilesUnderParallelWriters(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "state.json")
	var wg sync.WaitGroup
	for i := range 16 {
		wg.Go(func() {
			data := []byte(fmt.Sprintf("%0*d", 1000+i, i))
			for range 20 {
				if err := WriteFileAtomic(path, data, 0o644); err != nil {
					t.Error(err)
				}
			}
		})
	}
	wg.Wait()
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
