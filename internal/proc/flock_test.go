package proc

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func TestDefaultLockDirIgnoresRuntimeRootAndWorkingDirectory(t *testing.T) {
	t.Setenv(GPULockDirEnv, "")
	t.Setenv("KARSI_ROOT", "")
	want, err := ResolveLockDir()
	if err != nil {
		t.Fatal(err)
	}
	ws := t.TempDir()
	if err := os.Mkdir(filepath.Join(ws, ".karsi"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Chdir(ws)
	t.Setenv("KARSI_ROOT", filepath.Join(ws, "other-root"))
	if got, err := ResolveLockDir(); err != nil || got != want {
		t.Fatalf("lock directory = %q, want %q (err=%v)", got, want, err)
	}
	override := filepath.Join(ws, "shared")
	t.Setenv(GPULockDirEnv, override)
	if got, err := ResolveLockDir(); err != nil || got != override {
		t.Fatalf("%s must win: %q err=%v", GPULockDirEnv, got, err)
	}
}

// A cleaner of /tmp may delete a lock file while a caller waits for it. The waiter must then lock the
// file that the next caller will open, or both would hold the "same" lock.
func TestLockFileFollowsARecreatedFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "gpu-0.lock")
	unlockFirst, err := LockFile(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}
	waitingOnOld := make(chan struct{})
	var markOnce sync.Once
	got := make(chan func(), 1)
	go func() {
		unlock, err := lockFileWithTick(context.Background(), path, func() {
			markOnce.Do(func() { close(waitingOnOld) })
		})
		if err != nil {
			t.Error(err)
		}
		got <- unlock
	}()
	select {
	case <-waitingOnOld:
	case <-time.After(2 * time.Second):
		t.Fatal("waiter did not enter flockWait on the initial file")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	unlockFirst()
	unlock := <-got
	if unlock == nil {
		t.Fatal("the waiter got no lock")
	}
	defer unlock()
	ctx, cancel := context.WithTimeout(context.Background(), 3*lockPoll)
	defer cancel()
	if second, err := LockFile(ctx, path); err == nil {
		second()
		t.Fatal("two callers hold a lock on the same path")
	}
}

func TestTryLockFileDistinguishesHeldFromOpenError(t *testing.T) {
	path := filepath.Join(t.TempDir(), "session.lock")
	unlock, err := TryLockFile(path)
	if err != nil {
		t.Fatalf("first TryLockFile: %v", err)
	}
	defer unlock()
	if _, err := TryLockFile(path); !errors.Is(err, ErrLockHeld) {
		t.Fatalf("held lock err=%v, want ErrLockHeld", err)
	}
	missing := filepath.Join(t.TempDir(), "no-such-dir", "session.lock")
	if _, err := TryLockFile(missing); err == nil || errors.Is(err, ErrLockHeld) {
		t.Fatalf("open error err=%v, must fail without ErrLockHeld", err)
	}
}
