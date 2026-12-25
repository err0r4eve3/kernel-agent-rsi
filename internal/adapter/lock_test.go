package adapter

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

func TestLockDevice(t *testing.T) {
	dir := t.TempDir()
	t.Setenv(proc.GPULockDirEnv, dir)
	ctx, unlock, err := LockDevice(context.Background(), 3)
	if err != nil {
		t.Fatal(err)
	}
	// Nested use of the held context is a no-op, other devices are independent.
	_, again, err := LockDevice(ctx, 3)
	if err != nil {
		t.Fatal(err)
	}
	again()
	_, other, err := LockDevice(ctx, 4)
	if err != nil {
		t.Fatal(err)
	}
	other()

	short, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	if _, _, err := LockDevice(short, 3); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("goroutine wait must be cancelable: %v", err)
	}
	// Another process holds the lock through its own open file description.
	unlock()
	f, err := os.OpenFile(filepath.Join(dir, "gpu-3.lock"), os.O_RDWR, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatalf("unlock did not release: %v", err)
	}
	short2, cancel2 := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel2()
	if _, _, err := LockDevice(short2, 3); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("file lock wait must be cancelable: %v", err)
	}
	t.Setenv(proc.GPULockHeldEnv, "3")
	if _, free, err := LockDevice(context.Background(), 3); err != nil {
		t.Fatal(err)
	} else {
		free()
	}
}

func TestDefaultTimeoutCoversSpecSteps(t *testing.T) {
	f := newFixture(t, map[string]any{"timeout_sec": 900, "flush_cmd": []string{"true"}})
	r := &Runner{BridgeCmd: []string{"x", "adapter-cmd", "--spec", f.spec}}
	preflight := r.callTimeout(0, bridgeCall{cases: 1})
	measure := r.callTimeout(0, bridgeCall{cases: 1, samples: 4, timingMode: "cold"})
	if preflight < 4*900*time.Second || measure < preflight+8*900*time.Second {
		t.Fatalf("preflight=%v measure=%v", preflight, measure)
	}
	if got := r.callTimeout(time.Second, bridgeCall{cases: 1}); got != time.Second {
		t.Fatalf("request timeout ignored: %v", got)
	}
	t.Setenv("KARSI_ADAPTER_TIMEOUT_SEC", "7")
	if got := r.callTimeout(0, bridgeCall{cases: 1}); got != 7*time.Second {
		t.Fatalf("env timeout ignored: %v", got)
	}
}

func TestRunnerAndResidentCancel(t *testing.T) {
	t.Setenv(proc.GPULockDirEnv, t.TempDir())
	pf := filepath.Join(t.TempDir(), "pid")
	f := newFixture(t, map[string]any{"bench_cmd": sleeper(pf), "timeout_sec": 60})
	ctx, cancel := context.WithCancel(context.Background())
	go func() { readPID(pf); cancel() }()
	_, err := f.runner(t).Measure(MeasureRequest{Ctx: ctx, SourcePath: f.src, Samples: 1, TimingMode: "warm", Mode: "public", Monitor: "noop"})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("runner: %v", err)
	}
	requireDead(t, readPID(pf), 3*time.Second)

	rpf := filepath.Join(t.TempDir(), "pid")
	w := &ResidentWorker{Cmd: []string{"/bin/sh", "-c", "echo $$ > " + rpf + "; read l; exec sleep 30"}}
	defer w.Close()
	ctx2, cancel2 := context.WithCancel(context.Background())
	go func() { readPID(rpf); cancel2() }()
	if _, err := w.Measure(MeasureRequest{Ctx: ctx2, SourcePath: f.src}); !errors.Is(err, context.Canceled) {
		t.Fatalf("resident: %v", err)
	}
	requireDead(t, readPID(rpf), 3*time.Second)
}

func TestLockDirDoesNotFollowTMPDIR(t *testing.T) {
	t.Setenv(proc.GPULockDirEnv, "")
	t.Setenv("TMPDIR", t.TempDir())
	a, err := proc.ResolveLockDir()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("TMPDIR", t.TempDir())
	if b, err := proc.ResolveLockDir(); err != nil || a != b {
		t.Fatalf("two sessions of one user must share the lock directory: %q %q err=%v", a, b, err)
	}
}
