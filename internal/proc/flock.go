package proc

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	// GPULockDirEnv overrides the cross-process device/slot lock directory.
	GPULockDirEnv = "KARSI_GPU_LOCK_DIR"
	// GPULockHeldEnv lists slot tokens already locked by an ancestor process.
	GPULockHeldEnv = "KARSI_GPU_LOCK_HELD"
	lockPoll       = 25 * time.Millisecond
)

type heldSlotsKey struct{}
type lockWaitTrackerKey struct{}

// WithLockWaitTracker attaches an atomic millisecond counter to ctx that accumulates time spent
// waiting inside non-reentrant LockSlot acquisitions. Trackers chain so nested scopes both receive
// the waited duration.
func WithLockWaitTracker(ctx context.Context, dst *atomic.Int64) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	if dst == nil {
		return ctx
	}
	prev, _ := ctx.Value(lockWaitTrackerKey{}).([]*atomic.Int64)
	next := make([]*atomic.Int64, 0, len(prev)+1)
	next = append(next, prev...)
	next = append(next, dst)
	return context.WithValue(ctx, lockWaitTrackerKey{}, next)
}

func recordLockWait(ctx context.Context, waitMs int64) {
	if ctx == nil || waitMs <= 0 {
		return
	}
	trackers, _ := ctx.Value(lockWaitTrackerKey{}).([]*atomic.Int64)
	for _, tr := range trackers {
		if tr != nil {
			tr.Add(waitMs)
		}
	}
}

var processSlots sync.Map

// NormalizeSlotToken maps "slot-0" -> "0", "gpu-1" -> "1", or sanitizes custom names
// so scheduler slots and numeric device locks share one canonical lock file and re-entrancy key.
func NormalizeSlotToken(slot string) string {
	s := strings.TrimSpace(slot)
	if s == "" {
		return "0"
	}
	for _, pfx := range []string{"slot-", "gpu-", "device-"} {
		if strings.HasPrefix(s, pfx) && len(s) > len(pfx) {
			s = s[len(pfx):]
			break
		}
	}
	var b strings.Builder
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "0"
	}
	return b.String()
}

func heldSlots(ctx context.Context) []string {
	var held []string
	if ctx != nil {
		if v, ok := ctx.Value(heldSlotsKey{}).([]string); ok {
			held = append(held, v...)
		}
	}
	if env := os.Getenv(GPULockHeldEnv); env != "" {
		held = append(strings.Split(env, ","), held...)
	}
	return held
}

// HeldSlotsEnv propagates already-held cross-process slot tokens to child processes.
func HeldSlotsEnv(ctx context.Context) []string {
	if held := heldSlots(ctx); len(held) > 0 {
		return []string{GPULockHeldEnv + "=" + strings.Join(held, ",")}
	}
	return nil
}

// ResolveLockDir returns the one lock directory of this user. A GPU belongs to the machine, so the
// directory must not depend on the runtime root, the working directory or TMPDIR: two campaigns with
// different roots would then hold the same device at once. Only KARSI_GPU_LOCK_DIR overrides it.
func ResolveLockDir() (string, error) {
	if dir := strings.TrimSpace(os.Getenv(GPULockDirEnv)); dir != "" {
		return dir, os.MkdirAll(dir, 0o700)
	}
	dir := fmt.Sprintf("/tmp/karsi-gpu-locks-%d", os.Getuid())
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	fi, err := os.Lstat(dir)
	if err != nil {
		return "", err
	}
	if st, ok := fi.Sys().(*syscall.Stat_t); !fi.IsDir() || !ok || int(st.Uid) != os.Getuid() {
		return "", fmt.Errorf("%s is not a directory owned by this user", dir)
	}
	return dir, nil
}

// LockFile acquires an exclusive context-cancellable POSIX flock on path. It returns only with a lock on
// the file that path names now: a cleaner may delete the file while a caller waits for it.
func LockFile(ctx context.Context, path string) (func(), error) {
	return lockFileWithTick(ctx, path, nil)
}

func lockFileWithTick(ctx context.Context, path string, onTick func()) (func(), error) {
	if ctx == nil {
		ctx = context.Background()
	}
	for {
		f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
		if err != nil {
			return nil, err
		}
		if err := flockWait(ctx, f, onTick); err != nil {
			_ = f.Close()
			return nil, err
		}
		held, herr := f.Stat()
		named, nerr := os.Stat(path)
		if herr == nil && nerr == nil && os.SameFile(held, named) {
			return func() {
				_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
				_ = f.Close()
			}, nil
		}
		_ = f.Close()
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}
}

// ErrLockHeld is returned by TryLockFile when another process already holds the lock.
var ErrLockHeld = errors.New("lock already held")

// TryLockFile is LockFile without the wait: it returns an error wrapping ErrLockHeld when another
// process holds the lock, and returns the raw error when the lock file cannot be opened.
func TryLockFile(path string) (func(), error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		_ = f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			return nil, fmt.Errorf("%w: %s (%v)", ErrLockHeld, path, err)
		}
		return nil, err
	}
	return func() {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
	}, nil
}

func flockWait(ctx context.Context, f *os.File, onTick func()) error {
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EINTR) {
			return err
		}
		select {
		case <-ctx.Done():
			if onTick != nil {
				onTick()
			}
			return ctx.Err()
		case <-time.After(lockPoll):
			if onTick != nil {
				onTick()
			}
		}
	}
}

// LockSlot acquires an exclusive, context-cancellable, re-entrant cross-process POSIX flock
// and in-process channel mutex for slot. Nested acquisitions of the same normalized token on
// the returned context (or in child processes via HeldSlotsEnv) succeed immediately as a no-op.
func LockSlot(ctx context.Context, slot string) (context.Context, func(), error) {
	if ctx == nil {
		ctx = context.Background()
	}
	token := NormalizeSlotToken(slot)
	if slices.Contains(heldSlots(ctx), token) {
		return ctx, func() {}, nil
	}
	dir, err := ResolveLockDir()
	if err != nil {
		return ctx, nil, fmt.Errorf("lock dir (set %s to override): %w", GPULockDirEnv, err)
	}
	absDir, aerr := filepath.Abs(dir)
	if aerr != nil {
		absDir = dir
	}
	waitStart := time.Now()
	var accountedMs int64
	flushWait := func() {
		cur := time.Since(waitStart).Milliseconds()
		if delta := cur - accountedMs; delta > 0 {
			recordLockWait(ctx, delta)
			accountedMs = cur
		}
	}
	memKey := absDir + "::" + token
	v, _ := processSlots.LoadOrStore(memKey, make(chan struct{}, 1))
	ch := v.(chan struct{})
waitChLoop:
	for {
		select {
		case ch <- struct{}{}:
			flushWait()
			break waitChLoop
		case <-ctx.Done():
			flushWait()
			return ctx, nil, ctx.Err()
		case <-time.After(lockPoll):
			flushWait()
		}
	}
	lockPath := filepath.Join(absDir, "gpu-"+token+".lock")
	unlockFile, err := lockFileWithTick(ctx, lockPath, flushWait)
	flushWait()
	if err != nil {
		<-ch
		return ctx, nil, err
	}
	now := time.Now()
	_ = os.Chtimes(lockPath, now, now) // a fresh time keeps /tmp cleaners away from a lock in use
	prev, _ := ctx.Value(heldSlotsKey{}).([]string)
	nextCtx := context.WithValue(ctx, heldSlotsKey{}, append(slices.Clone(prev), token))
	return nextCtx, func() {
		unlockFile()
		<-ch
	}, nil
}
