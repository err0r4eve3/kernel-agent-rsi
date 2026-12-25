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
	"syscall"
	"time"
)

const (
	// GPULockDirEnv overrides the cross-process device/slot lock directory.
	GPULockDirEnv = "KARSI_GPU_LOCK_DIR"
	// GPULockHeldEnv lists slot tokens already locked by an ancestor process.
	GPULockHeldEnv = "KARSI_GPU_LOCK_HELD"
	lockPoll       = 50 * time.Millisecond
)

type heldSlotsKey struct{}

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

// ResolveLockDir resolves the cross-process lock directory, honoring KARSI_GPU_LOCK_DIR,
// preferredDir, KARSI_ROOT/locks, a workspace-local .karsi/locks when .karsi exists,
// and finally a user-owned /tmp directory independent of TMPDIR.
func ResolveLockDir(preferredDir string) (string, error) {
	if dir := strings.TrimSpace(os.Getenv(GPULockDirEnv)); dir != "" {
		return dir, os.MkdirAll(dir, 0o700)
	}
	if dir := strings.TrimSpace(preferredDir); dir != "" {
		return dir, os.MkdirAll(dir, 0o700)
	}
	if root := strings.TrimSpace(os.Getenv("KARSI_ROOT")); root != "" {
		dir := filepath.Join(root, "locks")
		return dir, os.MkdirAll(dir, 0o700)
	}
	if fi, err := os.Stat(".karsi"); err == nil && fi.IsDir() {
		dir := filepath.Join(".karsi", "locks")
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

// LockFile acquires an exclusive context-cancellable POSIX flock on path.
func LockFile(ctx context.Context, path string) (func(), error) {
	if ctx == nil {
		ctx = context.Background()
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	for {
		err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return func() {
				_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
				_ = f.Close()
			}, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) && !errors.Is(err, syscall.EINTR) {
			_ = f.Close()
			return nil, err
		}
		select {
		case <-ctx.Done():
			_ = f.Close()
			return nil, ctx.Err()
		case <-time.After(lockPoll):
		}
	}
}

// LockSlot acquires an exclusive, context-cancellable, re-entrant cross-process POSIX flock
// and in-process channel mutex for slot. Nested acquisitions of the same normalized token on
// the returned context (or in child processes via HeldSlotsEnv) succeed immediately as a no-op.
func LockSlot(ctx context.Context, preferredDir, slot string) (context.Context, func(), error) {
	if ctx == nil {
		ctx = context.Background()
	}
	token := NormalizeSlotToken(slot)
	if slices.Contains(heldSlots(ctx), token) {
		return ctx, func() {}, nil
	}
	dir, err := ResolveLockDir(preferredDir)
	if err != nil {
		return ctx, nil, fmt.Errorf("lock dir (set %s to override): %w", GPULockDirEnv, err)
	}
	absDir, aerr := filepath.Abs(dir)
	if aerr != nil {
		absDir = dir
	}
	memKey := absDir + "::" + token
	v, _ := processSlots.LoadOrStore(memKey, make(chan struct{}, 1))
	ch := v.(chan struct{})
	select {
	case ch <- struct{}{}:
	case <-ctx.Done():
		return ctx, nil, ctx.Err()
	}
	unlockFile, err := LockFile(ctx, filepath.Join(absDir, "gpu-"+token+".lock"))
	if err != nil {
		<-ch
		return ctx, nil, err
	}
	prev, _ := ctx.Value(heldSlotsKey{}).([]string)
	nextCtx := context.WithValue(ctx, heldSlotsKey{}, append(slices.Clone(prev), token))
	return nextCtx, func() {
		unlockFile()
		<-ch
	}, nil
}
