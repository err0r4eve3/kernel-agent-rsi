package adapter

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	gpuLockDirEnv  = "KARSI_GPU_LOCK_DIR"  // overrides the lock directory
	gpuLockHeldEnv = "KARSI_GPU_LOCK_HELD" // devices an ancestor already holds
	lockPoll       = 50 * time.Millisecond
)

// lockFile takes an exclusive flock on path, polling so that ctx can cancel the wait.
func lockFile(ctx context.Context, path string) (unlock func(), err error) {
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

type heldDevicesKey struct{}

// deviceSlots queues goroutines of this process per device.
var deviceSlots sync.Map

func heldDevices(ctx context.Context) []string {
	held, _ := ctx.Value(heldDevicesKey{}).([]string)
	if env := os.Getenv(gpuLockHeldEnv); env != "" {
		held = append(strings.Split(env, ","), held...)
	}
	return held
}

// HeldEnv tells child processes which devices are already locked on their behalf.
func HeldEnv(ctx context.Context) []string {
	if held := heldDevices(ctx); len(held) > 0 {
		return []string{gpuLockHeldEnv + "=" + strings.Join(held, ",")}
	}
	return nil
}

// LockDevice gives the caller exclusive use of one GPU across goroutines and processes of
// this user. The returned context must be used for work done under the lock, which makes
// nested locking of the same device a no-op.
func LockDevice(ctx context.Context, device int) (context.Context, func(), error) {
	token := strconv.Itoa(device)
	if slices.Contains(heldDevices(ctx), token) {
		return ctx, func() {}, nil
	}
	v, _ := deviceSlots.LoadOrStore(device, make(chan struct{}, 1))
	slot := v.(chan struct{})
	select {
	case slot <- struct{}{}:
	case <-ctx.Done():
		return ctx, nil, ctx.Err()
	}
	unlock, err := lockDeviceFile(ctx, token)
	if err != nil {
		<-slot
		return ctx, nil, err
	}
	held, _ := ctx.Value(heldDevicesKey{}).([]string)
	ctx = context.WithValue(ctx, heldDevicesKey{}, append(slices.Clone(held), token))
	return ctx, func() { unlock(); <-slot }, nil
}

// gpuLockDir creates the lock directory. The default does not follow TMPDIR, which differs between
// batch jobs and login shells of one user. /tmp is shared, so another user's directory is refused.
func gpuLockDir() (string, error) {
	if dir := os.Getenv(gpuLockDirEnv); dir != "" {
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

func lockDeviceFile(ctx context.Context, token string) (func(), error) {
	dir, err := gpuLockDir()
	if err != nil {
		return nil, infraf("GPU lock dir (set %s to use another one): %w", gpuLockDirEnv, err)
	}
	unlock, err := lockFile(ctx, filepath.Join(dir, "gpu-"+token+".lock"))
	if err != nil && ctx.Err() == nil {
		err = infraf("GPU lock: %w", err)
	}
	return unlock, err
}
