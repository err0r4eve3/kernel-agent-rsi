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
type lockContendedHookKey struct{}

// WithLockContendedHook registers a one-shot callback invoked the first time LockSlotWithWaitLimit
// must wait for a busy in-process or cross-process device slot.
func WithLockContendedHook(ctx context.Context, fn func(slot string)) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	if fn == nil {
		return ctx
	}
	return context.WithValue(ctx, lockContendedHookKey{}, fn)
}

// TimeSpan represents a half-open UTC wall-clock interval [Start, End).
type TimeSpan struct {
	Start time.Time
	End   time.Time
}

// MergeTimeSpansMillis clips intervals to [clipStart, clipEnd] (when non-zero), merges all
// overlapping or adjacent intervals, and returns the exact union duration in milliseconds.
func MergeTimeSpansMillis(spans []TimeSpan, clipStart, clipEnd time.Time) int64 {
	if len(spans) == 0 {
		return 0
	}
	valid := make([]TimeSpan, 0, len(spans))
	for _, sp := range spans {
		s, e := sp.Start, sp.End
		if !clipStart.IsZero() && s.Before(clipStart) {
			s = clipStart
		}
		if !clipEnd.IsZero() && e.After(clipEnd) {
			e = clipEnd
		}
		if e.After(s) {
			valid = append(valid, TimeSpan{Start: s, End: e})
		}
	}
	if len(valid) == 0 {
		return 0
	}
	slices.SortFunc(valid, func(a, b TimeSpan) int {
		if c := a.Start.Compare(b.Start); c != 0 {
			return c
		}
		return a.End.Compare(b.End)
	})
	var totalNano int64
	cur := valid[0]
	for _, sp := range valid[1:] {
		if !sp.Start.After(cur.End) {
			if sp.End.After(cur.End) {
				cur.End = sp.End
			}
			continue
		}
		totalNano += cur.End.Sub(cur.Start).Nanoseconds()
		cur = sp
	}
	totalNano += cur.End.Sub(cur.Start).Nanoseconds()
	if totalNano <= 0 {
		return 0
	}
	return totalNano / int64(time.Millisecond)
}

type activeWaitEntry struct {
	monoStart time.Time
	utcStart  time.Time
}

type lockWaitSpanTracker struct {
	dst            *atomic.Int64
	mu             sync.Mutex
	completedNano  int64
	completedSpans []TimeSpan
	drainedCount   int
	activeStarts   map[uint64]activeWaitEntry
	nextID         uint64
}

// WithLockWaitTracker attaches a span and millisecond tracker to ctx that accumulates time spent
// waiting inside non-reentrant LockSlot acquisitions. Trackers chain so nested scopes both receive
// the waited intervals and durations.
func WithLockWaitTracker(ctx context.Context, dst *atomic.Int64) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	prev, _ := ctx.Value(lockWaitTrackerKey{}).([]*lockWaitSpanTracker)
	next := make([]*lockWaitSpanTracker, 0, len(prev)+1)
	next = append(next, prev...)
	next = append(next, &lockWaitSpanTracker{
		dst:          dst,
		activeStarts: make(map[uint64]activeWaitEntry),
	})
	return context.WithValue(ctx, lockWaitTrackerKey{}, next)
}

func beginLockWait(ctx context.Context, start time.Time) func(done bool) {
	if ctx == nil {
		return func(bool) {}
	}
	trackers, _ := ctx.Value(lockWaitTrackerKey{}).([]*lockWaitSpanTracker)
	if len(trackers) == 0 {
		return func(bool) {}
	}
	utcStart := time.Now().UTC()
	type handle struct {
		tr *lockWaitSpanTracker
		id uint64
	}
	handles := make([]handle, 0, len(trackers))
	for _, tr := range trackers {
		if tr == nil {
			continue
		}
		tr.mu.Lock()
		tr.nextID++
		id := tr.nextID
		tr.activeStarts[id] = activeWaitEntry{monoStart: start, utcStart: utcStart}
		tr.mu.Unlock()
		handles = append(handles, handle{tr: tr, id: id})
	}
	var mu sync.Mutex
	var flushedMs int64
	var finished bool
	return func(done bool) {
		mu.Lock()
		defer mu.Unlock()
		if finished {
			return
		}
		elapsed := time.Since(start)
		if elapsed < 0 {
			elapsed = 0
		}
		curMs := elapsed.Milliseconds()
		deltaMs := curMs - flushedMs
		if deltaMs > 0 {
			flushedMs = curMs
		}
		if done {
			finished = true
		}
		for _, h := range handles {
			if done {
				h.tr.mu.Lock()
				delete(h.tr.activeStarts, h.id)
				h.tr.completedNano += elapsed.Nanoseconds()
				if elapsed > 0 {
					h.tr.completedSpans = append(h.tr.completedSpans, TimeSpan{
						Start: utcStart,
						End:   utcStart.Add(elapsed),
					})
				}
				h.tr.mu.Unlock()
			}
			if deltaMs > 0 && h.tr.dst != nil {
				h.tr.dst.Add(deltaMs)
			}
		}
	}
}

func innermostLockWaitTracker(ctx context.Context) *lockWaitSpanTracker {
	if ctx == nil {
		return nil
	}
	trackers, _ := ctx.Value(lockWaitTrackerKey{}).([]*lockWaitSpanTracker)
	if len(trackers) == 0 {
		return nil
	}
	return trackers[len(trackers)-1]
}

// CompletedLockWaitSpans returns all finished LockSlot wait intervals recorded on the innermost tracker of ctx.
func CompletedLockWaitSpans(ctx context.Context) []TimeSpan {
	tr := innermostLockWaitTracker(ctx)
	if tr == nil {
		return nil
	}
	tr.mu.Lock()
	out := slices.Clone(tr.completedSpans)
	tr.mu.Unlock()
	return out
}

// DrainLockWaitSpans returns completed LockSlot wait intervals not yet drained from the innermost tracker of ctx.
func DrainLockWaitSpans(ctx context.Context) []TimeSpan {
	tr := innermostLockWaitTracker(ctx)
	if tr == nil {
		return nil
	}
	tr.mu.Lock()
	if tr.drainedCount >= len(tr.completedSpans) {
		tr.mu.Unlock()
		return nil
	}
	out := slices.Clone(tr.completedSpans[tr.drainedCount:])
	tr.drainedCount = len(tr.completedSpans)
	tr.mu.Unlock()
	return out
}

// CurrentLockWaitSpans returns finished (undrained) plus currently in-progress LockSlot wait intervals
// on the innermost tracker of ctx.
func CurrentLockWaitSpans(ctx context.Context) []TimeSpan {
	tr := innermostLockWaitTracker(ctx)
	if tr == nil {
		return nil
	}
	tr.mu.Lock()
	out := make([]TimeSpan, 0, len(tr.completedSpans)-tr.drainedCount+len(tr.activeStarts))
	if tr.drainedCount < len(tr.completedSpans) {
		out = append(out, tr.completedSpans[tr.drainedCount:]...)
	}
	for _, entry := range tr.activeStarts {
		if d := time.Since(entry.monoStart); d > 0 {
			out = append(out, TimeSpan{Start: entry.utcStart, End: entry.utcStart.Add(d)})
		}
	}
	tr.mu.Unlock()
	return out
}

// CurrentLockWaitMillis returns completed plus currently in-progress LockSlot wait time in
// milliseconds for the innermost tracker attached to ctx.
func CurrentLockWaitMillis(ctx context.Context) int64 {
	tr := innermostLockWaitTracker(ctx)
	if tr == nil {
		return 0
	}
	tr.mu.Lock()
	totalNano := tr.completedNano
	for _, entry := range tr.activeStarts {
		if d := time.Since(entry.monoStart); d > 0 {
			totalNano += d.Nanoseconds()
		}
	}
	tr.mu.Unlock()
	if totalNano <= 0 {
		return 0
	}
	return totalNano / int64(time.Millisecond)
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
	return SafeToken(s)
}

// IsHex reports whether s has only hexadecimal digits, and at least one.
func IsHex(s string) bool {
	return s != "" && strings.Trim(s, "0123456789abcdefABCDEF") == ""
}

// SafeToken replaces every character that is not an ASCII letter, a digit, "-" or "_", so s can name a file.
func SafeToken(s string) string {
	return strings.Map(func(r rune) rune {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			return r
		}
		return '_'
	}, s)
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
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return dir, fmt.Errorf("%w: %w", ErrLockDir, err)
		}
		fi, err := os.Stat(dir)
		if err != nil {
			return dir, fmt.Errorf("%w: %w", ErrLockDir, err)
		}
		if !fi.IsDir() {
			return dir, fmt.Errorf("%w: %s is not a directory", ErrLockDir, dir)
		}
		return dir, nil
	}
	dir := fmt.Sprintf("/tmp/karsi-gpu-locks-%d", os.Getuid())
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", fmt.Errorf("%w: %w", ErrLockDir, err)
	}
	fi, err := os.Lstat(dir)
	if err != nil {
		return "", fmt.Errorf("%w: %w", ErrLockDir, err)
	}
	if st, ok := fi.Sys().(*syscall.Stat_t); !fi.IsDir() || !ok || int(st.Uid) != os.Getuid() {
		return "", fmt.Errorf("%w: %s is not a directory owned by this user", ErrLockDir, dir)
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
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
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

// ErrLockDir marks a cross-process GPU lock directory that cannot be created, opened, or validated.
var ErrLockDir = errors.New("unusable GPU lock directory")

// ErrSlotWaitTimeout is returned by LockSlotWithWaitLimit when maxWait expires while acquiring a busy slot.
var ErrSlotWaitTimeout = errors.New("slot lock wait timed out")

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
	return LockSlotWithWaitLimit(ctx, slot, 0)
}

// LockSlotWithWaitLimit behaves like LockSlot, except when maxWait > 0 it bounds only the
// lock-acquisition wait to maxWait (returning ErrSlotWaitTimeout if the slot stays busy) while
// deriving the returned held-slot context from ctx without carrying the short wait deadline.
func LockSlotWithWaitLimit(ctx context.Context, slot string, maxWait time.Duration) (context.Context, func(), error) {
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
	waitCtx := ctx
	var cancelWait context.CancelFunc
	if maxWait > 0 {
		waitCtx, cancelWait = context.WithTimeout(ctx, maxWait)
		defer cancelWait()
	}
	classifyWaitErr := func(werr error) error {
		if maxWait > 0 && ctx.Err() == nil && errors.Is(werr, context.DeadlineExceeded) {
			return fmt.Errorf("%w: slot %s", ErrSlotWaitTimeout, token)
		}
		return werr
	}
	waitStart := time.Now()
	endWait := beginLockWait(ctx, waitStart)
	var notifyOnce sync.Once
	notifyContended := func() {
		if fn, ok := ctx.Value(lockContendedHookKey{}).(func(string)); ok && fn != nil {
			notifyOnce.Do(func() { fn(token) })
		}
	}
	memKey := absDir + "::" + token
	v, _ := processSlots.LoadOrStore(memKey, make(chan struct{}, 1))
	ch := v.(chan struct{})
	select {
	case ch <- struct{}{}:
		endWait(false)
	default:
		notifyContended()
	waitChLoop:
		for {
			select {
			case ch <- struct{}{}:
				endWait(false)
				break waitChLoop
			case <-waitCtx.Done():
				endWait(true)
				return ctx, nil, classifyWaitErr(waitCtx.Err())
			case <-time.After(lockPoll):
				endWait(false)
			}
		}
	}
	lockPath := filepath.Join(absDir, "gpu-"+token+".lock")
	unlockFile, err := lockFileWithTick(waitCtx, lockPath, func() {
		notifyContended()
		endWait(false)
	})
	if err != nil {
		<-ch
		endWait(true)
		return ctx, nil, classifyWaitErr(err)
	}
	endWait(true)
	now := time.Now()
	_ = os.Chtimes(lockPath, now, now) // a fresh time keeps /tmp cleaners away from a lock in use
	prev, _ := ctx.Value(heldSlotsKey{}).([]string)
	nextCtx := context.WithValue(ctx, heldSlotsKey{}, append(slices.Clone(prev), token))
	return nextCtx, func() {
		unlockFile()
		<-ch
	}, nil
}
