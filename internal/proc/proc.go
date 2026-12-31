// Package proc provides the canonical process-group isolation and timeout-kill
// primitive for all kernel-agent-rsi packages (L0).
package proc

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"sync"
	"syscall"
	"time"
)

type syncLineTee struct {
	mu  sync.Mutex
	dst io.Writer
}

type lineStreamWriter struct {
	parent *syncLineTee
	buf    bytes.Buffer
}

func (w *lineStreamWriter) Write(p []byte) (int, error) {
	w.parent.mu.Lock()
	defer w.parent.mu.Unlock()
	total := len(p)
	for len(p) > 0 {
		nl := bytes.IndexByte(p, '\n')
		if nl < 0 {
			_, _ = w.buf.Write(p)
			break
		}
		_, _ = w.buf.Write(p[:nl+1])
		if err := w.flushUnderLock(); err != nil {
			return total, err
		}
		p = p[nl+1:]
	}
	return total, nil
}

func (w *lineStreamWriter) flush() error {
	w.parent.mu.Lock()
	defer w.parent.mu.Unlock()
	return w.flushUnderLock()
}

func (w *lineStreamWriter) flushUnderLock() error {
	if w.buf.Len() == 0 {
		return nil
	}
	_, err := w.parent.dst.Write(w.buf.Bytes())
	w.buf.Reset()
	return err
}

// waitDelay bounds how long Wait lingers on pipes held by descendants of an exited child.
const waitDelay = 2 * time.Second

// RunOptions configures one isolated subprocess execution.
type RunOptions struct {
	Command []string
	Dir     string
	Env     []string // appended to the inherited environment
	Stdin   []byte
	Timeout time.Duration // optional; combined with ctx when > 0

	// InheritSecrets passes credential variables to the child. Only LLM proposer commands need it.
	InheritSecrets bool
	// TermGrace, when > 0, sends SIGTERM first so the child can stop its own process
	// groups, and SIGKILLs after this long.
	TermGrace time.Duration
	// GuardOrphans kills the child's group even if this process is SIGKILLed.
	GuardOrphans bool
	// MaxOutputBytes caps each captured stream (0 = DefaultMaxOutputBytes).
	MaxOutputBytes int
	// Tee, when set, also receives both output streams as they arrive. Both write to it at the same time.
	Tee io.Writer
}

// RunResult captures the completed subprocess outputs and exit status.
type RunResult struct {
	Stdout   []byte // the last MaxOutputBytes bytes
	Stderr   []byte
	ExitCode int
	Duration time.Duration

	StdoutTruncated bool
}

// StartError reports that the command never ran (missing, not executable, ...).
type StartError struct{ Err error }

func (e *StartError) Error() string { return e.Err.Error() }
func (e *StartError) Unwrap() error { return e.Err }

// KillGroup sends SIGKILL to the process group leader and its descendants.
// A non-positive pid is ignored cleanly.
func KillGroup(pid int) error {
	if pid <= 0 {
		return nil
	}
	err := syscall.Kill(-pid, syscall.SIGKILL)
	if err != nil && !errors.Is(err, syscall.ESRCH) {
		return err
	}
	return nil
}

// RunIsolated executes opts.Command inside its own POSIX process group (Setpgid: true).
// On context cancellation or timeout, it kills the entire process group via KillGroup
// and waits for the child to be reaped before returning. Descendants that are still in the
// group when the child exits are killed too, whatever its exit status.
func RunIsolated(ctx context.Context, opts RunOptions) (RunResult, error) {
	if len(opts.Command) == 0 {
		return RunResult{}, fmt.Errorf("proc.RunIsolated: empty command")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	runCtx := ctx
	if opts.Timeout > 0 {
		var cancel context.CancelFunc
		runCtx, cancel = context.WithTimeout(ctx, opts.Timeout)
		defer cancel()
	}
	if err := runCtx.Err(); err != nil {
		return RunResult{ExitCode: -1}, fmt.Errorf("process timed out/canceled: %w", err)
	}

	cmd := exec.Command(opts.Command[0], opts.Command[1:]...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Dir = opts.Dir
	cmd.Env = ChildEnv(opts.InheritSecrets, opts.Env)
	cmd.WaitDelay = waitDelay
	if len(opts.Stdin) > 0 {
		cmd.Stdin = bytes.NewReader(opts.Stdin)
	}
	limit := opts.MaxOutputBytes
	if limit <= 0 {
		limit = DefaultMaxOutputBytes
	}
	outBuf, errBuf := &tailBuffer{max: limit}, &tailBuffer{max: limit}
	cmd.Stdout, cmd.Stderr = outBuf, errBuf
	var outTee, errTee *lineStreamWriter
	if opts.Tee != nil {
		slt := &syncLineTee{dst: opts.Tee}
		outTee = &lineStreamWriter{parent: slt}
		errTee = &lineStreamWriter{parent: slt}
		cmd.Stdout, cmd.Stderr = io.MultiWriter(outBuf, outTee), io.MultiWriter(errBuf, errTee)
	}

	var armGuard func(int) func()
	var abortGuard func()
	if opts.GuardOrphans {
		armGuard, abortGuard = prepareGuard()
		defer bindToParent(cmd)()
	}
	start := time.Now()
	if err := cmd.Start(); err != nil {
		if abortGuard != nil {
			abortGuard()
		}
		return RunResult{Duration: time.Since(start)}, &StartError{err}
	}
	if armGuard != nil {
		defer armGuard(cmd.Process.Pid)()
	}
	collect := func() RunResult {
		if outTee != nil {
			_ = outTee.flush()
		}
		if errTee != nil {
			_ = errTee.flush()
		}
		res := RunResult{Duration: time.Since(start)}
		res.Stdout, res.StdoutTruncated = outBuf.result()
		res.Stderr, _ = errBuf.result()
		return res
	}

	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
	}()

	select {
	case waitErr := <-done:
		_ = KillGroup(cmd.Process.Pid)
		if errors.Is(waitErr, exec.ErrWaitDelay) { // exited 0, a descendant kept a pipe open
			waitErr = nil
		}
		res := collect()
		if waitErr != nil {
			var exitErr *exec.ExitError
			if errors.As(waitErr, &exitErr) {
				res.ExitCode = exitErr.ExitCode()
			} else {
				res.ExitCode = -1
			}
		}
		return res, waitErr
	case <-runCtx.Done():
		stopGroup(cmd, done, opts.TermGrace)
		res := collect()
		res.ExitCode = -1
		return res, fmt.Errorf("process timed out/canceled: %w", runCtx.Err())
	}
}

// stopGroup terminates the child's group and returns once the child is reaped.
func stopGroup(cmd *exec.Cmd, done <-chan error, grace time.Duration) {
	pid := cmd.Process.Pid
	reaped := false
	if grace > 0 && syscall.Kill(-pid, syscall.SIGTERM) == nil {
		deadline := time.After(grace)
	wait:
		for {
			select {
			case <-done:
				reaped = true
			case <-deadline:
				break wait
			case <-time.After(20 * time.Millisecond):
			}
			// Members may outlive the leader while they clean up.
			if reaped && syscall.Kill(-pid, 0) != nil {
				return
			}
		}
	}
	_ = KillGroup(pid)
	_ = cmd.Process.Kill()
	if !reaped {
		<-done
	}
}

// LookPath resolves an executable on PATH behind the canonical internal/proc os/exec boundary.
func LookPath(file string) (string, error) {
	return exec.LookPath(file)
}
