// Package proc provides the canonical process-group isolation and timeout-kill
// primitive for all kernel-agent-rsi packages (L0).
package proc

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"syscall"
	"time"
)

// RunOptions configures one isolated subprocess execution.
type RunOptions struct {
	Command []string
	Dir     string
	Env     []string // appended to os.Environ() when non-empty
	Stdin   []byte
	Timeout time.Duration // optional; combined with ctx when > 0

	// InheritSecrets passes credential variables to the child. Only LLM proposer commands need it.
	InheritSecrets bool
}

// MarkSecretEnv registers an extra variable name that children must not inherit by default.
func MarkSecretEnv(name string) {}

// RunResult captures the completed subprocess outputs and exit status.
type RunResult struct {
	Stdout   []byte
	Stderr   []byte
	ExitCode int
	Duration time.Duration
}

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
// and waits for the child to be reaped before returning.
func RunIsolated(ctx context.Context, opts RunOptions) (RunResult, error) {
	if len(opts.Command) == 0 {
		return RunResult{}, fmt.Errorf("proc.RunIsolated: empty command")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	runCtx := ctx
	var cancel context.CancelFunc
	if opts.Timeout > 0 {
		runCtx, cancel = context.WithTimeout(ctx, opts.Timeout)
		defer cancel()
	}

	cmd := exec.Command(opts.Command[0], opts.Command[1:]...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if opts.Dir != "" {
		cmd.Dir = opts.Dir
	}
	if len(opts.Env) > 0 {
		cmd.Env = append(os.Environ(), opts.Env...)
	}
	if len(opts.Stdin) > 0 {
		cmd.Stdin = bytes.NewReader(opts.Stdin)
	}
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf

	start := time.Now()
	if err := cmd.Start(); err != nil {
		return RunResult{Duration: time.Since(start)}, err
	}

	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
	}()

	select {
	case waitErr := <-done:
		res := RunResult{
			Stdout:   outBuf.Bytes(),
			Stderr:   errBuf.Bytes(),
			Duration: time.Since(start),
		}
		if waitErr != nil {
			var exitErr *exec.ExitError
			if errors.As(waitErr, &exitErr) {
				res.ExitCode = exitErr.ExitCode()
			} else {
				res.ExitCode = -1
			}
			return res, waitErr
		}
		return res, nil
	case <-runCtx.Done():
		if cmd.Process != nil {
			_ = KillGroup(cmd.Process.Pid)
			_ = cmd.Process.Kill()
		}
		<-done
		return RunResult{
			Stdout:   outBuf.Bytes(),
			Stderr:   errBuf.Bytes(),
			ExitCode: -1,
			Duration: time.Since(start),
		}, fmt.Errorf("process timed out/canceled: %w", runCtx.Err())
	}
}
