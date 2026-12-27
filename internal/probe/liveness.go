package probe

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// LivenessConfig configures a local or remote SSH job liveness probe.
type LivenessConfig struct {
	Transport     string        `json:"transport"` // local | ssh
	LocalDir      string        `json:"local_dir,omitempty"`
	SSHHost       string        `json:"ssh_host,omitempty"`
	RemoteDir     string        `json:"remote_dir,omitempty"`
	Timeout       time.Duration `json:"timeout,omitempty"`
	HeartbeatPath string        `json:"heartbeat_path,omitempty"`
	HeartbeatTTL  time.Duration `json:"heartbeat_ttl,omitempty"`
}

// LivenessStatus represents the parsed job state.
type LivenessStatus struct {
	State    string
	PID      int
	ExitCode *int
}

// LivenessProbe checks whether a local or remote job is PREPARED, RUNNING, SUCCEEDED, FAILED, or EXITED_WITHOUT_CODE.
type LivenessProbe struct {
	Config LivenessConfig
}

func (p LivenessProbe) heartbeatExpired(ctx context.Context, pid int) bool {
	if p.Config.HeartbeatPath != "" && p.Config.HeartbeatTTL > 0 {
		if fi, err := os.Stat(p.Config.HeartbeatPath); err == nil {
			if time.Since(fi.ModTime()) > p.Config.HeartbeatTTL {
				return true
			}
		}
	}
	// Guard against post-reboot PID reuse: when job.pid holds an ExpectedCmd token in job.cmd
	// and `ps -p <pid> -o command=` clearly belongs to an unrelated non-shell/non-karsi process, treat as dead.
	if p.Config.LocalDir != "" && pid > 0 {
		if expBytes, err := os.ReadFile(filepath.Join(p.Config.LocalDir, "job.cmd")); err == nil {
			exp := strings.TrimSpace(string(expBytes))
			if exp != "" {
				res, perr := proc.RunIsolated(ctx, proc.RunOptions{
					Command: []string{"ps", "-p", strconv.Itoa(pid), "-o", "command="},
					Timeout: 2 * time.Second,
				})
				if perr == nil {
					cmdline := strings.TrimSpace(string(res.Stdout))
					if cmdline != "" && !strings.Contains(cmdline, "/sh") && !strings.Contains(cmdline, "sh ") && !strings.Contains(cmdline, exp) && !strings.Contains(cmdline, "kernel-agent-rsi") {
						return true
					}
				}
			}
		}
	}
	return false
}

// localExit reads the exit code that a finished local job leaves; ok is false while there is none.
func localExit(dir string) (st LivenessStatus, ok bool) {
	b, err := os.ReadFile(filepath.Join(dir, "exit_code"))
	if err != nil {
		return LivenessStatus{}, false
	}
	code, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil {
		return LivenessStatus{State: "EXITED_WITHOUT_CODE"}, true
	}
	st = LivenessStatus{State: "FAILED", ExitCode: &code}
	if code == 0 {
		st.State = "SUCCEEDED"
	}
	return st, true
}

// Inspect returns the structured liveness state of the configured job.
func (p LivenessProbe) Inspect(ctx context.Context) (LivenessStatus, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if p.Config.Transport == "local" || p.Config.Transport == "" {
		abs := p.Config.LocalDir
		if st, ok := localExit(abs); ok {
			return st, nil
		}
		if b, err := os.ReadFile(filepath.Join(abs, "job.pid")); err == nil {
			pid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
			if proc.PIDAlive(pid) && !p.heartbeatExpired(ctx, pid) {
				return LivenessStatus{State: "RUNNING", PID: pid}, nil
			}
			// The job may have written its exit code and ended since the first look.
			if st, ok := localExit(abs); ok {
				return st, nil
			}
			return LivenessStatus{State: "EXITED_WITHOUT_CODE", PID: pid}, nil
		}
		return LivenessStatus{State: "PREPARED"}, nil
	}

	timeout := p.Config.Timeout
	if timeout <= 0 {
		timeout = 10 * time.Second
	}
	script := fmt.Sprintf("cd %s && if [ -f exit_code ]; then echo DONE:$(cat exit_code); elif [ -f job.pid ] && kill -0 $(cat job.pid) 2>/dev/null; then echo RUNNING:$(cat job.pid); elif [ -f exit_code ]; then echo DONE:$(cat exit_code); elif [ -f job.pid ]; then echo LOST:$(cat job.pid); else echo PREPARED; fi", proc.ShellQuote(p.Config.RemoteDir))
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: []string{"ssh", "--", p.Config.SSHHost, script},
		Timeout: timeout,
	})
	if err != nil {
		return LivenessStatus{}, err
	}
	lines := strings.Split(strings.TrimSpace(string(res.Stdout)), "\n")
	tok := lines[len(lines)-1]
	switch {
	case strings.HasPrefix(tok, "DONE:"):
		raw := strings.TrimSpace(strings.TrimPrefix(tok, "DONE:"))
		code, convErr := strconv.Atoi(raw)
		if convErr != nil {
			return LivenessStatus{State: "EXITED_WITHOUT_CODE"}, nil
		}
		st := "FAILED"
		if code == 0 {
			st = "SUCCEEDED"
		}
		return LivenessStatus{State: st, ExitCode: &code}, nil
	case strings.HasPrefix(tok, "RUNNING:"):
		pid, _ := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(tok, "RUNNING:")))
		return LivenessStatus{State: "RUNNING", PID: pid}, nil
	case strings.HasPrefix(tok, "LOST:"):
		pid, _ := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(tok, "LOST:")))
		return LivenessStatus{State: "EXITED_WITHOUT_CODE", PID: pid}, nil
	default:
		return LivenessStatus{State: "PREPARED"}, nil
	}
}
