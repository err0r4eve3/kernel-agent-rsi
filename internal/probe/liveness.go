package probe

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// LivenessConfig configures a local or remote SSH job liveness probe.
type LivenessConfig struct {
	ID            string        `json:"id,omitempty"`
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

func (p LivenessProbe) ID() string {
	if p.Config.ID != "" {
		return p.Config.ID
	}
	return "liveness"
}

func (p LivenessProbe) Kind() Kind { return KindLiveness }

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

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func pidAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	return syscall.Kill(pid, 0) == nil
}

// Inspect returns the structured liveness state of the configured job.
func (p LivenessProbe) Inspect(ctx context.Context) (LivenessStatus, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if p.Config.Transport == "local" || p.Config.Transport == "" {
		abs := p.Config.LocalDir
		if b, err := os.ReadFile(filepath.Join(abs, "exit_code")); err == nil {
			raw := strings.TrimSpace(string(b))
			if code, convErr := strconv.Atoi(raw); convErr == nil {
				st := "FAILED"
				if code == 0 {
					st = "SUCCEEDED"
				}
				return LivenessStatus{State: st, ExitCode: &code}, nil
			}
			return LivenessStatus{State: "EXITED_WITHOUT_CODE"}, nil
		}
		if b, err := os.ReadFile(filepath.Join(abs, "job.pid")); err == nil {
			pid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
			if pidAlive(pid) && !p.heartbeatExpired(ctx, pid) {
				return LivenessStatus{State: "RUNNING", PID: pid}, nil
			}
			return LivenessStatus{State: "EXITED_WITHOUT_CODE", PID: pid}, nil
		}
		return LivenessStatus{State: "PREPARED"}, nil
	}

	timeout := p.Config.Timeout
	if timeout <= 0 {
		timeout = 10 * time.Second
	}
	script := fmt.Sprintf("cd %s && if [ -f exit_code ]; then echo DONE:$(cat exit_code); elif [ -f job.pid ] && kill -0 $(cat job.pid) 2>/dev/null; then echo RUNNING:$(cat job.pid); elif [ -f job.pid ]; then echo LOST:$(cat job.pid); else echo PREPARED; fi", shellQuote(p.Config.RemoteDir))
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

func (p LivenessProbe) Check(ctx context.Context) Report {
	start := time.Now()
	st, err := p.Inspect(ctx)
	rep := Report{
		ProbeID:    p.ID(),
		Kind:       KindLiveness,
		Coverage:   CoverageComplete,
		DurationMs: time.Since(start).Milliseconds(),
		Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
	}
	if err != nil {
		rep.Status = StatusError
		rep.Coverage = CoveragePartial
		rep.Reasons = []string{err.Error()}
		return rep
	}
	rep.Metrics = map[string]any{"state": st.State}
	if st.PID > 0 {
		rep.Metrics["pid"] = st.PID
	}
	if st.ExitCode != nil {
		rep.Metrics["exit_code"] = *st.ExitCode
	}
	switch st.State {
	case "FAILED", "EXITED_WITHOUT_CODE":
		rep.Status = StatusFail
		rep.Reasons = []string{"job state: " + st.State}
	default:
		rep.Status = StatusPass
	}
	return rep
}
