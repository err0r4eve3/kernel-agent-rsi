package queue

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/runner"
)

const (
	StateQueued    = "QUEUED"
	StateRunning   = "RUNNING"
	StateSucceeded = "SUCCEEDED"
	StateFailed    = "FAILED"
	StateCanceled  = "CANCELED"
)

type Job struct {
	ID         string   `json:"id"`
	State      string   `json:"state"`
	AttemptDir string   `json:"attempt_dir"`
	Command    []string `json:"command"`
	Transport  string   `json:"transport"`
	CreatedAt  string   `json:"created_at"`
	StartedAt  string   `json:"started_at,omitempty"`
	FinishedAt string   `json:"finished_at,omitempty"`
	ExitCode   *int     `json:"exit_code,omitempty"`
}

type EnqueueRequest struct {
	ID              string
	Command         []string
	Files           map[string]string
	ExpectedOutputs []string
	Transport       string
	SSHHost         string
	RemoteDir       string
	WaitIdleCmd     string
}

type StatusReport struct {
	RunningCount  int   `json:"running_count"`
	QueuedCount   int   `json:"queued_count"`
	DoneCount     int   `json:"done_count"`
	CanceledCount int   `json:"canceled_count"`
	Jobs          []Job `json:"jobs"`
}

// Queue is a single-GPU FIFO queue protected by a POSIX flock file lock.
// At most one job may be RUNNING per queue directory at any instant.
type Queue struct {
	Dir       string
	HostGuard *adapter.HostGuardConfig
}

func Open(dir string) (*Queue, error) {
	if err := os.MkdirAll(filepath.Join(dir, "attempts"), 0o755); err != nil {
		return nil, err
	}
	return &Queue{Dir: dir}, nil
}

func (q *Queue) statePath() string {
	return filepath.Join(q.Dir, "queue.json")
}

func (q *Queue) withLock(fn func(jobs *[]Job) error) error {
	lockPath := filepath.Join(q.Dir, "queue.lock")
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }()

	var jobs []Job
	b, err := os.ReadFile(q.statePath())
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("read queue state: %w", err)
	}
	if err == nil {
		if err := json.Unmarshal(b, &jobs); err != nil {
			return fmt.Errorf("corrupt queue state: %w", err)
		}
	}
	if err := fn(&jobs); err != nil {
		return err
	}
	b, err = json.MarshalIndent(jobs, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(q.Dir, ".queue-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(append(b, '\n')); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	_ = tmp.Close()
	return os.Rename(tmpName, q.statePath())
}

func (q *Queue) Enqueue(req EnqueueRequest) (Job, error) {
	if req.ID == "" {
		return Job{}, errors.New("job ID must be nonempty")
	}
	if req.Transport == "" {
		req.Transport = "local"
	}
	var out Job
	err := q.withLock(func(jobs *[]Job) error {
		for _, j := range *jobs {
			if j.ID == req.ID {
				return fmt.Errorf("job %q already exists in queue", req.ID)
			}
		}
		attemptDir := filepath.Join(q.Dir, "attempts", req.ID)
		if _, err := runner.Prepare(attemptDir, req.ID, req.Command, req.Files, req.ExpectedOutputs, req.Transport, req.SSHHost, req.RemoteDir, req.WaitIdleCmd); err != nil {
			return err
		}
		out = Job{
			ID:         req.ID,
			State:      StateQueued,
			AttemptDir: attemptDir,
			Command:    req.Command,
			Transport:  req.Transport,
			CreatedAt:  time.Now().UTC().Format(time.RFC3339Nano),
		}
		*jobs = append(*jobs, out)
		return nil
	})
	return out, err
}

// Tick refreshes any running job and starts the next FIFO queued job only if 0 jobs are running.
func (q *Queue) Tick() (StatusReport, error) {
	var rep StatusReport
	err := q.withLock(func(jobs *[]Job) error {
		running := 0
		for i := range *jobs {
			j := &(*jobs)[i]
			if j.State != StateRunning {
				continue
			}
			st, err := runner.Status(j.AttemptDir)
			if err != nil {
				return err
			}
			switch st.State {
			case "RUNNING":
				running++
			case "SUCCEEDED":
				j.State = StateSucceeded
				j.ExitCode = st.ExitCode
				j.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
			case "FAILED", "EXITED_WITHOUT_CODE":
				j.State = StateFailed
				j.ExitCode = st.ExitCode
				j.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
			case "PREPARED":
				j.State = StateFailed
				j.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
			}
		}

		if running == 0 {
			canStart := true
			if q.HostGuard != nil && (q.HostGuard.MinFreeMemMB > 0 || q.HostGuard.MaxRunnableProcs > 0) {
				if !probe.CheckHost(probe.HostConfig{
					MinFreeMemMB:     q.HostGuard.MinFreeMemMB,
					MaxRunnableProcs: q.HostGuard.MaxRunnableProcs,
				}).Passed() {
					canStart = false
				}
			}
			if canStart {
				for i := range *jobs {
					j := &(*jobs)[i]
					if j.State == StateQueued {
						if _, err := runner.Start(j.AttemptDir); err != nil {
							j.State = StateFailed
							j.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
							continue
						}
						j.State = StateRunning
						j.StartedAt = time.Now().UTC().Format(time.RFC3339Nano)
						running = 1
						break
					}
				}
			}
		}
		rep = buildStatus(*jobs)
		return nil
	})
	return rep, err
}

// Drain repeatedly calls Tick until no jobs are queued or running, or timeout expires.
func (q *Queue) Drain(timeout, poll time.Duration) (StatusReport, error) {
	if poll <= 0 {
		poll = 40 * time.Millisecond
	}
	deadline := time.Now().Add(timeout)
	for {
		rep, err := q.Tick()
		if err != nil {
			return rep, err
		}
		if rep.RunningCount == 0 && rep.QueuedCount == 0 {
			return rep, nil
		}
		if timeout > 0 && time.Now().After(deadline) {
			return rep, fmt.Errorf("queue drain timed out (running=%d queued=%d)", rep.RunningCount, rep.QueuedCount)
		}
		time.Sleep(poll)
	}
}

func (q *Queue) Status() (StatusReport, error) {
	lockPath := filepath.Join(q.Dir, "queue.lock")
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return StatusReport{}, err
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_SH); err != nil {
		return StatusReport{}, err
	}
	defer func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN) }()

	var jobs []Job
	b, err := os.ReadFile(q.statePath())
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return StatusReport{}, fmt.Errorf("read queue state: %w", err)
	}
	if err == nil {
		if err := json.Unmarshal(b, &jobs); err != nil {
			return StatusReport{}, fmt.Errorf("corrupt queue state: %w", err)
		}
	}
	return buildStatus(jobs), nil
}

func (q *Queue) Cancel(jobID string) error {
	return q.withLock(func(jobs *[]Job) error {
		for i := range *jobs {
			j := &(*jobs)[i]
			if j.ID != jobID {
				continue
			}
			if j.State == StateRunning {
				return fmt.Errorf("cannot cancel RUNNING job %q (single-writer lock active)", jobID)
			}
			if j.State != StateQueued {
				return fmt.Errorf("job %q is already in terminal state %s", jobID, j.State)
			}
			j.State = StateCanceled
			j.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
			return nil
		}
		return fmt.Errorf("job %q not found", jobID)
	})
}

// Kill stops a queued or running local job and marks it CANCELED, so the next Tick can start another job.
func (q *Queue) Kill(jobID string) error {
	return q.withLock(func(jobs *[]Job) error {
		for i := range *jobs {
			j := &(*jobs)[i]
			if j.ID != jobID {
				continue
			}
			switch j.State {
			case StateRunning:
				if err := runner.Kill(j.AttemptDir); err != nil {
					return fmt.Errorf("kill job %q: %w", jobID, err)
				}
			case StateQueued:
			default:
				return fmt.Errorf("job %q is already in terminal state %s", jobID, j.State)
			}
			j.State = StateCanceled
			j.FinishedAt = time.Now().UTC().Format(time.RFC3339Nano)
			return nil
		}
		return fmt.Errorf("job %q not found", jobID)
	})
}

func buildStatus(jobs []Job) StatusReport {
	rep := StatusReport{Jobs: make([]Job, len(jobs))}
	copy(rep.Jobs, jobs)
	for _, j := range jobs {
		switch j.State {
		case StateRunning:
			rep.RunningCount++
		case StateQueued:
			rep.QueuedCount++
		case StateSucceeded, StateFailed:
			rep.DoneCount++
		case StateCanceled:
			rep.CanceledCount++
		}
	}
	return rep
}
