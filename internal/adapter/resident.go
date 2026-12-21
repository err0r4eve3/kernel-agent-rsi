package adapter

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os/exec"
	"path/filepath"
	"sync"
	"syscall"
	"time"
)

// ResidentWorker keeps a single persistent JSON-lines worker subprocess alive
// for T1 fast screening ONLY (eliminating cold-load overhead across candidates).
// T2 final qualification always uses fresh process-isolated Runner invocations.
type ResidentWorker struct {
	Cmd     []string
	Timeout time.Duration

	mu     sync.Mutex
	proc   *exec.Cmd
	stdin  io.WriteCloser
	reader *bufio.Reader
	seq    int64
}

type residentRequest struct {
	ID          int64  `json:"id"`
	SourcePath  string `json:"source_path"`
	Case        int    `json:"case"`
	Mode        string `json:"mode"`
	Seed        int    `json:"seed"`
	Samples     int    `json:"samples"`
	TimingMode  string `json:"timing_mode"`
	FlushBytes  int64  `json:"flush_bytes"`
	Monitor     string `json:"monitor"`
	DeviceIndex int    `json:"device_index"`
	CacheDir    string `json:"cache_dir,omitempty"`
}

type residentResponse struct {
	ID     int64          `json:"id"`
	OK     bool           `json:"ok"`
	Result *MeasureResult `json:"result,omitempty"`
	Error  string         `json:"error,omitempty"`
}

func (w *ResidentWorker) ensureLocked() error {
	if w.proc != nil {
		return nil
	}
	if len(w.Cmd) == 0 {
		return fmt.Errorf("resident worker Cmd is empty")
	}
	cmd := exec.Command(w.Cmd[0], w.Cmd[1:]...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return err
	}
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		return err
	}
	w.proc = cmd
	w.stdin = stdin
	w.reader = bufio.NewReaderSize(stdout, 64*1024)
	return nil
}

func (w *ResidentWorker) resetLocked() {
	if w.stdin != nil {
		_ = w.stdin.Close()
		w.stdin = nil
	}
	if w.proc != nil {
		if w.proc.Process != nil {
			_ = syscall.Kill(-w.proc.Process.Pid, syscall.SIGKILL)
			_ = w.proc.Process.Kill()
		}
		_ = w.proc.Wait()
		w.proc = nil
	}
	w.reader = nil
}

// Close shuts down the resident worker process group cleanly.
func (w *ResidentWorker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.resetLocked()
	return nil
}

// Measure sends one T1 fast-screen request to the persistent worker, restarting on crash or timeout.
func (w *ResidentWorker) Measure(req MeasureRequest) (MeasureResult, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	if err := w.ensureLocked(); err != nil {
		return MeasureResult{}, err
	}
	w.seq++
	cacheDir := ""
	if req.CacheRoot != "" {
		if sha, serr := SHA256File(req.SourcePath); serr == nil && len(sha) >= 16 {
			cacheDir = filepath.Join(req.CacheRoot, "cache-"+sha[:16])
		}
	}
	wire := residentRequest{
		ID:          w.seq,
		SourcePath:  req.SourcePath,
		Case:        req.Case,
		Mode:        req.Mode,
		Seed:        req.Seed,
		Samples:     req.Samples,
		TimingMode:  req.TimingMode,
		FlushBytes:  req.FlushBytes,
		Monitor:     req.Monitor,
		DeviceIndex: req.DeviceIndex,
		CacheDir:    cacheDir,
	}
	b, err := json.Marshal(wire)
	if err != nil {
		return MeasureResult{}, err
	}
	if _, err := w.stdin.Write(append(b, '\n')); err != nil {
		w.resetLocked()
		return MeasureResult{}, fmt.Errorf("resident worker write failed: %w", err)
	}

	timeout := w.Timeout
	if timeout <= 0 {
		timeout = req.Timeout
	}
	if timeout <= 0 {
		timeout = 60 * time.Second
	}

	type readRes struct {
		line []byte
		err  error
	}
	ch := make(chan readRes, 1)
	r := w.reader
	go func() {
		line, rerr := r.ReadBytes('\n')
		ch <- readRes{line: line, err: rerr}
	}()

	select {
	case rr := <-ch:
		if rr.err != nil {
			w.resetLocked()
			return MeasureResult{}, fmt.Errorf("resident worker read failed: %w", rr.err)
		}
		var resp residentResponse
		if err := json.Unmarshal(rr.line, &resp); err != nil {
			w.resetLocked()
			return MeasureResult{}, fmt.Errorf("resident worker invalid JSON: %w", err)
		}
		if !resp.OK || resp.Result == nil {
			return MeasureResult{}, fmt.Errorf("resident worker error: %s", resp.Error)
		}
		return *resp.Result, nil
	case <-time.After(timeout):
		w.resetLocked()
		return MeasureResult{}, fmt.Errorf("resident worker timed out after %v", timeout)
	}
}
