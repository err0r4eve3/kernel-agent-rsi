package adapter

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ResidentWorker keeps a single persistent JSON-lines worker subprocess alive
// across candidates to eliminate cold-load overhead.
type ResidentWorker struct {
	Cmd         []string
	Timeout     time.Duration
	DeviceIndex int

	mu     sync.Mutex
	proc   *exec.Cmd
	stdin  io.WriteCloser
	reader *bufio.Reader
	disarm func() // disarms the orphan guard of the worker group
	stderr func() []byte
	seq    int64
}

const (
	maxResidentLine = 64 << 20 // one reply line
	maxStaleReplies = 16       // extra lines skipped while looking for the current id
	residentStderr  = 4 << 10  // the end of a traceback, which names the error
	residentWait    = 2 * time.Second
)

type residentRequest struct {
	ID          int64  `json:"id"`
	Action      string `json:"action,omitempty"` // ""|"measure" (default) | "profile"
	SourcePath  string `json:"source_path"`
	Case        int    `json:"case"`
	Cases       []int  `json:"cases,omitempty"`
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
	ID          int64                    `json:"id"`
	OK          bool                     `json:"ok"`
	Result      *MeasureResult           `json:"result,omitempty"`
	Results     map[string]MeasureResult `json:"results,omitempty"`
	ProfileText string                   `json:"profile_text,omitempty"`
	Error       string                   `json:"error,omitempty"`
}

func (w *ResidentWorker) ensureLocked() error {
	if w.proc != nil {
		return nil
	}
	if len(w.Cmd) == 0 {
		return setupf("resident worker Cmd is empty")
	}
	cmd := exec.Command(w.Cmd[0], w.Cmd[1:]...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Env = proc.ChildEnv(false, []string{
		EnvQueryBSeedOffset + "=" + strconv.Itoa(QueryBSeedOffset),
		EnvConfirmSeedOffset + "=" + strconv.Itoa(ConfirmSeedOffset),
		EnvReplaySeedOffset + "=" + strconv.Itoa(ReplaySeedOffset),
	})
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stderr, stderrTail := proc.NewTail(residentStderr)
	cmd.Stderr = stderr
	cmd.WaitDelay = residentWait // a process that left the group can hold stderr open
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return err
	}
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		return startf("resident worker", err)
	}
	w.proc = cmd
	w.stdin = stdin
	w.stderr = stderrTail
	w.reader = bufio.NewReaderSize(stdout, 64*1024)
	w.disarm = proc.GuardGroup(cmd.Process.Pid)
	return nil
}

func (w *ResidentWorker) killLocked() {
	if w.stdin != nil {
		_ = w.stdin.Close()
		w.stdin = nil
	}
	if w.proc != nil && w.proc.Process != nil {
		_ = proc.KillGroup(w.proc.Process.Pid)
		_ = w.proc.Process.Kill()
	}
}

func (w *ResidentWorker) waitLocked() {
	if w.disarm != nil {
		w.disarm()
		w.disarm = nil
	}
	if w.proc != nil {
		_ = w.proc.Wait()
		w.proc = nil
	}
	w.reader = nil
}

func (w *ResidentWorker) resetLocked() {
	w.killLocked()
	w.waitLocked()
}

// Close shuts down the resident worker process group cleanly.
func (w *ResidentWorker) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.resetLocked()
	return nil
}

// PGID returns the active resident worker process-group ID, or 0 when not running.
func (w *ResidentWorker) PGID() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.pgidLocked()
}

func (w *ResidentWorker) pgidLocked() int {
	if w.proc != nil && w.proc.Process != nil {
		return w.proc.Process.Pid
	}
	return 0
}

func (w *ResidentWorker) startResidentEnvLocked(backend string, dev int) (Monitor, map[string]any, error) {
	b := backend
	if b == "" {
		b = "noop"
	}
	if b == "noop" {
		return nil, nil, nil
	}
	if err := w.ensureLocked(); err != nil {
		return nil, nil, err
	}
	mon, err := GetMonitorExcludingPGID(b, dev, w.pgidLocked())
	if err != nil {
		return nil, nil, err
	}
	envProto := MakeEnvironmentProtocol(b)
	RecordEnvironmentTelemetry(envProto, mon, "before")
	return mon, envProto, nil
}

// Measure sends one T1/T2 request to the persistent worker, restarting on crash or timeout.
// It acquires the per-device GPU lock BEFORE w.mu to keep lock ordering consistent with funnel.RunScreen.
func (w *ResidentWorker) Measure(req MeasureRequest) (MeasureResult, error) {
	ctx := req.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	dev := req.DeviceIndex
	if dev == 0 && w.DeviceIndex != 0 {
		dev = w.DeviceIndex
	}
	ctx, unlock, err := LockDevice(ctx, dev)
	if err != nil {
		return MeasureResult{}, err
	}
	defer unlock()

	w.mu.Lock()
	defer w.mu.Unlock()

	mon, envProto, err := w.startResidentEnvLocked(req.Monitor, dev)
	if err != nil {
		return MeasureResult{}, err
	}
	_, cacheDir := residentCache(req.CacheRoot, req.SourcePath)
	resp, err := w.exchangeLocked(ctx, req.Timeout, residentRequest{
		SourcePath:  req.SourcePath,
		Case:        req.Case,
		Mode:        req.Mode,
		Seed:        req.Seed,
		Samples:     req.Samples,
		TimingMode:  req.TimingMode,
		FlushBytes:  req.FlushBytes,
		Monitor:     req.Monitor,
		DeviceIndex: dev,
		CacheDir:    cacheDir,
	})
	if err != nil {
		return MeasureResult{}, err
	}
	if mon != nil && envProto != nil {
		RecordEnvironmentTelemetry(envProto, mon, "after")
	}
	if !resp.OK || resp.Result == nil {
		if classifyCheckErrorStage(resp.Error) == infraStage {
			return MeasureResult{}, infraf("resident worker OOM: %s", resp.Error)
		}
		return MeasureResult{}, fmt.Errorf("resident worker error: %s", resp.Error)
	}
	if err := replyFault(resp.Result.ErrorStage, resp.Result.CheckStderr); err != nil {
		return MeasureResult{}, err
	}
	res := *resp.Result
	applyMeasureExtras(&res, nil)
	if envProto != nil {
		res.EnvironmentProtocol = envProto
	}
	return res, nil
}

// MeasureMulti sends a single batched multi-case T1/T2 request to the persistent worker.
// Callers fall back to per-case Measure if the worker does not support batched replies.
// It acquires the per-device GPU lock BEFORE w.mu to keep lock ordering consistent with funnel.RunScreen.
func (w *ResidentWorker) MeasureMulti(req MultiMeasureRequest) (map[int]MeasureResult, error) {
	ctx := req.Ctx
	if ctx == nil {
		ctx = context.Background()
	}
	dev := req.DeviceIndex
	if dev == 0 && w.DeviceIndex != 0 {
		dev = w.DeviceIndex
	}
	ctx, unlock, err := LockDevice(ctx, dev)
	if err != nil {
		return nil, err
	}
	defer unlock()

	w.mu.Lock()
	defer w.mu.Unlock()

	if len(req.Cases) == 0 {
		return nil, fmt.Errorf("resident worker MeasureMulti: empty cases")
	}
	mon, envProto, err := w.startResidentEnvLocked(req.Monitor, dev)
	if err != nil {
		return nil, err
	}
	sha, cacheDir := residentCache(req.CacheRoot, req.SourcePath)
	resp, err := w.exchangeLocked(ctx, req.Timeout, residentRequest{
		SourcePath:  req.SourcePath,
		Cases:       req.Cases,
		Mode:        req.Mode,
		Seed:        req.Seed,
		Samples:     req.Samples,
		TimingMode:  req.TimingMode,
		FlushBytes:  req.FlushBytes,
		Monitor:     req.Monitor,
		DeviceIndex: dev,
		CacheDir:    cacheDir,
	})
	if err != nil {
		return nil, err
	}
	if mon != nil && envProto != nil {
		RecordEnvironmentTelemetry(envProto, mon, "after")
	}
	if !resp.OK || len(resp.Results) == 0 {
		if classifyCheckErrorStage(resp.Error) == infraStage {
			return nil, infraf("resident worker multi-case OOM: %s", resp.Error)
		}
		return nil, fmt.Errorf("resident worker multi-case unsupported or failed: %s", resp.Error)
	}
	out := make(map[int]MeasureResult, len(resp.Results))
	for k, v := range resp.Results {
		cid, cerr := strconv.Atoi(k)
		if cerr != nil {
			continue
		}
		if err := replyFault(v.ErrorStage, v.CheckStderr); err != nil {
			return nil, err
		}
		if v.SourceSHA256 == "" {
			v.SourceSHA256 = sha
		}
		if v.CacheDir == "" {
			v.CacheDir = cacheDir
		}
		if envProto != nil {
			v.EnvironmentProtocol = envProto
		}
		applyMeasureExtras(&v, nil)
		out[cid] = v
	}
	return out, nil
}

// Profile runs multi-case profiling inside the persistent worker when supported.
// It acquires the per-device GPU lock BEFORE w.mu to keep lock ordering consistent with funnel.RunScreen.
func (w *ResidentWorker) Profile(ctx context.Context, sourcePath string, cases []int, seed int, cacheRoot string) (string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, unlock, err := LockDevice(ctx, w.DeviceIndex)
	if err != nil {
		return "", err
	}
	defer unlock()

	w.mu.Lock()
	defer w.mu.Unlock()

	_, cacheDir := residentCache(cacheRoot, sourcePath)
	resp, err := w.exchangeLocked(ctx, 120*time.Second, residentRequest{
		Action:     "profile",
		SourcePath: sourcePath,
		Cases:      cases,
		Seed:       seed,
		CacheDir:   cacheDir,
	})
	if err != nil {
		return "", err
	}
	if !resp.OK || resp.ProfileText == "" {
		return "", fmt.Errorf("resident worker profile unsupported or failed: %s", resp.Error)
	}
	return resp.ProfileText, nil
}

func residentCache(cacheRoot, source string) (sha, cacheDir string) {
	sha, err := SHA256File(source)
	if err != nil {
		return "", ""
	}
	return sha, (&Runner{}).cacheDirFor(cacheRoot, sha)
}

func isResidentPipeClosedErr(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, syscall.EPIPE) {
		return true
	}
	low := strings.ToLower(err.Error())
	return strings.Contains(low, "eof") ||
		strings.Contains(low, "broken pipe") ||
		strings.Contains(low, "file already closed")
}

// exchangeLocked sends one request and waits for the reply carrying its id. Any protocol
// error, timeout or cancellation kills the worker so that no later request reads old data.
// If an already-warm worker exited while idle between turns, it respawns once transparently.
func (w *ResidentWorker) exchangeLocked(ctx context.Context, reqTimeout time.Duration, wire residentRequest) (residentResponse, error) {
	var none residentResponse
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return none, err
	}

	timeout := w.Timeout
	if timeout <= 0 {
		timeout = reqTimeout
	}
	if timeout <= 0 {
		timeout = 60 * time.Second
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	for attempt := 0; attempt < 2; attempt++ {
		if err := ctx.Err(); err != nil {
			return none, err
		}
		wasRunning := w.proc != nil
		if err := w.ensureLocked(); err != nil {
			return none, err
		}
		w.seq++
		wire.ID = w.seq
		b, err := json.Marshal(wire)
		if err != nil {
			return none, err
		}
		line := append(b, '\n')

		stdin := w.stdin
		writeCh := make(chan error, 1)
		go func() {
			_, werr := stdin.Write(line)
			writeCh <- werr
		}()
		select {
		case werr := <-writeCh:
			if werr != nil {
				w.resetLocked()
				if attempt == 0 && wasRunning {
					continue
				}
				return none, w.failedLocked(fmt.Errorf("resident worker write failed: %w", werr))
			}
		case <-ctx.Done():
			w.killLocked()
			<-writeCh
			w.waitLocked()
			return none, fmt.Errorf("resident worker canceled: %w", ctx.Err())
		case <-timer.C:
			w.killLocked()
			<-writeCh
			w.waitLocked()
			return none, w.failedLocked(fmt.Errorf("resident worker timed out after %v", timeout))
		}

		type readRes struct {
			resp residentResponse
			err  error
		}
		ch := make(chan readRes, 1)
		r := w.reader
		id := wire.ID
		go func() {
			resp, rerr := readReply(r, id)
			ch <- readRes{resp, rerr}
		}()

		select {
		case rr := <-ch:
			if rr.err != nil {
				w.resetLocked()
				if attempt == 0 && wasRunning && isResidentPipeClosedErr(rr.err) {
					continue
				}
				return none, w.failedLocked(rr.err)
			}
			return rr.resp, nil
		case <-ctx.Done():
			// Kill first and wait for the StdoutPipe reader goroutine before calling cmd.Wait().
			w.killLocked()
			<-ch
			w.waitLocked()
			return none, fmt.Errorf("resident worker canceled: %w", ctx.Err())
		case <-timer.C:
			w.killLocked()
			<-ch
			w.waitLocked()
			return none, w.failedLocked(fmt.Errorf("resident worker timed out after %v", timeout))
		}
	}
	return none, errors.New("resident worker exchange failed after respawn")
}

// failedLocked adds what the worker wrote to stderr. Call it after the worker was waited for.
func (w *ResidentWorker) failedLocked(err error) error {
	if text := strings.TrimSpace(verify.ClipTail(string(w.stderr()), residentStderr)); text != "" {
		return fmt.Errorf("%w; worker stderr: %s", err, text)
	}
	return err
}

// readReply skips replies to older requests. A reply without an id (0) is accepted for
// workers that do not echo it.
func readReply(r *bufio.Reader, id int64) (residentResponse, error) {
	for range maxStaleReplies + 1 {
		line, err := readLine(r, maxResidentLine)
		if err != nil {
			return residentResponse{}, fmt.Errorf("resident worker read failed: %w", err)
		}
		var resp residentResponse
		if err := json.Unmarshal(line, &resp); err != nil {
			return residentResponse{}, fmt.Errorf("resident worker invalid JSON: %w", err)
		}
		switch {
		case resp.ID == 0 || resp.ID == id:
			return resp, nil
		case resp.ID > id:
			return residentResponse{}, fmt.Errorf("resident worker replied to unknown id %d (want %d)", resp.ID, id)
		}
	}
	return residentResponse{}, fmt.Errorf("resident worker sent too many stale replies before id %d", id)
}

func readLine(r *bufio.Reader, limit int) ([]byte, error) {
	var line []byte
	for {
		part, err := r.ReadSlice('\n')
		line = append(line, part...)
		if len(line) > limit {
			return nil, fmt.Errorf("line exceeds %d bytes", limit)
		}
		if !errors.Is(err, bufio.ErrBufferFull) {
			return line, err
		}
	}
}
