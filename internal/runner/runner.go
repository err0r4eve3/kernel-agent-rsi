package runner

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

const (
	RunSpecSchema          = "kernel-agent-rsi-run/v1"
	DefaultRemoteOpTimeout = 60 * time.Second
	RemoteOpTimeoutEnv     = "KARSI_REMOTE_OP_TIMEOUT"
)

func effectiveRemoteOpTimeout() time.Duration {
	if raw := strings.TrimSpace(os.Getenv(RemoteOpTimeoutEnv)); raw != "" {
		if d, err := time.ParseDuration(raw); err == nil && d > 0 {
			return d
		}
	}
	return DefaultRemoteOpTimeout
}

func sshKeepaliveOpts() []string {
	return []string{
		"-o", "BatchMode=yes",
		"-o", "ConnectTimeout=15",
		"-o", "ServerAliveInterval=15",
		"-o", "ServerAliveCountMax=3",
	}
}

type Spec struct {
	Schema          string   `json:"schema"`
	JobID           string   `json:"job_id"`
	Transport       string   `json:"transport"` // local | ssh
	Command         []string `json:"command"`
	Files           []string `json:"files"`
	ExpectedOutputs []string `json:"expected_outputs"`
	SSHHost         string   `json:"ssh_host,omitempty"`
	RemoteDir       string   `json:"remote_dir,omitempty"`
	WaitIdleCmd     string   `json:"wait_idle_cmd,omitempty"`
}

type Manifest struct {
	Schema string            `json:"schema"`
	JobID  string            `json:"job_id"`
	Files  map[string]string `json:"files"`
}

type StatusResult struct {
	State    string `json:"state"` // PREPARED | RUNNING | SUCCEEDED | FAILED | EXITED_WITHOUT_CODE
	PID      int    `json:"pid,omitempty"`
	ExitCode *int   `json:"exit_code,omitempty"`
}

type CollectSummary struct {
	Schema       string            `json:"schema"`
	JobID        string            `json:"job_id"`
	State        string            `json:"state"`
	ExitCode     *int              `json:"exit_code,omitempty"`
	OutputHashes map[string]string `json:"output_hashes"`
	InputIssues  []string          `json:"input_issues"`
	Verified     bool              `json:"verified"`
}

func sha256File(path string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

func safeRel(name string) (string, error) {
	if name == "" || filepath.IsAbs(name) {
		return "", fmt.Errorf("expected relative path, got %q", name)
	}
	clean := filepath.Clean(name)
	if clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("path escapes sandbox: %q", name)
	}
	return filepath.ToSlash(clean), nil
}

func copyFile(src, dst string) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		_ = out.Close()
		return err
	}
	return out.Close()
}

func Prepare(attemptDir, jobID string, command []string, files map[string]string, expectedOutputs []string, transport, sshHost, remoteDir, waitIdleCmd string) (Spec, error) {
	if transport == "" {
		transport = "local"
	}
	if transport != "local" && transport != "ssh" {
		return Spec{}, fmt.Errorf("unsupported transport %q", transport)
	}
	if transport == "ssh" && (sshHost == "" || remoteDir == "") {
		return Spec{}, errors.New("ssh transport requires ssh_host and remote_dir")
	}
	if len(command) == 0 {
		return Spec{}, errors.New("command must be nonempty")
	}

	inputsDir := filepath.Join(attemptDir, "inputs")
	if err := os.MkdirAll(inputsDir, 0o755); err != nil {
		return Spec{}, err
	}
	manifestFiles := make(map[string]string, len(files))
	var fileList []string
	for relRaw, srcPath := range files {
		rel, err := safeRel(relRaw)
		if err != nil {
			return Spec{}, err
		}
		dst := filepath.Join(inputsDir, rel)
		if err := copyFile(srcPath, dst); err != nil {
			return Spec{}, err
		}
		h, err := sha256File(dst)
		if err != nil {
			return Spec{}, err
		}
		manifestFiles[rel] = h
		fileList = append(fileList, rel)
	}
	var outputs []string
	for _, raw := range expectedOutputs {
		rel, err := safeRel(raw)
		if err != nil {
			return Spec{}, err
		}
		outputs = append(outputs, rel)
	}

	spec := Spec{
		Schema:          RunSpecSchema,
		JobID:           jobID,
		Transport:       transport,
		Command:         command,
		Files:           fileList,
		ExpectedOutputs: outputs,
		SSHHost:         sshHost,
		RemoteDir:       remoteDir,
		WaitIdleCmd:     waitIdleCmd,
	}
	manifest := Manifest{
		Schema: "kernel-agent-rsi-manifest/v1",
		JobID:  jobID,
		Files:  manifestFiles,
	}
	sb, _ := json.MarshalIndent(spec, "", "  ")
	mb, _ := json.MarshalIndent(manifest, "", "  ")
	if err := os.WriteFile(filepath.Join(attemptDir, "run-spec.json"), append(sb, '\n'), 0o644); err != nil {
		return Spec{}, err
	}
	if err := os.WriteFile(filepath.Join(attemptDir, "source-manifest.json"), append(mb, '\n'), 0o644); err != nil {
		return Spec{}, err
	}
	return spec, nil
}

func loadSpec(attemptDir string) (Spec, error) {
	b, err := os.ReadFile(filepath.Join(attemptDir, "run-spec.json"))
	if err != nil {
		return Spec{}, err
	}
	var spec Spec
	if err := json.Unmarshal(b, &spec); err != nil {
		return Spec{}, err
	}
	if spec.Schema != RunSpecSchema {
		return Spec{}, fmt.Errorf("invalid run-spec schema %q", spec.Schema)
	}
	return spec, nil
}

// JobPassthroughEnv lists (comma separated) credential variables that local jobs receive. It reaches
// one level only: an optimize job gets its LLM key but still hides it from the kernels it evaluates.
const JobPassthroughEnv = "KARSI_JOB_ENV_PASSTHROUGH"

// jobEnv returns the environment of a local job and the names of the variables left out of it.
func jobEnv() (env, withheld []string) {
	allowed := proc.NameList(os.Getenv(JobPassthroughEnv))
	var extra []string
	for _, kv := range proc.WithheldEnv() {
		name, _, _ := strings.Cut(kv, "=")
		if allowed[name] {
			extra = append(extra, kv)
		} else {
			withheld = append(withheld, name)
		}
	}
	slices.Sort(withheld)
	return proc.ChildEnv(false, extra), withheld
}

func Start(attemptDir string) (StatusResult, error) {
	abs, err := filepath.Abs(attemptDir)
	if err != nil {
		return StatusResult{}, err
	}
	spec, err := loadSpec(abs)
	if err != nil {
		return StatusResult{}, err
	}
	if spec.Transport == "local" {
		if _, err := os.Stat(filepath.Join(abs, "exit_code")); err == nil {
			return StatusResult{}, errors.New("attempt already completed")
		}
		pidPath := filepath.Join(abs, "job.pid")
		if b, err := os.ReadFile(pidPath); err == nil {
			if pid, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil && proc.PIDAlive(pid) {
				return StatusResult{}, errors.New("attempt already running")
			}
		}
		workDir := filepath.Join(abs, "work")
		if err := os.MkdirAll(workDir, 0o755); err != nil {
			return StatusResult{}, err
		}
		for _, rel := range spec.Files {
			if err := copyFile(filepath.Join(abs, "inputs", rel), filepath.Join(workDir, rel)); err != nil {
				return StatusResult{}, err
			}
		}
		quoted := make([]string, len(spec.Command))
		for i, a := range spec.Command {
			quoted[i] = proc.ShellQuote(a)
		}
		exitPath := filepath.Join(abs, "exit_code")
		exitTmp := exitPath + ".tmp"
		logPath := filepath.Join(abs, "job.log")
		inner := strings.Join(quoted, " ") + "; echo $? > " + proc.ShellQuote(exitTmp) + " && mv " + proc.ShellQuote(exitTmp) + " " + proc.ShellQuote(exitPath)
		cmd := exec.Command("/bin/sh", "-c", inner)
		cmd.Dir = workDir
		env, withheld := jobEnv()
		cmd.Env = env
		cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
		logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			return StatusResult{}, err
		}
		if len(withheld) > 0 {
			fmt.Fprintf(logFile, "karsi: credential variables not passed to this job: %s (list the names it needs in %s)\n", strings.Join(withheld, ", "), JobPassthroughEnv)
		}
		cmd.Stdout = logFile
		cmd.Stderr = logFile
		if err := cmd.Start(); err != nil {
			_ = logFile.Close()
			return StatusResult{}, err
		}
		_ = logFile.Close()
		pid := cmd.Process.Pid
		// The probe compares job.cmd with the process, so a reused PID does not look like this job.
		if len(spec.Command) > 0 {
			err = os.WriteFile(filepath.Join(abs, "job.cmd"), []byte(filepath.Base(spec.Command[0])+"\n"), 0o644)
		}
		if err == nil {
			err = os.WriteFile(pidPath, []byte(strconv.Itoa(pid)+"\n"), 0o644)
		}
		if err != nil {
			_ = proc.KillGroup(pid)
			_ = cmd.Wait()
			return StatusResult{}, err
		}
		// Reap the child: a killed job left as a zombie would still look alive to Status.
		go func() { _ = cmd.Wait() }()
		return StatusResult{State: "RUNNING", PID: pid}, nil
	}

	// SSH transport
	if err := validateRemoteDir(spec.RemoteDir); err != nil {
		return StatusResult{}, err
	}
	startedMarker := filepath.Join(abs, "remote.started")
	if _, err := os.Stat(startedMarker); err == nil {
		if st, serr := Status(abs); serr == nil && st.State == "RUNNING" {
			return StatusResult{}, errors.New("attempt already running")
		}
		return StatusResult{}, errors.New("attempt already completed")
	}
	stalePaths := []string{
		proc.ShellQuote(spec.RemoteDir + "/exit_code"),
		proc.ShellQuote(spec.RemoteDir + "/exit_code.tmp"),
		proc.ShellQuote(spec.RemoteDir + "/job.pid"),
		proc.ShellQuote(spec.RemoteDir + "/job.pid.tmp"),
		proc.ShellQuote(spec.RemoteDir + "/job.log"),
	}
	for _, rel := range spec.ExpectedOutputs {
		stalePaths = append(stalePaths, proc.ShellQuote(strings.TrimRight(spec.RemoteDir, "/")+"/"+rel))
	}
	prepCmd := fmt.Sprintf(
		"mkdir -p %s && if [ -f %s ] && kill -0 \"$(cat %s)\" 2>/dev/null; then exit 21; fi && rm -f %s",
		proc.ShellQuote(spec.RemoteDir),
		proc.ShellQuote(spec.RemoteDir+"/job.pid"),
		proc.ShellQuote(spec.RemoteDir+"/job.pid"),
		strings.Join(stalePaths, " "),
	)
	opTimeout := effectiveRemoteOpTimeout()
	prepRes, prepErr := proc.RunIsolated(context.Background(), proc.RunOptions{
		Command:        []string{"ssh", "--", spec.SSHHost, prepCmd},
		Env:            nil,
		Timeout:        opTimeout,
		InheritSecrets: true,
	})
	if prepRes.ExitCode == 21 {
		return StatusResult{}, errors.New("attempt already running")
	}
	if prepErr != nil {
		return StatusResult{}, prepErr
	}
	if prepRes.ExitCode != 0 {
		return StatusResult{}, fmt.Errorf("ssh prepare %s failed (exit %d): %s", spec.SSHHost, prepRes.ExitCode, strings.TrimSpace(string(prepRes.Stderr)))
	}
	if err := copyDirToRemote(spec.SSHHost, filepath.Join(abs, "inputs"), spec.RemoteDir); err != nil {
		return StatusResult{}, err
	}
	quoted := make([]string, len(spec.Command))
	for i, a := range spec.Command {
		quoted[i] = proc.ShellQuote(a)
	}
	prefix := ""
	if spec.WaitIdleCmd != "" {
		prefix = spec.WaitIdleCmd + " && "
	}
	inner := prefix + strings.Join(quoted, " ") + "; echo $? > exit_code.tmp && mv exit_code.tmp exit_code"
	remote := fmt.Sprintf(
		"cd %s || exit 1; nohup sh -c %s > job.log 2>&1 < /dev/null & pid=$!; printf '%%s\\n' \"$pid\" > job.pid.tmp && mv job.pid.tmp job.pid && [ -s job.pid ] && (kill -0 \"$pid\" 2>/dev/null || [ -f exit_code ])",
		proc.ShellQuote(spec.RemoteDir),
		proc.ShellQuote(inner),
	)
	launchCtx, cancelLaunch := context.WithTimeout(context.Background(), opTimeout)
	defer cancelLaunch()
	launchCmd := exec.CommandContext(launchCtx, "ssh", "--", spec.SSHHost, remote)
	launchCmd.WaitDelay = 500 * time.Millisecond
	if err := launchCmd.Run(); err != nil {
		return StatusResult{}, err
	}
	if err := proc.WriteFileAtomic(startedMarker, []byte(spec.JobID+"\n"), 0o644); err != nil {
		return StatusResult{}, err
	}
	return StatusResult{State: "RUNNING"}, nil
}

func Status(attemptDir string) (StatusResult, error) {
	abs, err := filepath.Abs(attemptDir)
	if err != nil {
		return StatusResult{}, err
	}
	spec, err := loadSpec(abs)
	if err != nil {
		return StatusResult{}, err
	}
	cfg := probe.LivenessConfig{
		Transport: "ssh",
		SSHHost:   spec.SSHHost,
		RemoteDir: spec.RemoteDir,
	}
	if spec.Transport == "local" {
		cfg = probe.LivenessConfig{
			Transport:     "local",
			LocalDir:      abs,
			HeartbeatPath: filepath.Join(abs, "job.heartbeat"),
		}
	}
	lp := probe.LivenessProbe{Config: cfg}
	st, err := lp.Inspect(context.Background())
	if err != nil {
		return StatusResult{}, err
	}
	return StatusResult{State: st.State, PID: st.PID, ExitCode: st.ExitCode}, nil
}

// Kill terminates a running local attempt's entire process group cleanly.
func Kill(attemptDir string) error {
	abs, err := filepath.Abs(attemptDir)
	if err != nil {
		return err
	}
	spec, err := loadSpec(abs)
	if err != nil {
		return err
	}
	if spec.Transport != "local" {
		return errors.New("Kill is currently supported only for local transport")
	}
	if _, err := os.Stat(filepath.Join(abs, "exit_code")); err == nil {
		return nil
	}
	st, err := Status(abs)
	if err != nil {
		return err
	}
	if st.State != "RUNNING" {
		return nil
	}
	b, err := os.ReadFile(filepath.Join(abs, "job.pid"))
	if err != nil {
		return err
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 0 {
		return fmt.Errorf("invalid pid file: %q", string(b))
	}
	if _, err := os.Stat(filepath.Join(abs, "exit_code")); err == nil {
		return nil
	}
	if err := syscall.Kill(-pid, 0); err == nil {
		return proc.KillGroup(pid)
	} else if !errors.Is(err, syscall.ESRCH) {
		return err
	}
	// Fallback to single PID if process group does not exist.
	if err2 := syscall.Kill(pid, syscall.SIGKILL); err2 != nil && !errors.Is(err2, syscall.ESRCH) {
		return err2
	}
	return nil
}

func Collect(attemptDir, destDir string) (CollectSummary, error) {
	abs, err := filepath.Abs(attemptDir)
	if err != nil {
		return CollectSummary{}, err
	}
	spec, err := loadSpec(abs)
	if err != nil {
		return CollectSummary{}, err
	}
	st, err := Status(abs)
	if err != nil {
		return CollectSummary{}, err
	}
	if st.State != "SUCCEEDED" && st.State != "FAILED" {
		return CollectSummary{}, fmt.Errorf("cannot collect non-terminal attempt in state %s", st.State)
	}
	if err := os.MkdirAll(destDir, 0o755); err != nil {
		return CollectSummary{}, err
	}
	if spec.Transport == "local" {
		workDir := filepath.Join(abs, "work")
		for _, rel := range spec.ExpectedOutputs {
			if err := copyFile(filepath.Join(workDir, rel), filepath.Join(destDir, rel)); err != nil {
				return CollectSummary{}, err
			}
		}
		logPath := filepath.Join(abs, "job.log")
		if _, err := os.Stat(logPath); err == nil {
			if err := copyFile(logPath, filepath.Join(destDir, "job.log")); err != nil {
				return CollectSummary{}, err
			}
		}
	} else {
		if err := validateRemoteDir(spec.RemoteDir); err != nil {
			return CollectSummary{}, err
		}
		for _, rel := range append(spec.ExpectedOutputs, "job.log") {
			dst := filepath.Join(destDir, rel)
			_ = os.MkdirAll(filepath.Dir(dst), 0o755)
			scpCmd := append([]string{"scp"}, sshKeepaliveOpts()...)
			scpCmd = append(scpCmd, "--", spec.SSHHost+":"+strings.TrimRight(spec.RemoteDir, "/")+"/"+rel, dst)
			res, err := proc.RunIsolated(context.Background(), proc.RunOptions{
				Command:        scpCmd,
				Env:            nil,
				Timeout:        0,
				InheritSecrets: true,
			})
			if err != nil {
				return CollectSummary{}, err
			}
			if res.ExitCode != 0 {
				return CollectSummary{}, fmt.Errorf("scp %s failed (exit %d): %s", rel, res.ExitCode, strings.TrimSpace(string(res.Stderr)))
			}
		}
	}

	var manifest Manifest
	mb, err := os.ReadFile(filepath.Join(abs, "source-manifest.json"))
	if err != nil {
		return CollectSummary{}, err
	}
	if err := json.Unmarshal(mb, &manifest); err != nil {
		return CollectSummary{}, err
	}
	var issues []string
	for rel, expected := range manifest.Files {
		actual, err := sha256File(filepath.Join(abs, "inputs", rel))
		if err != nil || actual != expected {
			issues = append(issues, "frozen input mutated: "+rel)
		}
	}
	hashes := make(map[string]string, len(spec.ExpectedOutputs))
	for _, rel := range spec.ExpectedOutputs {
		h, err := sha256File(filepath.Join(destDir, rel))
		if err != nil {
			return CollectSummary{}, err
		}
		hashes[rel] = h
	}
	summary := CollectSummary{
		Schema:       "kernel-agent-rsi-collect/v1",
		JobID:        spec.JobID,
		State:        st.State,
		ExitCode:     st.ExitCode,
		OutputHashes: hashes,
		InputIssues:  issues,
		Verified:     st.State == "SUCCEEDED" && len(issues) == 0,
	}
	sb, err := json.MarshalIndent(summary, "", "  ")
	if err != nil {
		return CollectSummary{}, err
	}
	if err := os.WriteFile(filepath.Join(destDir, "collect-summary.json"), append(sb, '\n'), 0o644); err != nil {
		return CollectSummary{}, err
	}
	return summary, nil
}

func validateRemoteDir(dir string) error {
	if strings.TrimSpace(dir) == "" {
		return errors.New("remote_dir must not be empty")
	}
	for _, r := range dir {
		if r < 0x20 || r == 0x7f {
			return fmt.Errorf("remote_dir contains control character %q", r)
		}
	}
	return nil
}

// copyDirToRemote copies localDir contents into remoteDir without single-quoting the scp destination
// (OpenSSH >= 9.0 SFTP-mode scp treats quotes literally). File transfers use SSH ServerAliveInterval /
// ServerAliveCountMax keepalives (and an idle-progress watchdog on tar-over-ssh) rather than a fixed
// wall-clock cap so multi-hundred-MB inputs never fail after 60s while dead links still disconnect.
func copyDirToRemote(host, localDir, remoteDir string) error {
	if strings.ContainsAny(remoteDir, " \t'\"\\") {
		tarOut, tarWriter, err := os.Pipe()
		if err != nil {
			return err
		}
		sshIn, sshWriter, err := os.Pipe()
		if err != nil {
			_ = tarOut.Close()
			_ = tarWriter.Close()
			return err
		}
		tarCmd := exec.Command("tar", "-C", localDir, "-cf", "-", ".")
		sshArgs := append(sshKeepaliveOpts(), "--", host, "tar -C "+proc.ShellQuote(remoteDir)+" -xf -")
		sshCmd := exec.Command("ssh", sshArgs...)
		tarCmd.Stdout = tarWriter
		sshCmd.Stdin = sshIn
		if err := sshCmd.Start(); err != nil {
			_ = tarOut.Close()
			_ = tarWriter.Close()
			_ = sshIn.Close()
			_ = sshWriter.Close()
			return err
		}
		_ = sshIn.Close()
		startErr := tarCmd.Start()
		_ = tarWriter.Close()
		if startErr != nil {
			_ = tarOut.Close()
			_ = sshWriter.Close()
			_ = sshCmd.Process.Kill()
			_ = sshCmd.Wait()
			return startErr
		}
		idleLimit := effectiveRemoteOpTimeout()
		var lastProgressNano atomic.Int64
		lastProgressNano.Store(time.Now().UnixNano())
		doneCh := make(chan struct{})
		defer close(doneCh)
		go func() {
			tick := min(idleLimit/4, 250*time.Millisecond)
			if tick <= 0 {
				tick = 10 * time.Millisecond
			}
			ticker := time.NewTicker(tick)
			defer ticker.Stop()
			for {
				select {
				case <-doneCh:
					return
				case <-ticker.C:
					if time.Since(time.Unix(0, lastProgressNano.Load())) > idleLimit {
						_ = tarOut.Close()
						_ = sshWriter.Close()
						if tarCmd.Process != nil {
							_ = tarCmd.Process.Kill()
						}
						if sshCmd.Process != nil {
							_ = sshCmd.Process.Kill()
						}
						return
					}
				}
			}
		}()
		buf := make([]byte, 16*1024)
		var pumpErr error
		for {
			n, rerr := tarOut.Read(buf)
			if n > 0 {
				lastProgressNano.Store(time.Now().UnixNano())
				if _, werr := sshWriter.Write(buf[:n]); werr != nil {
					pumpErr = werr
					break
				}
				lastProgressNano.Store(time.Now().UnixNano())
			}
			if rerr != nil {
				if !errors.Is(rerr, io.EOF) {
					pumpErr = rerr
				}
				break
			}
		}
		_ = tarOut.Close()
		_ = sshWriter.Close()
		lastProgressNano.Store(time.Now().UnixNano())
		tarErr := tarCmd.Wait()
		if tarErr != nil || pumpErr != nil {
			_ = sshCmd.Process.Kill()
		}
		return errors.Join(pumpErr, tarErr, sshCmd.Wait())
	}
	dst := host + ":" + strings.TrimRight(remoteDir, "/") + "/"
	scpCmd := append([]string{"scp"}, sshKeepaliveOpts()...)
	scpCmd = append(scpCmd, "-r", "--", localDir+"/.", dst)
	res, err := proc.RunIsolated(context.Background(), proc.RunOptions{
		Command:        scpCmd,
		Env:            nil,
		Timeout:        0,
		InheritSecrets: true,
	})
	if err != nil {
		return err
	}
	if res.ExitCode != 0 {
		return fmt.Errorf("scp to %s failed (exit %d): %s", dst, res.ExitCode, strings.TrimSpace(string(res.Stderr)))
	}
	return nil
}
