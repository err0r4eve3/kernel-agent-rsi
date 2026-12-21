package runner

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	RunSpecSchema = "kernel-agent-rsi-run/v1"
	ExitDeadline  = 75
)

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
	State    string `json:"state"` // PREPARED | RUNNING | SUCCEEDED | FAILED | EXITED_WITHOUT_CODE | DEADLINE_REACHED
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

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func pidAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(pid, 0)
	return err == nil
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
			if pid, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil && pidAlive(pid) {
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
			quoted[i] = shellQuote(a)
		}
		exitPath := filepath.Join(abs, "exit_code")
		exitTmp := exitPath + ".tmp"
		logPath := filepath.Join(abs, "job.log")
		inner := strings.Join(quoted, " ") + "; echo $? > " + shellQuote(exitTmp) + " && mv " + shellQuote(exitTmp) + " " + shellQuote(exitPath)
		cmd := exec.Command("/bin/sh", "-c", inner)
		cmd.Dir = workDir
		cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
		logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			return StatusResult{}, err
		}
		cmd.Stdout = logFile
		cmd.Stderr = logFile
		if err := cmd.Start(); err != nil {
			_ = logFile.Close()
			return StatusResult{}, err
		}
		_ = logFile.Close()
		pid := cmd.Process.Pid
		if err := os.WriteFile(pidPath, []byte(strconv.Itoa(pid)+"\n"), 0o644); err != nil {
			return StatusResult{}, err
		}
		_ = cmd.Process.Release()
		return StatusResult{State: "RUNNING", PID: pid}, nil
	}

	// SSH transport
	if err := exec.Command("ssh", spec.SSHHost, "mkdir -p "+shellQuote(spec.RemoteDir)).Run(); err != nil {
		return StatusResult{}, err
	}
	if err := exec.Command("scp", "-r", filepath.Join(abs, "inputs")+"/.", spec.SSHHost+":"+spec.RemoteDir+"/").Run(); err != nil {
		return StatusResult{}, err
	}
	quoted := make([]string, len(spec.Command))
	for i, a := range spec.Command {
		quoted[i] = shellQuote(a)
	}
	prefix := ""
	if spec.WaitIdleCmd != "" {
		prefix = spec.WaitIdleCmd + " && "
	}
	inner := prefix + strings.Join(quoted, " ") + "; echo $? > exit_code.tmp && mv exit_code.tmp exit_code"
	remote := fmt.Sprintf("cd %s && nohup sh -c %s > job.log 2>&1 < /dev/null & echo $! > job.pid", shellQuote(spec.RemoteDir), shellQuote(inner))
	if err := exec.Command("ssh", spec.SSHHost, remote).Run(); err != nil {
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
	if spec.Transport == "local" {
		if b, err := os.ReadFile(filepath.Join(abs, "exit_code")); err == nil {
			raw := strings.TrimSpace(string(b))
			if code, convErr := strconv.Atoi(raw); convErr == nil {
				st := "FAILED"
				if code == 0 {
					st = "SUCCEEDED"
				}
				return StatusResult{State: st, ExitCode: &code}, nil
			}
			// Empty/partial exit_code file during write window must not be treated as exit 0.
			return StatusResult{State: "EXITED_WITHOUT_CODE"}, nil
		}
		if b, err := os.ReadFile(filepath.Join(abs, "job.pid")); err == nil {
			pid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
			if pidAlive(pid) {
				return StatusResult{State: "RUNNING", PID: pid}, nil
			}
			return StatusResult{State: "EXITED_WITHOUT_CODE", PID: pid}, nil
		}
		return StatusResult{State: "PREPARED"}, nil
	}

	probe := fmt.Sprintf("cd %s && if [ -f exit_code ]; then echo DONE:$(cat exit_code); elif [ -f job.pid ] && kill -0 $(cat job.pid) 2>/dev/null; then echo RUNNING:$(cat job.pid); elif [ -f job.pid ]; then echo LOST:$(cat job.pid); else echo PREPARED; fi", shellQuote(spec.RemoteDir))
	out, err := exec.Command("ssh", spec.SSHHost, probe).Output()
	if err != nil {
		return StatusResult{}, err
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	tok := lines[len(lines)-1]
	switch {
	case strings.HasPrefix(tok, "DONE:"):
		raw := strings.TrimSpace(strings.TrimPrefix(tok, "DONE:"))
		code, convErr := strconv.Atoi(raw)
		if convErr != nil {
			return StatusResult{State: "EXITED_WITHOUT_CODE"}, nil
		}
		st := "FAILED"
		if code == 0 {
			st = "SUCCEEDED"
		}
		return StatusResult{State: st, ExitCode: &code}, nil
	case strings.HasPrefix(tok, "RUNNING:"):
		pid, _ := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(tok, "RUNNING:")))
		return StatusResult{State: "RUNNING", PID: pid}, nil
	case strings.HasPrefix(tok, "LOST:"):
		pid, _ := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(tok, "LOST:")))
		return StatusResult{State: "EXITED_WITHOUT_CODE", PID: pid}, nil
	default:
		return StatusResult{State: "PREPARED"}, nil
	}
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
	b, err := os.ReadFile(filepath.Join(abs, "job.pid"))
	if err != nil {
		return err
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 0 {
		return fmt.Errorf("invalid pid file: %q", string(b))
	}
	if err := syscall.Kill(-pid, syscall.SIGKILL); err != nil && !errors.Is(err, syscall.ESRCH) {
		// Fallback to single PID if process group does not exist.
		if err2 := syscall.Kill(pid, syscall.SIGKILL); err2 != nil && !errors.Is(err2, syscall.ESRCH) {
			return err
		}
	}
	return nil
}

func Follow(attemptDir string, timeout time.Duration, poll time.Duration) (StatusResult, error) {
	if poll <= 0 {
		poll = 100 * time.Millisecond
	}
	deadline := time.Now().Add(timeout)
	for {
		st, err := Status(attemptDir)
		if err != nil {
			return StatusResult{}, err
		}
		if st.State != "RUNNING" {
			return st, nil
		}
		if time.Now().After(deadline) {
			code := ExitDeadline
			return StatusResult{State: "DEADLINE_REACHED", ExitCode: &code}, nil
		}
		time.Sleep(poll)
	}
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
			_ = copyFile(logPath, filepath.Join(destDir, "job.log"))
		}
	} else {
		for _, rel := range append(spec.ExpectedOutputs, "job.log") {
			dst := filepath.Join(destDir, rel)
			_ = os.MkdirAll(filepath.Dir(dst), 0o755)
			if err := exec.Command("scp", spec.SSHHost+":"+spec.RemoteDir+"/"+rel, dst).Run(); err != nil {
				return CollectSummary{}, err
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
	sb, _ := json.MarshalIndent(summary, "", "  ")
	_ = os.WriteFile(filepath.Join(destDir, "collect-summary.json"), append(sb, '\n'), 0o644)
	return summary, nil
}
