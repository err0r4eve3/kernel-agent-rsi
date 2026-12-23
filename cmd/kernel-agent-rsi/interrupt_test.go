package main

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
)

// The bench step runs in its own process group, so Ctrl-C reaches only the CLI. The CLI has to stop
// the bench, save the summary, and exit. The bench must not see the LLM key.
func TestInterruptStopsBenchProcesses(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	bin := filepath.Join(dir, "karsi")
	if out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	write := func(name, content string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(content), 0o755); err != nil {
			t.Fatal(err)
		}
		return p
	}
	ctrl := write("ctrl.c", "int k(){return 1;}\n")
	pidFile := filepath.Join(dir, "bench.pid")
	bench := write("bench.sh", "#!/bin/sh\necho \"$$ key=$MY_LLM_CRED\" > "+pidFile+".tmp\nmv "+pidFile+".tmp "+pidFile+"\nsleep 300 &\nwait\n")
	spec, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/cp", "{source}", "{artifact}"},
		BenchCmd:   []string{bench, "{source}"},
	})
	proposer := write("propose.sh", `#!/bin/sh
cat >/dev/null
test "$MY_LLM_CRED" = secret-value || exit 3
echo '{"family":"f","candidate_source":"int k(){return 2;}"}'
`)
	out := filepath.Join(dir, "out")
	cmd := exec.Command(bin, "optimize", "--control", ctrl, "--cases", "1", "--budget", "3", "--skip-t0",
		"--adapter-spec", write("spec.json", string(spec)), "--proposer-cmd", `["`+proposer+`"]`,
		"--api-key-env", "MY_LLM_CRED", "--output-dir", out)
	cmd.Env = append(os.Environ(), "MY_LLM_CRED=secret-value", "KARSI_GPU_LOCK_DIR="+filepath.Join(dir, "locks"))
	var stderr strings.Builder
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()

	var line string
	for deadline := time.Now().Add(30 * time.Second); line == ""; time.Sleep(50 * time.Millisecond) {
		if b, err := os.ReadFile(pidFile); err == nil {
			line = strings.TrimSpace(string(b))
		} else if time.Now().After(deadline) {
			_ = cmd.Process.Kill()
			t.Fatalf("the bench never started: %s", stderr.String())
		}
	}
	pidText, key, _ := strings.Cut(line, " ")
	pid, err := strconv.Atoi(pidText)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = syscall.Kill(-pid, syscall.SIGKILL) })
	if key != "key=" {
		t.Errorf("the bench can read the LLM key variable")
	}

	_ = cmd.Process.Signal(os.Interrupt)
	select {
	case err := <-exited:
		if err == nil {
			t.Error("an interrupted run must exit with an error")
		}
	case <-time.After(5 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("the CLI did not exit within 5s of the interrupt")
	}
	for deadline := time.Now().Add(2 * time.Second); syscall.Kill(pid, 0) == nil; time.Sleep(20 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("bench process %d survived the interrupt", pid)
		}
	}
	raw, err := os.ReadFile(filepath.Join(out, "optimize-summary.json"))
	if err != nil || !strings.Contains(string(raw), "stop_reason") {
		t.Fatalf("an interrupted run must write its summary (err=%v): %s", err, stderr.String())
	}
}
