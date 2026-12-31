package queue

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// warmUp runs a freshly written fake once. macOS scans a new executable on its first run, which takes over 2s on
// a busy machine and would count against the control timeout under test.
func warmUp(t *testing.T, script string, args ...string) {
	t.Helper()
	if out, err := exec.Command(script, args...).CombinedOutput(); err != nil {
		t.Fatalf("warm up %s: %v\n%s", script, err, out)
	}
}

func TestTickReturnsWhenRemoteHangs(t *testing.T) {
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "hang-bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Fake ssh hangs forever without exiting.
	if err := os.WriteFile(filepath.Join(binDir, "ssh"), []byte("#!/bin/sh\nsleep 300\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "scp"), []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("KARSI_REMOTE_OP_TIMEOUT", "150ms")

	q, err := Open(filepath.Join(tmp, "q"))
	if err != nil {
		t.Fatal(err)
	}
	inFile := filepath.Join(tmp, "in.txt")
	if err := os.WriteFile(inFile, []byte("payload"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := q.Enqueue(EnqueueRequest{
		ID:        "hang-1",
		Command:   []string{"/bin/true"},
		Files:     map[string]string{"in.txt": inFile},
		Transport: "ssh",
		SSHHost:   "unreachable-host",
		RemoteDir: filepath.Join(tmp, "remote dir with spaces"),
	}); err != nil {
		t.Fatal(err)
	}

	start := time.Now()
	st, err := q.Tick()
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("Tick returned unexpected queue error: %v", err)
	}
	if elapsed > 3*time.Second {
		t.Fatalf("Tick blocked for %v on a hanging remote ssh", elapsed)
	}
	if st.DoneCount != 1 || len(st.Jobs) != 1 || st.Jobs[0].State != StateFailed || st.Jobs[0].Error == "" {
		t.Fatalf("expected hanging ssh job marked FAILED with recorded error, got %+v", st)
	}

	// Verify queue.lock was cleanly released so subsequent Status and Enqueue succeed immediately.
	if _, err := q.Status(); err != nil {
		t.Fatalf("Status after timed-out Tick failed: %v", err)
	}
	if _, err := q.Enqueue(EnqueueRequest{ID: "after-hang", Command: []string{"/bin/true"}}); err != nil {
		t.Fatalf("Enqueue after timed-out Tick failed: %v", err)
	}
}

func TestRemoteTransferStreamsPastControlTimeoutWhileProgressing(t *testing.T) {
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "stream-bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Fake ssh handles prep/launch immediately, and on tar-over-ssh drains stdin slowly
	// (longer in total than KARSI_REMOTE_OP_TIMEOUT) while making steady byte progress.
	sshScript := `#!/bin/sh
last=""
for arg in "$@"; do last="$arg"; done
case "$last" in
  tar\ -C\ *)
    dest=$(printf '%s' "$last" | sed "s/^tar -C //; s/ -xf -$//; s/^'//; s/'$//")
    mkdir -p "$dest"
    python3 -c '
import sys, time
while True:
    chunk = sys.stdin.buffer.read(4096)
    if not chunk:
        break
    sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()
    time.sleep(0.025)
' | tar -C "$dest" -xf -
    exit $?
    ;;
  *)
    exec sh -c "$last"
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(binDir, "ssh"), []byte(sshScript), 0o755); err != nil {
		t.Fatal(err)
	}
	warmUp(t, filepath.Join(binDir, "ssh"), "true")
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("KARSI_REMOTE_OP_TIMEOUT", "2s")

	q, err := Open(filepath.Join(tmp, "q-stream"))
	if err != nil {
		t.Fatal(err)
	}
	bigIn := filepath.Join(tmp, "big.bin")
	payload := []byte(strings.Repeat("0123456789abcdef", 32768)) // 512 KiB -> 128 chunks * 25ms = 3.2s > 2s; a 64 KiB pipe drains in 0.4s
	if err := os.WriteFile(bigIn, payload, 0o644); err != nil {
		t.Fatal(err)
	}
	remDir := filepath.Join(tmp, "remote stream dir")
	if _, err := q.Enqueue(EnqueueRequest{
		ID:        "stream-1",
		Command:   []string{"/bin/true"},
		Files:     map[string]string{"big.bin": bigIn},
		Transport: "ssh",
		SSHHost:   "stream-host",
		RemoteDir: remDir,
	}); err != nil {
		t.Fatal(err)
	}
	st, err := q.Tick()
	if err != nil {
		t.Fatalf("Tick failed on streaming transfer: %v", err)
	}
	if len(st.Jobs) != 1 || st.Jobs[0].State != StateRunning {
		t.Fatalf("expected streaming transfer > KARSI_REMOTE_OP_TIMEOUT to succeed, got %+v", st.Jobs)
	}
	gotBytes, err := os.ReadFile(filepath.Join(remDir, "big.bin"))
	if err != nil || len(gotBytes) != len(payload) {
		t.Fatalf("remote big.bin size=%d want=%d err=%v", len(gotBytes), len(payload), err)
	}
	_, _ = q.Drain(3*time.Second, 20*time.Millisecond)
}

// The scp route has no wall-clock limit of its own: keepalives detect a dead link, so a slow copy of a large
// input directory finishes even when it takes longer than one control command may take.
func TestSCPTransferOutlivesTheControlTimeout(t *testing.T) {
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "scp-bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	argsFile := filepath.Join(tmp, "scp.args")
	scripts := map[string]string{
		"ssh": "#!/bin/sh\nfor arg in \"$@\"; do last=\"$arg\"; done\nexec sh -c \"$last\"\n",
		"scp": "#!/bin/sh\nprintf '%s\\n' \"$@\" > '" + argsFile + "'\nsleep 3\n",
	}
	for name, body := range scripts {
		if err := os.WriteFile(filepath.Join(binDir, name), []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	warmUp(t, filepath.Join(binDir, "ssh"), "true")
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("KARSI_REMOTE_OP_TIMEOUT", "2s")

	q, err := Open(filepath.Join(tmp, "q-scp"))
	if err != nil {
		t.Fatal(err)
	}
	in := filepath.Join(tmp, "in.txt")
	if err := os.WriteFile(in, []byte("payload"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := q.Enqueue(EnqueueRequest{
		ID: "scp-1", Command: []string{"/bin/true"}, Files: map[string]string{"in.txt": in},
		Transport: "ssh", SSHHost: "slow-host", RemoteDir: filepath.Join(tmp, "remote"),
	}); err != nil {
		t.Fatal(err)
	}
	st, err := q.Tick()
	if err != nil {
		t.Fatal(err)
	}
	if len(st.Jobs) != 1 || st.Jobs[0].State != StateRunning {
		t.Fatalf("a slow scp must not be cut off by the control timeout, got %+v", st.Jobs)
	}
	args, err := os.ReadFile(argsFile)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"ServerAliveInterval=", "ServerAliveCountMax="} {
		if !strings.Contains(string(args), want) {
			t.Fatalf("scp needs %s to notice a dead link, got args:\n%s", want, args)
		}
	}
	_, _ = q.Drain(3*time.Second, 20*time.Millisecond)
}
