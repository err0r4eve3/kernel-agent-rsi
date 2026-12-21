package verify

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

func writeMockScript(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "mock-karsi-verify.sh")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestClientConcurrentCallsAndLargePayload(t *testing.T) {
	c, err := NewClient("")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer c.Close()

	// Concurrent selftests verify mutex safety under -race.
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			res, err := c.Selftest()
			if err != nil {
				errs <- err
				return
			}
			if res["passed"] != true {
				errs <- fmt.Errorf("expected passed=true, got %v", res)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent call failed: %v", err)
	}

	// Large payload (> 2 MiB JSON) roundtrip through redact_secrets.
	big := strings.Repeat("safe_kernel_line_0123456789\n", 80000)
	red, cnt, err := c.RedactSecrets(big)
	if err != nil {
		t.Fatalf("large payload call failed: %v", err)
	}
	if cnt != 0 || len(red) != len(big) {
		t.Fatalf("unexpected redact result: cnt=%d len=%d (want %d)", cnt, len(red), len(big))
	}
}

func TestClientRecoversAfterCrashOnFirstRequest(t *testing.T) {
	flag := filepath.Join(t.TempDir(), "crashed_once")
	script := writeMockScript(t, fmt.Sprintf(`
if [ ! -f %q ]; then
  touch %q
  exit 137
fi
while IFS= read -r line; do
  printf '{"schema":"karsi-ipc/v1","id":1,"ok":true,"result":{"passed":true}}\n'
done
`, flag, flag))

	c, err := NewClient(script)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	res, err := c.Selftest()
	if err != nil {
		t.Fatalf("expected automatic restart recovery, got error: %v", err)
	}
	if res["passed"] != true {
		t.Fatalf("unexpected result: %v", res)
	}
}

func TestClientTimeoutKillsHungWorkerProcessGroup(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "worker.pid")
	script := writeMockScript(t, fmt.Sprintf(`
echo $$ > %q
sleep 30
`, pidFile))

	c, err := NewClient(script)
	if err != nil {
		t.Fatal(err)
	}
	c.CallTimeout = 600 * time.Millisecond
	defer c.Close()

	start := time.Now()
	_, err = c.Selftest()
	elapsed := time.Since(start)
	if err == nil || !strings.Contains(err.Error(), "timed out") {
		t.Fatalf("expected timeout error, got: %v", err)
	}
	if elapsed > 2*time.Second {
		t.Fatalf("timeout took too long: %v", elapsed)
	}

	b, rerr := os.ReadFile(pidFile)
	if rerr != nil {
		t.Fatalf("expected worker pid file: %v", rerr)
	}
	pid, perr := strconv.Atoi(strings.TrimSpace(string(b)))
	if perr != nil {
		t.Fatalf("invalid pid: %v", perr)
	}
	time.Sleep(50 * time.Millisecond)
	if err := syscall.Kill(pid, 0); err == nil {
		_ = syscall.Kill(pid, syscall.SIGKILL)
		t.Fatalf("hung worker pid %d is still alive after timeout", pid)
	}
}

func TestClientMalformedJSONAndUnknownOp(t *testing.T) {
	bad := writeMockScript(t, `
IFS= read -r line
printf 'not-valid-json\n'
`)
	cBad, err := NewClient(bad)
	if err != nil {
		t.Fatal(err)
	}
	defer cBad.Close()
	if _, err := cBad.Selftest(); err == nil || !strings.Contains(err.Error(), "invalid response") {
		t.Fatalf("expected invalid response error, got: %v", err)
	}

	real, err := NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer real.Close()
	if err := real.Call("nonexistent_op", nil, nil); err == nil || !strings.Contains(err.Error(), "unknown IPC op") {
		t.Fatalf("expected unknown IPC op error, got: %v", err)
	}
}
