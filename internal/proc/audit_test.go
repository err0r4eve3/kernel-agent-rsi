package proc

import (
	"context"
	"os"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestHelperEscape is re-executed as a child that leaves the process group and keeps stdout open.
func TestHelperEscape(t *testing.T) {
	if os.Getenv("KARSI_TEST_ESCAPE") != "1" {
		t.Skip("helper process")
	}
	_, _ = syscall.Setsid()
	time.Sleep(8 * time.Second)
	os.Exit(0)
}

func TestSecretsStrippedFromChildren(t *testing.T) {
	secret := []string{"KARSI_LLM_API_KEY", "HF_TOKEN", "DB_PASSWORD", "AWS_SECRET_ACCESS_KEY", "OPENAI_APIKEY", "LITELLM_MASTER_KEY", "OPENAI_KEY", "MY_PRIVATE_KEY", "CUSTOM_MARKED_CRED"}
	plain := []string{"TOKENIZERS_PARALLELISM", "MAX_TOKENS", "KEY_CACHE_DIR", "KEYBOARD", "CUDA_VISIBLE_DEVICES"}
	for _, n := range append(append([]string{}, secret...), plain...) {
		t.Setenv(n, "v-"+n)
	}
	MarkSecretEnv("CUSTOM_MARKED_CRED")
	run := func(opts RunOptions) string {
		opts.Command = []string{"/usr/bin/env"}
		res, err := RunIsolated(context.Background(), opts)
		if err != nil {
			t.Fatal(err)
		}
		return "\n" + string(res.Stdout)
	}
	has := func(out, n string) bool { return strings.Contains(out, "\n"+n+"=") }
	for _, out := range []string{run(RunOptions{}), run(RunOptions{Env: []string{"A=1"}})} {
		for _, n := range secret {
			if has(out, n) {
				t.Errorf("secret %s reached the child", n)
			}
		}
		for _, n := range plain {
			if !has(out, n) {
				t.Errorf("plain variable %s was removed", n)
			}
		}
	}
	if !has(run(RunOptions{InheritSecrets: true}), "KARSI_LLM_API_KEY") {
		t.Error("InheritSecrets must keep secrets")
	}
	if !has(run(RunOptions{Env: []string{"HF_TOKEN=explicit"}}), "HF_TOKEN") {
		t.Error("explicit opts.Env must pass through")
	}
	t.Setenv("KARSI_ENV_PASSTHROUGH", "DB_PASSWORD, HF_TOKEN")
	if out := run(RunOptions{}); !has(out, "DB_PASSWORD") || has(out, "KARSI_LLM_API_KEY") {
		t.Error("KARSI_ENV_PASSTHROUGH must release only the listed names")
	}
}

func TestEscapedChildDoesNotBlockReturn(t *testing.T) {
	start := time.Now()
	res, _ := RunIsolated(context.Background(), RunOptions{
		Command: []string{"/bin/sh", "-c", `"$0" -test.run=TestHelperEscape & echo started; sleep 6`, os.Args[0]},
		Env:     []string{"KARSI_TEST_ESCAPE=1"},
		Timeout: time.Second,
	})
	if d := time.Since(start); d > 5*time.Second {
		t.Fatalf("returned after %v", d)
	}
	if !strings.Contains(string(res.Stdout), "started") {
		t.Fatalf("lost output: %q", res.Stdout)
	}
}

func TestOutputIsCapped(t *testing.T) {
	res, err := RunIsolated(context.Background(), RunOptions{
		Command: []string{"/bin/sh", "-c", "head -c 70000000 /dev/zero; echo END"},
		Timeout: 30 * time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Stdout) > 64<<20 {
		t.Fatalf("stdout not capped: %d bytes", len(res.Stdout))
	}
	if !strings.HasSuffix(string(res.Stdout), "END\n") {
		t.Fatal("cap must keep the tail")
	}
}

// A crashed or finished step must not leave workers behind that keep the GPU busy.
func TestExitedLeaderLeavesNoGroupMembers(t *testing.T) {
	t.Parallel()
	for _, exit := range []string{"0", "3"} {
		res, _ := RunIsolated(context.Background(), RunOptions{
			Command: []string{"/bin/sh", "-c", "sleep 30 >/dev/null 2>&1 & echo $!; exit " + exit},
			Timeout: 20 * time.Second,
		})
		pid, err := strconv.Atoi(strings.TrimSpace(string(res.Stdout)))
		if err != nil || strconv.Itoa(res.ExitCode) != exit {
			t.Fatalf("exit %s: got %+v err=%v", exit, res, err)
		}
		for deadline := time.Now().Add(5 * time.Second); syscall.Kill(pid, 0) == nil; time.Sleep(20 * time.Millisecond) {
			if time.Now().After(deadline) {
				_ = syscall.Kill(pid, syscall.SIGKILL)
				t.Fatalf("exit %s: child %d outlived its leader", exit, pid)
			}
		}
	}
}
