package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
)

var cmdTestDir string

// sharedCLIBin prepares the CLI binary once per package test run in cmdTestDir
// (outside the repo tree, so os.Executable-based discovery matches production installs).
var sharedCLIBin = sync.OnceValues(func() (string, error) {
	dst := filepath.Join(cmdTestDir, "karsi")
	if envBin := os.Getenv("KARSI_TEST_CLI_BIN"); envBin != "" {
		if info, err := os.Stat(envBin); err == nil && !info.IsDir() {
			data, err := os.ReadFile(envBin)
			if err != nil {
				return "", fmt.Errorf("read KARSI_TEST_CLI_BIN: %w", err)
			}
			if err := os.WriteFile(dst, data, 0o755); err != nil {
				return "", fmt.Errorf("copy KARSI_TEST_CLI_BIN: %w", err)
			}
			return dst, nil
		}
	}
	cmd := exec.Command("go", "build", "-o", dst, ".")
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
	if out, err := cmd.CombinedOutput(); err != nil {
		return "", fmt.Errorf("build CLI: %w\n%s", err, out)
	}
	return dst, nil
})

func testCLIBin(t *testing.T) string {
	t.Helper()
	bin, err := sharedCLIBin()
	if err != nil {
		t.Fatal(err)
	}
	return bin
}

// TestMain keeps the tests away from the GPU lock files of real campaigns.
func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "karsi-cmd-test-*")
	if err != nil {
		panic(err)
	}
	cmdTestDir = dir
	_ = os.Setenv("KARSI_GPU_LOCK_DIR", dir)
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func TestParallelLauncherNamesItsWorkerToTheServer(t *testing.T) {
	l := session.Launcher{Service: &search.CampaignService{Root: "/r"}}
	if slices.Contains(l.MCPArgs(), "--worker") {
		t.Fatalf("a single agent has no worker ID: %v", l.MCPArgs())
	}
	l.WorkerID = 2
	args := l.MCPArgs()
	if i := slices.Index(args, "--worker"); i < 0 || args[i+1] != "2" {
		t.Fatalf("the server of worker 2 must get --worker 2: %v", args)
	}
}
