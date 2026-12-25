package main

import (
	"os"
	"slices"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

// TestMain keeps the tests away from the GPU lock files of real campaigns.
func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "karsi-cmd-test-*")
	if err != nil {
		panic(err)
	}
	_ = os.Setenv("KARSI_GPU_LOCK_DIR", dir)
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func TestParallelLauncherNamesItsWorkerToTheServer(t *testing.T) {
	l := agentLauncher{service: &search.CampaignService{Root: "/r"}}
	if slices.Contains(l.mcpArgs(), "--worker") {
		t.Fatalf("a single agent has no worker ID: %v", l.mcpArgs())
	}
	l.workerID = 2
	args := l.mcpArgs()
	if i := slices.Index(args, "--worker"); i < 0 || args[i+1] != "2" {
		t.Fatalf("the server of worker 2 must get --worker 2: %v", args)
	}
}
