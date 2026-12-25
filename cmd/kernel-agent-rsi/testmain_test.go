package main

import (
	"os"
	"testing"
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
