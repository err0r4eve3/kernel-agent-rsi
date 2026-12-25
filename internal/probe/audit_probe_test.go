package probe

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
)

func TestLivenessProbeDetectsExpiredHeartbeatAndPIDReuse(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	selfPID := os.Getpid()

	// 1. Stale heartbeat expires a live PID -> EXITED_WITHOUT_CODE instead of deadlocking as RUNNING.
	dirHB := t.TempDir()
	hbFile := filepath.Join(dirHB, "job.heartbeat")
	if err := os.WriteFile(filepath.Join(dirHB, "job.pid"), []byte(strconv.Itoa(selfPID)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(hbFile, []byte("beat\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	past := time.Now().Add(-5 * time.Minute)
	if err := os.Chtimes(hbFile, past, past); err != nil {
		t.Fatal(err)
	}
	lpHB := LivenessProbe{Config: LivenessConfig{
		Transport:     "local",
		LocalDir:      dirHB,
		HeartbeatPath: hbFile,
		HeartbeatTTL:  30 * time.Second,
	}}
	stHB, err := lpHB.Inspect(ctx)
	if err != nil {
		t.Fatalf("Inspect heartbeat: %v", err)
	}
	if stHB.State != "EXITED_WITHOUT_CODE" {
		t.Fatalf("expected stale heartbeat to report EXITED_WITHOUT_CODE, got %+v", stHB)
	}

	// 2. Reused PID whose `ps` command does not match `job.cmd` -> EXITED_WITHOUT_CODE.
	dirReuse := t.TempDir()
	if err := os.WriteFile(filepath.Join(dirReuse, "job.pid"), []byte(strconv.Itoa(selfPID)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dirReuse, "job.cmd"), []byte("unrelated_dead_daemon_xyz987\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	lpReuse := LivenessProbe{Config: LivenessConfig{
		Transport: "local",
		LocalDir:  dirReuse,
	}}
	stReuse, err := lpReuse.Inspect(ctx)
	if err != nil {
		t.Fatalf("Inspect PID reuse: %v", err)
	}
	if stReuse.State != "EXITED_WITHOUT_CODE" {
		t.Fatalf("expected mismatched job.cmd to detect PID reuse as EXITED_WITHOUT_CODE, got %+v", stReuse)
	}
}
