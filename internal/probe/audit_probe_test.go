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

func TestParseRocmUseCSVByColumn(t *testing.T) {
	got, err := parseLastPercent("rocm-smi", "device,GPU use (%)\ncard0,99")
	if err != nil || got != 99 {
		t.Fatalf("card0,99 => got=%d err=%v, want 99", got, err)
	}
	multi := "device,GPU memory use (%),GPU use (%)\ncard0,12,\ncard1,8,87\n"
	if v, err := parseRocmUseOutput(multi, 1); err != nil || v != 87 {
		t.Fatalf("multi card1 => got=%d err=%v, want 87", v, err)
	}
	if _, err := parseRocmUseOutput(multi, 0); err == nil {
		t.Fatalf("expected empty GPU use cell for card0 to return error")
	}
	if v, err := parseRocmUseOutput(multi, -1); err != nil || v != 87 {
		t.Fatalf("multi max => got=%d err=%v, want 87", v, err)
	}
	if v, err := parseRocmUseOutput(multi, 2); err == nil {
		t.Errorf("card2 is not in the table, but its use is %d", v)
	}
	if v, err := parseRocmUseOutput("GPU[0] : busy", 0); err == nil {
		t.Errorf("the index of a card became the use %d", v)
	}
	if v, err := parseRocmUseOutput("GPU[0] : 42%", 0); err != nil || v != 42 {
		t.Errorf("text form = %d, %v, want 42", v, err)
	}
}
