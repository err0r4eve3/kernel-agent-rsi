package adapter

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeFakeResidentPy(t *testing.T, dir string) string {
	t.Helper()
	script := filepath.Join(dir, "fake_resident.py")
	body := `#!/usr/bin/env python3
import json, os, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id", 0)
    action = req.get("action") or "measure"
    if action == "profile":
        print(json.dumps({"id": rid, "ok": True, "profile_text": f"worker_pid={os.getpid()} cases={req.get('cases')} med=12.5us"}))
        sys.stdout.flush()
        continue
    samples = max(2, int(req.get("samples") or 2))
    one = {
        "source_sha256": "sha-cand",
        "native_signature": "sig-cand",
        "correct": True,
        "compile_ok": True,
        "samples_us": [80.0] * samples,
        "median_us": 80.0,
        "cache_dir": req.get("cache_dir") or "/tmp/cand",
    }
    res = {str(c): dict(one) for c in req.get("cases", [])}
    print(json.dumps({"id": rid, "ok": True, "results": res}))
    sys.stdout.flush()
`
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	return script
}

func TestResidentWorkerProfileAndPGIDExclusion(t *testing.T) {
	dir := t.TempDir()
	workerPy := writeFakeResidentPy(t, dir)
	src := filepath.Join(dir, "cand.py")
	if err := os.WriteFile(src, []byte("x = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Fake nvidia-smi that reports ONLY the resident worker's own PID as an active compute app.
	pidFile := filepath.Join(dir, "worker.pid")
	fakeSMI := filepath.Join(dir, "nvidia-smi")
	smiBody := fmt.Sprintf(`#!/bin/sh
case "$*" in
  *--query-compute-apps=pid*)
    if [ -f %q ]; then cat %q; fi
    ;;
  *--query-gpu=utilization.gpu,clocks.sm*)
    echo "42, 2040, 48, 0x0000000000000000"
    ;;
  *)
    echo "0"
    ;;
esac
`, pidFile, pidFile)
	if err := os.WriteFile(fakeSMI, []byte(smiBody), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))

	rw := &ResidentWorker{Cmd: []string{"python3", workerPy}}
	defer rw.Close()

	prof, err := rw.Profile(context.Background(), src, []int{1, 2}, 42, dir)
	if err != nil {
		t.Fatalf("Profile failed: %v", err)
	}
	if !strings.Contains(prof, "med=12.5us") {
		t.Fatalf("unexpected profile text: %q", prof)
	}
	rw.mu.Lock()
	pgid := rw.pgidLocked()
	rw.mu.Unlock()
	if pgid <= 0 {
		t.Fatalf("expected positive worker PGID, got %d", pgid)
	}
	if err := os.WriteFile(pidFile, []byte(fmt.Sprintf("%d\n", pgid)), 0o644); err != nil {
		t.Fatal(err)
	}

	mres, err := rw.MeasureMulti(MultiMeasureRequest{
		SourcePath: src,
		Cases:      []int{1, 2},
		Mode:       "public",
		Seed:       100,
		Samples:    2,
		TimingMode: "cold",
		FlushBytes: 1024,
		Monitor:    "nvidia-smi",
		CacheRoot:  dir,
	})
	if err != nil {
		t.Fatalf("MeasureMulti with nvidia-smi failed: %v", err)
	}
	r1 := mres[1]
	if r1.EnvironmentProtocol["foreign_procs_before"] != 0 || r1.EnvironmentProtocol["foreign_procs_after"] != 0 {
		t.Fatalf("expected worker own PGID %d excluded (0 foreign procs), got %+v", pgid, r1.EnvironmentProtocol)
	}
	if r1.EnvironmentProtocol["sm_clock_mhz_before"] != 2040 {
		t.Fatalf("expected sm_clock_mhz_before=2040, got %+v", r1.EnvironmentProtocol)
	}
}

func TestResidentWorkerRecoversFromIdleExitWithoutFailingCall(t *testing.T) {
	dir := t.TempDir()
	// Worker handles 1 request cleanly, then exits so the next call hits a dead idle pipe.
	script := filepath.Join(dir, "one_shot_resident.py")
	body := `#!/usr/bin/env python3
import json, os, sys
line = sys.stdin.readline()
if line:
    req = json.loads(line)
    print(json.dumps({"id": req.get("id", 0), "ok": True, "profile_text": f"pid={os.getpid()}"}))
    sys.stdout.flush()
`
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	src := filepath.Join(dir, "cand.py")
	if err := os.WriteFile(src, []byte("x = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rw := &ResidentWorker{Cmd: []string{"python3", script}}
	defer rw.Close()

	p1, err := rw.Profile(context.Background(), src, []int{1}, 1, dir)
	if err != nil {
		t.Fatalf("first Profile failed: %v", err)
	}
	// Give the one-shot worker time to exit while idle before call 2.
	p2, err := rw.Profile(context.Background(), src, []int{1}, 2, dir)
	if err != nil {
		t.Fatalf("second Profile after idle exit should respawn transparently, got err=%v", err)
	}
	if p1 == "" || p2 == "" || p1 == p2 {
		t.Fatalf("expected distinct respawned worker PIDs, got p1=%q p2=%q", p1, p2)
	}
}

// The worker's traceback went nowhere, so a crash at import read as "EOF".
func TestResidentWorkerCrashNamesItsReason(t *testing.T) {
	t.Parallel()
	src := filepath.Join(t.TempDir(), "cand.py")
	if err := os.WriteFile(src, []byte("x = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	rw := &ResidentWorker{Cmd: []string{"python3", "-c", "import sys; sys.stdin.readline(); raise RuntimeError('no kernel module 编译失败')"}}
	defer rw.Close()
	if _, err := rw.Profile(t.Context(), src, []int{1}, 1, ""); err == nil || !strings.Contains(err.Error(), "RuntimeError: no kernel module 编译失败") {
		t.Fatalf("err = %v, want the traceback of the worker", err)
	}
}
