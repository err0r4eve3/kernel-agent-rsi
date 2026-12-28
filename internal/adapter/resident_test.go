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
    src = req.get("source_path", "")
    is_ctrl = "control" in os.path.basename(src)
    us = 100.0 if is_ctrl else 80.0
    if os.environ.get("FAKE_SLOW_CAND") == "1" and not is_ctrl:
        us = 130.0
    samples = max(2, int(req.get("samples") or 2))
    flush_bytes = int(req.get("flush_bytes") or 1024)
    one = {
        "source_sha256": "sha-ctrl" if is_ctrl else "sha-cand",
        "native_signature": "sig-ctrl" if is_ctrl else "sig-cand",
        "correct": True,
        "compile_ok": True,
        "samples_us": [us] * samples,
        "median_us": us,
        "cache_dir": req.get("cache_dir") or ("/tmp/ctrl" if is_ctrl else "/tmp/cand"),
        "cold_protocol": {
            "schema": "kernel-agent-rsi-cold/v1",
            "timing_mode": req.get("timing_mode", "cold"),
            "samples": samples,
            "flush_bytes": flush_bytes,
            "pre_call_flushes": samples,
            "aggregation": "median",
        },
        "environment_protocol": {
            "schema": "kernel-agent-rsi-env/v1",
            "backend": "noop",
            "before_percent": 0,
            "after_percent": 0,
        },
    }
    if req.get("cases"):
        res = {str(c): dict(one) for c in req["cases"]}
        print(json.dumps({"id": rid, "ok": True, "results": res}))
    else:
        print(json.dumps({"id": rid, "ok": True, "result": one}))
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
