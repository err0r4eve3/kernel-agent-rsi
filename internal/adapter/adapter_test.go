package adapter

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestAdapterHelperProcess(t *testing.T) {
	if os.Getenv("KARSI_ADAPTER_TEST_HELPER") != "1" {
		return
	}
	args := os.Args
	for i, a := range args {
		if a == "--" {
			args = args[i+1:]
			break
		}
	}
	if len(args) == 0 {
		os.Exit(2)
	}
	var err error
	switch args[0] {
	case "synthetic":
		err = RunSyntheticCLI(args[1:], os.Stdout)
	case "cmd":
		err = RunCmdAdapterCLI(args[1:], os.Stdout)
	default:
		os.Exit(2)
	}
	if err != nil {
		_, _ = os.Stderr.WriteString(err.Error() + "\n")
		os.Exit(1)
	}
	os.Exit(0)
}

func TestSyntheticAdapterRoundtripAndMockGPUMonitor(t *testing.T) {
	tmp := t.TempDir()
	src := filepath.Join(tmp, "kernel.json")
	if err := os.WriteFile(src, []byte(`{"latency_us": 42.0, "jitter_pct": 0.2, "correct": true}`), 0o644); err != nil {
		t.Fatal(err)
	}
	r := &Runner{
		BridgeCmd: []string{os.Args[0], "-test.run=TestAdapterHelperProcess", "--", "synthetic"},
	}
	t.Setenv("KARSI_ADAPTER_TEST_HELPER", "1")
	t.Setenv("KARSI_MOCK_GPU_UTIL", "0")

	pre, err := r.Preflight(MeasureRequest{SourcePath: src, Case: 1, Mode: "public", Seed: 42, CacheRoot: tmp})
	if err != nil || !pre.Correct || pre.NativeSignature == nil {
		t.Fatalf("preflight failed: %+v err=%v", pre, err)
	}

	res, err := r.Measure(MeasureRequest{
		SourcePath: src, Case: 1, Mode: "public", Seed: 42,
		Samples: 5, TimingMode: "cold", FlushBytes: 1024, Monitor: "mock", CacheRoot: tmp,
	})
	if err != nil || len(res.SamplesUs) != 5 || res.MedianUs == nil {
		t.Fatalf("measure failed: %+v err=%v", res, err)
	}
	if res.ColdProtocol["pre_call_flushes"].(float64) != 5 {
		t.Fatalf("unexpected cold_protocol: %+v", res.ColdProtocol)
	}
	if res.EnvironmentProtocol["after_percent"].(float64) != 0 {
		t.Fatalf("unexpected env protocol: %+v", res.EnvironmentProtocol)
	}

	// Non-zero mock GPU utilization is captured faithfully.
	t.Setenv("KARSI_MOCK_GPU_UTIL", "45")
	busy, err := r.Measure(MeasureRequest{
		SourcePath: src, Case: 1, Mode: "public", Seed: 42,
		Samples: 3, TimingMode: "warm", Monitor: "mock", CacheRoot: tmp,
	})
	if err != nil {
		t.Fatalf("busy measure failed: %v", err)
	}
	if busy.EnvironmentProtocol["before_percent"].(float64) != 45 {
		t.Fatalf("expected before_percent=45, got %+v", busy.EnvironmentProtocol)
	}
}

func TestAdapterTimeoutKillsOrphanGrandchild(t *testing.T) {
	tmp := t.TempDir()
	src := filepath.Join(tmp, "k.json")
	_ = os.WriteFile(src, []byte(`{"latency_us": 10}`), 0o644)
	gpidFile := filepath.Join(tmp, "grandchild.pid")
	script := filepath.Join(tmp, "hang.sh")
	body := "#!/bin/sh\n/bin/sleep 30 &\nGPID=$!\nprintf '%s\\n' \"$GPID\" > '" + gpidFile + "'\nwait\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}

	r := &Runner{BridgeCmd: []string{"/bin/sh", script}}
	start := time.Now()
	_, err := r.Measure(MeasureRequest{
		SourcePath: src, Case: 1, Mode: "public", Seed: 1,
		Samples: 2, TimingMode: "warm", Monitor: "noop",
		Timeout: 500 * time.Millisecond,
	})
	if err == nil || !strings.Contains(err.Error(), "timed out") {
		t.Fatalf("expected timeout error, got: %v", err)
	}
	if time.Since(start) > 2*time.Second {
		t.Fatalf("timeout took too long: %v", time.Since(start))
	}

	b, rerr := os.ReadFile(gpidFile)
	if rerr != nil {
		t.Fatalf("grandchild pid file missing (err=%v): %v", err, rerr)
	}
	gpid, _ := strconv.Atoi(strings.TrimSpace(string(b)))
	time.Sleep(50 * time.Millisecond)
	if err := syscall.Kill(gpid, 0); err == nil {
		_ = syscall.Kill(gpid, syscall.SIGKILL)
		t.Fatalf("orphan grandchild pid %d survived adapter timeout", gpid)
	}
}

func TestCmdAdapterProcessIsolation(t *testing.T) {
	tmp := t.TempDir()
	src := filepath.Join(tmp, "cand.cu")
	_ = os.WriteFile(src, []byte("// mock cuda kernel\n"), 0o644)
	refPID := filepath.Join(tmp, "ref.pid")
	chkPID := filepath.Join(tmp, "chk.pid")
	specPath := filepath.Join(tmp, "spec.json")

	spec := CmdAdapterSpec{
		CompileCmd:   []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		ReferenceCmd: []string{"/bin/sh", "-c", "echo $$ > \"$1\"; echo ok > \"$2\"", "sh", refPID, "{ref_out}"},
		CheckCmd:     []string{"/bin/sh", "-c", "echo $$ > \"$1\"; test -f \"$2\"", "sh", chkPID, "{ref_out}"},
		BenchCmd:     []string{"/bin/sh", "-c", "printf '[12.5, 12.4, 12.6]\\n'"},
		TimeoutSec:   10,
	}
	sb, _ := json.Marshal(spec)
	_ = os.WriteFile(specPath, sb, 0o644)

	var out bytes.Buffer
	err := RunCmdAdapterCLI([]string{
		"--spec", specPath, "measure",
		"--source", src, "--case", "3", "--mode", "public", "--seed", "9",
		"--samples", "3", "--timing-mode", "warm", "--monitor", "noop",
		"--cache-dir", filepath.Join(tmp, "cache"),
	}, &out)
	if err != nil {
		t.Fatalf("RunCmdAdapterCLI failed: %v", err)
	}
	var res MeasureResult
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatalf("decode result: %v (raw=%s)", err, out.String())
	}
	if !res.Correct || res.NativeSignature == nil || len(res.SamplesUs) != 3 {
		t.Fatalf("unexpected result: %+v", res)
	}
	pRef, _ := os.ReadFile(refPID)
	pChk, _ := os.ReadFile(chkPID)
	if strings.TrimSpace(string(pRef)) == "" || strings.TrimSpace(string(pRef)) == strings.TrimSpace(string(pChk)) {
		t.Fatalf("expected distinct PIDs for reference (%s) and check (%s)", string(pRef), string(pChk))
	}
}
