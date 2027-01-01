package adapter

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
)

func countLines(t *testing.T, path string) int {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	s := strings.TrimSpace(string(b))
	if s == "" {
		return 0
	}
	return len(strings.Split(s, "\n"))
}

// Regression for review finding P1-efficiency: check_cmd/sanitizer_cmd ran inside every
// timing process, and the compile cache key contained the case ID even when the compile
// command did not use it.
func TestCmdAdapterCheckCachedPerBinaryAndSharedCompile(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	src := filepath.Join(tmp, "k.cu")
	_ = os.WriteFile(src, []byte("// kernel v1\n"), 0o644)
	compileCount := filepath.Join(tmp, "compile.count")
	checkCount := filepath.Join(tmp, "check.count")
	sanCount := filepath.Join(tmp, "san.count")
	harness := filepath.Join(tmp, "harness.c")
	_ = os.WriteFile(harness, []byte("int main(){return 0;}\n"), 0o644)
	specPath := filepath.Join(tmp, "spec.json")
	cacheDir := filepath.Join(tmp, "cache")

	spec := CmdAdapterSpec{
		CompileCmd:   []string{"/bin/sh", "-c", "echo x >> \"$1\"; cp \"$2\" \"$3\"", "sh", compileCount, "{source}", "{artifact}"},
		CheckCmd:     []string{"/bin/sh", "-c", "echo x >> \"$1\"", "sh", checkCount},
		SanitizerCmd: []string{"/bin/sh", "-c", "echo x >> \"$1\"", "sh", sanCount},
		BenchCmd:     []string{"/bin/sh", "-c", "printf '[10.0, 10.1]\\n'"},
		HarnessFiles: []string{"harness.c"},
	}
	sb, _ := json.Marshal(spec)
	_ = os.WriteFile(specPath, sb, 0o644)

	run := func(action string, caseID string) MeasureResult {
		var out bytes.Buffer
		args := []string{"--spec", specPath, action, "--source", src, "--case", caseID, "--cache-dir", cacheDir}
		if action == "measure" {
			args = append(args, "--timing-mode", "warm")
		}
		if err := RunCmdAdapterCLI(args, &out); err != nil {
			t.Fatalf("%s case %s: %v", action, caseID, err)
		}
		var res MeasureResult
		if err := json.Unmarshal(out.Bytes(), &res); err != nil {
			t.Fatalf("decode: %v", err)
		}
		return res
	}

	pre := run("preflight", "1")
	if !pre.Correct || pre.CheckCached || pre.HarnessSHA256 == "" {
		t.Fatalf("unexpected preflight: %+v", pre)
	}
	for i := 0; i < 4; i++ {
		r := run("measure", "1")
		if !r.CheckCached || !r.Correct || r.SanitizerPassed == nil || !*r.SanitizerPassed {
			t.Fatalf("measure %d should reuse cached check: %+v", i, r)
		}
	}
	if n := countLines(t, checkCount); n != 1 {
		t.Fatalf("check_cmd ran %d times for one binary/case, want 1", n)
	}
	if n := countLines(t, sanCount); n != 1 {
		t.Fatalf("sanitizer_cmd ran %d times for one binary/case, want 1", n)
	}
	// A second case re-checks (different inputs) but does not recompile.
	run("preflight", "2")
	if n := countLines(t, checkCount); n != 2 {
		t.Fatalf("check_cmd should run once per case, got %d", n)
	}
	if n := countLines(t, compileCount); n != 1 {
		t.Fatalf("compile_cmd without {case} ran %d times across 2 cases, want 1", n)
	}
	// Changing the harness invalidates the cached check.
	_ = os.WriteFile(harness, []byte("int main(){return 1;}\n"), 0o644)
	r := run("measure", "1")
	if r.CheckCached {
		t.Fatalf("harness change must invalidate the check cache")
	}

	// recheck_every_measure restores the old behaviour.
	spec.RecheckEveryMeasure = true
	sb, _ = json.Marshal(spec)
	_ = os.WriteFile(specPath, sb, 0o644)
	before := countLines(t, checkCount)
	run("measure", "1")
	run("measure", "1")
	if n := countLines(t, checkCount) - before; n != 2 {
		t.Fatalf("recheck_every_measure should re-run check each time, got %d", n)
	}
}

func TestHarnessDigestMissingFileFails(t *testing.T) {
	t.Parallel()
	if _, err := HarnessDigest([]string{"/nonexistent/harness.cu"}, ""); err == nil {
		t.Fatalf("missing harness file must be an error")
	}
}

// Regression for review finding P0-env-guard: idle throttle bits were treated as throttling.
func TestThrottleActiveMasksIdleBits(t *testing.T) {
	t.Parallel()
	cases := map[string]bool{
		"":                   false,
		"none":               false,
		"0x0000000000000000": false,
		"0x0000000000000001": false, // GpuIdle
		"0x0000000000000003": false, // GpuIdle | ApplicationsClocksSetting
		"0x0000000000000004": true,  // SwPowerCap
		"0x0000000000000041": true,  // GpuIdle | HwSlowdown
		"Active":             true,
		"GPU Idle":           false,
		"gpu_idle, hw_slow":  true,
		"idle; sync_boost":   true,
	}
	for in, want := range cases {
		if got := probe.ThrottleActive(in); got != want {
			t.Errorf("probe.ThrottleActive(%q)=%v want %v", in, got, want)
		}
	}
	if !probe.SwPowerCapOnly("0x0000000000000004") || !probe.SwPowerCapOnly("0x0000000000000005") {
		t.Errorf("expected pure 0x4/0x5 SwPowerCap to be recognized by SwPowerCapOnly")
	}
	if probe.SwPowerCapOnly("0x0000000000000001") || probe.SwPowerCapOnly("0x0000000000000024") {
		t.Errorf("idle-only or thermal+SwPowerCap must not match SwPowerCapOnly")
	}
}

func TestCountPIDLines(t *testing.T) {
	t.Parallel()
	nv := "12345\n23456\n"
	if n := len(probe.ParsePIDLines(nv)); n != 2 {
		t.Fatalf("nvidia-smi pids: got %d", n)
	}
	if n := len(probe.ParsePIDLines("")); n != 0 {
		t.Fatalf("empty: got %d", n)
	}
	rocm := "======= ROCm System Management Interface =======\nKFD process information:\nPID\tPROCESS NAME\tGPU(s)\tVRAM USED\n4242\tpython3\t1\t1024\n==== End ====\n"
	if n := len(probe.ParsePIDLines(rocm)); n != 1 {
		t.Fatalf("rocm-smi pids: got %d", n)
	}
	if n := len(probe.ParsePIDLines("No KFD PIDs currently running\n")); n != 0 {
		t.Fatalf("rocm idle: got %d", n)
	}
}

func TestParseRocmPids(t *testing.T) {
	t.Parallel()
	if _, err := probe.ParseRocmPIDList("", "ERROR:root:Driver not initialized (amdgpu not found in modules)\n"); err == nil {
		t.Fatalf("expected error on WSL2 driver-not-initialized output")
	}
	if _, err := probe.ParseRocmPIDList("   \n", ""); err == nil {
		t.Fatalf("expected error on empty stdout")
	}
	if _, err := probe.ParseRocmPIDList("No KFD PIDs currently running\n", "ERROR: something failed"); err == nil {
		t.Fatalf("expected error when stderr contains ERROR:")
	}
	if pids, err := probe.ParseRocmPIDList("No KFD PIDs currently running\n", ""); err != nil || len(pids) != 0 {
		t.Fatalf("idle rocm-smi: got pids=%v err=%v, want [], nil", pids, err)
	}
	rocm := "======= ROCm System Management Interface =======\nKFD process information:\nPID\tPROCESS NAME\tGPU(s)\tVRAM USED\n4242\tpython3\t1\t1024\n==== End ====\n"
	if pids, err := probe.ParseRocmPIDList(rocm, ""); err != nil || len(pids) != 1 {
		t.Fatalf("active rocm-smi: got pids=%v err=%v, want 1 pid, nil", pids, err)
	}
}
