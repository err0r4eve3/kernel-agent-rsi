package adapter

import (
	"bytes"
	"encoding/json"
	"errors"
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
	t.Parallel()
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
		Timeout: 250 * time.Millisecond,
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
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
		if errors.Is(syscall.Kill(gpid, 0), syscall.ESRCH) {
			return
		}
	}
	_ = syscall.Kill(gpid, syscall.SIGKILL)
	t.Fatalf("orphan grandchild pid %d survived adapter timeout", gpid)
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
	pRef, err := os.ReadFile(refPID)
	if err != nil {
		t.Fatalf("read ref PID file: %v", err)
	}
	pChk, err := os.ReadFile(chkPID)
	if err != nil {
		t.Fatalf("read check PID file: %v", err)
	}
	refStr, chkStr := strings.TrimSpace(string(pRef)), strings.TrimSpace(string(pChk))
	if refStr == "" || chkStr == "" || refStr == chkStr {
		t.Fatalf("expected non-empty distinct PIDs for reference (%q) and check (%q)", refStr, chkStr)
	}
}

func TestCmdAdapterRejectsMissingArtifact(t *testing.T) {
	tmp := t.TempDir()
	src := filepath.Join(tmp, "cand.cu")
	_ = os.WriteFile(src, []byte("// mock\n"), 0o644)
	specPath := filepath.Join(tmp, "spec.json")
	spec := CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "true"}, // exits 0 but emits no artifact
		BenchCmd:   []string{"/bin/sh", "-c", "printf '[10.0, 10.1]\\n'"},
	}
	sb, _ := json.Marshal(spec)
	_ = os.WriteFile(specPath, sb, 0o644)

	var out bytes.Buffer
	err := RunCmdAdapterCLI([]string{
		"--spec", specPath, "preflight",
		"--source", src, "--case", "1",
		"--cache-dir", filepath.Join(tmp, "cache"),
	}, &out)
	if err == nil || !strings.Contains(err.Error(), "did not produce artifact") {
		t.Fatalf("expected missing artifact error, got: %v", err)
	}
}

func TestCmdAdapterColdFlushProofNotFabricated(t *testing.T) {
	tmp := t.TempDir()
	src := filepath.Join(tmp, "cand.cu")
	_ = os.WriteFile(src, []byte("// mock\n"), 0o644)

	// 1. No flush_cmd and bench_cmd prints bare array -> pre_call_flushes MUST be 0.
	spec1Path := filepath.Join(tmp, "spec1.json")
	spec1 := CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", "printf '[12.0, 12.1, 12.2]\\n'"},
	}
	b1, _ := json.Marshal(spec1)
	_ = os.WriteFile(spec1Path, b1, 0o644)

	var out1 bytes.Buffer
	if err := RunCmdAdapterCLI([]string{
		"--spec", spec1Path, "measure",
		"--source", src, "--case", "1", "--samples", "3", "--timing-mode", "cold",
		"--cache-dir", filepath.Join(tmp, "c1"),
	}, &out1); err != nil {
		t.Fatalf("measure spec1 failed: %v", err)
	}
	var res1 MeasureResult
	if err := json.Unmarshal(out1.Bytes(), &res1); err != nil {
		t.Fatalf("unmarshal res1: %v", err)
	}
	if got := res1.ColdProtocol["pre_call_flushes"].(float64); got != 0 {
		t.Fatalf("expected pre_call_flushes=0 without flush proof, got %v", got)
	}

	// 2. bench_cmd explicitly reports pre_call_flushes in JSON object -> preserved.
	spec2Path := filepath.Join(tmp, "spec2.json")
	spec2 := CmdAdapterSpec{
		BenchCmd: []string{"/bin/sh", "-c", `printf '{"samples_us":[12.0,12.1],"pre_call_flushes":2,"native_signature":"sig-real"}\n'`},
	}
	b2, _ := json.Marshal(spec2)
	_ = os.WriteFile(spec2Path, b2, 0o644)

	var out2 bytes.Buffer
	if err := RunCmdAdapterCLI([]string{
		"--spec", spec2Path, "measure",
		"--source", src, "--case", "1", "--samples", "2", "--timing-mode", "cold",
		"--cache-dir", filepath.Join(tmp, "c2"),
	}, &out2); err != nil {
		t.Fatalf("measure spec2 failed: %v", err)
	}
	var res2 MeasureResult
	if err := json.Unmarshal(out2.Bytes(), &res2); err != nil {
		t.Fatalf("unmarshal res2: %v", err)
	}
	if got := res2.ColdProtocol["pre_call_flushes"].(float64); got != 2 {
		t.Fatalf("expected pre_call_flushes=2 from bench proof, got %v", got)
	}
	if res2.NativeSignature == nil || *res2.NativeSignature != "sig-real" {
		t.Fatalf("expected native_signature=sig-real, got %v", res2.NativeSignature)
	}
}

func TestHostGuardMock(t *testing.T) {
	t.Setenv("KARSI_MOCK_FREE_MEM_MB", "4096")
	t.Setenv("KARSI_MOCK_RUNNABLE_PROCS", "12")
	ok := CheckHostGuard(HostGuardConfig{MinFreeMemMB: 2048, MaxRunnableProcs: 50})
	if !ok.Passed || ok.Coverage != "complete" {
		t.Fatalf("expected pass complete, got %+v", ok)
	}

	t.Setenv("KARSI_MOCK_FREE_MEM_MB", "512")
	t.Setenv("KARSI_MOCK_RUNNABLE_PROCS", "80")
	bad := CheckHostGuard(HostGuardConfig{MinFreeMemMB: 2048, MaxRunnableProcs: 50})
	if bad.Passed || len(bad.Reasons) != 2 {
		t.Fatalf("expected 2 failures, got %+v", bad)
	}
}

func TestCmdAdapterCompileCacheSanitizerAndStructuredError(t *testing.T) {
	tmp := t.TempDir()
	src := filepath.Join(tmp, "k.cu")
	_ = os.WriteFile(src, []byte("// kernel v1\n"), 0o644)
	countFile := filepath.Join(tmp, "compile.count")
	specPath := filepath.Join(tmp, "spec.json")
	cacheDir := filepath.Join(tmp, "cache")

	spec := CmdAdapterSpec{
		CompileCmd:       []string{"/bin/sh", "-c", "echo x >> \"$1\"; cp \"$2\" \"$3\"", "sh", countFile, "{source}", "{artifact}"},
		CheckCmd:         []string{"/bin/sh", "-c", "echo check_ok"},
		BenchCmd:         []string{"/bin/sh", "-c", "printf '[10.0, 10.1]\\n'"},
		StructuredErrors: true,
	}
	sb, _ := json.Marshal(spec)
	_ = os.WriteFile(specPath, sb, 0o644)

	for i := 0; i < 3; i++ {
		var out bytes.Buffer
		if err := RunCmdAdapterCLI([]string{
			"--spec", specPath, "measure",
			"--source", src, "--case", "1", "--timing-mode", "warm",
			"--cache-dir", cacheDir,
		}, &out); err != nil {
			t.Fatalf("run %d failed: %v", i, err)
		}
		var res MeasureResult
		if err := json.Unmarshal(out.Bytes(), &res); err != nil {
			t.Fatalf("decode run %d: %v", i, err)
		}
		if i > 0 && !res.ArtifactReused {
			t.Fatalf("expected artifact_reused=true on run %d, got %+v", i, res)
		}
	}
	cntBytes, err := os.ReadFile(countFile)
	if err != nil {
		t.Fatalf("read compile.count: %v", err)
	}
	if lines := len(strings.Fields(string(cntBytes))); lines != 1 {
		t.Fatalf("expected compile_cmd invoked once across 3 runs, got %d (raw=%q)", lines, string(cntBytes))
	}

	// Sanitizer failure marks correct=false with error_stage=sanitizer.
	sanSpec := CmdAdapterSpec{
		CheckCmd:     []string{"/bin/sh", "-c", "exit 0"},
		SanitizerCmd: []string{"/bin/sh", "-c", "echo 'ERROR SUMMARY: 1 errors' >&2; exit 1"},
		BenchCmd:     []string{"/bin/sh", "-c", "printf '[10.0]\\n'"},
	}
	ssb, _ := json.Marshal(sanSpec)
	sanPath := filepath.Join(tmp, "san.json")
	_ = os.WriteFile(sanPath, ssb, 0o644)
	var sout bytes.Buffer
	if err := RunCmdAdapterCLI([]string{"--spec", sanPath, "preflight", "--source", src, "--case", "1"}, &sout); err != nil {
		t.Fatalf("sanitizer preflight failed: %v", err)
	}
	var sres MeasureResult
	_ = json.Unmarshal(sout.Bytes(), &sres)
	if sres.Correct || sres.ErrorStage != "sanitizer" || !strings.Contains(sres.SanitizerStderr, "ERROR SUMMARY") {
		t.Fatalf("unexpected sanitizer result: %+v", sres)
	}

	// Structured compile failure returns JSON instead of crashing.
	badSpec := CmdAdapterSpec{
		CompileCmd:       []string{"/bin/sh", "-c", "echo 'ptxas info : Used 168 registers, 4096 bytes smem, 32 bytes lmem, 16 bytes spill stores, 16 bytes spill loads' >&2; exit 2"},
		BenchCmd:         []string{"/bin/sh", "-c", "printf '[10.0]\\n'"},
		StructuredErrors: true,
	}
	bsb, _ := json.Marshal(badSpec)
	badPath := filepath.Join(tmp, "bad.json")
	_ = os.WriteFile(badPath, bsb, 0o644)
	var bout bytes.Buffer
	if err := RunCmdAdapterCLI([]string{"--spec", badPath, "measure", "--source", src, "--case", "1", "--timing-mode", "warm"}, &bout); err != nil {
		t.Fatalf("expected structured JSON error, got %v", err)
	}
	var bres MeasureResult
	_ = json.Unmarshal(bout.Bytes(), &bres)
	if bres.Correct || bres.CompileOK == nil || *bres.CompileOK || bres.ErrorStage != "compile" || bres.PtxasRaw == "" {
		t.Fatalf("unexpected structured compile error: %+v", bres)
	}
}

func TestResidentWorkerRoundtrip(t *testing.T) {
	w := &ResidentWorker{
		Cmd:     []string{"/bin/sh", "-c", `while IFS= read -r line; do id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p'); printf '{"id":%s,"ok":true,"result":{"source_sha256":"abc","native_signature":"sig","correct":true,"samples_us":[9.5,9.6],"median_us":9.55,"cold_protocol":null,"environment_protocol":null,"cache_dir":""}}\n' "$id"; done`},
		Timeout: 3 * time.Second,
	}
	defer w.Close()
	for i := 0; i < 2; i++ {
		res, err := w.Measure(MeasureRequest{SourcePath: "k.cu", Case: i + 1})
		if err != nil || res.MedianUs == nil || *res.MedianUs != 9.55 {
			t.Fatalf("resident measure %d failed: %+v err=%v", i, res, err)
		}
	}
}

func TestCmdAdapterSandboxWrapsBenchAndExpandsVars(t *testing.T) {
	tmp := t.TempDir()
	src := filepath.Join(tmp, "k.cu")
	_ = os.WriteFile(src, []byte("// kernel\n"), 0o644)
	logPath := filepath.Join(tmp, "sandbox.log")
	wrapper := filepath.Join(tmp, "wrap.sh")
	wrapBody := "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '" + logPath + "'\nshift\nexec \"$@\"\n"
	if err := os.WriteFile(wrapper, []byte(wrapBody), 0o755); err != nil {
		t.Fatal(err)
	}

	cacheDir := filepath.Join(tmp, "cache")
	spec := CmdAdapterSpec{
		SandboxWrapper: []string{"/bin/sh", wrapper, "{cache_dir}"},
		CompileCmd:     []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		ReferenceCmd:   []string{"/bin/sh", "-c", "echo ok > \"$1\"", "sh", "{ref_out}"},
		CheckCmd:       []string{"/bin/sh", "-c", "echo check_tag; test -f \"$1\"", "sh", "{ref_out}"},
		CheckMultiCmd:  []string{"/bin/sh", "-c", "echo check_multi_tag"},
		SanitizerCmd:   []string{"/bin/sh", "-c", "echo san_tag"},
		FlushCmd:       []string{"/bin/sh", "-c", "echo flush_tag"},
		BenchCmd:       []string{"/bin/sh", "-c", "echo bench_tag >&2; printf '[11.0]\\n'"},
		BenchMultiCmd:  []string{"/bin/sh", "-c", "echo bench_multi_tag >&2; printf '{\"cases\":{\"1\":{\"samples_us\":[11.0],\"pre_call_flushes\":1},\"2\":{\"samples_us\":[12.0],\"pre_call_flushes\":1}}}\\n'"},
		TimeoutSec:     10,
	}
	specPath := filepath.Join(tmp, "spec.json")
	sb, _ := json.Marshal(spec)
	_ = os.WriteFile(specPath, sb, 0o644)

	var out bytes.Buffer
	if err := RunCmdAdapterCLI([]string{
		"--spec", specPath, "measure",
		"--source", src, "--case", "1", "--samples", "2", "--timing-mode", "cold",
		"--cache-dir", cacheDir,
	}, &out); err != nil {
		t.Fatalf("measure failed: %v", err)
	}

	var mout bytes.Buffer
	if err := RunCmdAdapterCLI([]string{
		"--spec", specPath, "measure-multi",
		"--source", src, "--cases", "1,2", "--samples", "1", "--timing-mode", "cold",
		"--cache-dir", filepath.Join(tmp, "cache-multi"),
	}, &mout); err != nil {
		t.Fatalf("measure-multi failed: %v", err)
	}

	logBytes, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatalf("read sandbox log: %v", err)
	}
	logText := string(logBytes)
	if strings.Contains(logText, "{cache_dir}") {
		t.Fatalf("sandbox_wrapper did not expand {cache_dir}:\n%s", logText)
	}
	if !strings.Contains(logText, cacheDir) {
		t.Fatalf("expected expanded cache_dir %q in sandbox log:\n%s", cacheDir, logText)
	}
	for _, marker := range []string{"check_tag", "san_tag", "flush_tag", "bench_tag", "check_multi_tag", "bench_multi_tag"} {
		if !strings.Contains(logText, marker) {
			t.Fatalf("expected stage %q to run through sandbox_wrapper, log:\n%s", marker, logText)
		}
	}
}

func TestCmdAdapterMultiRunsSanitizer(t *testing.T) {
	tmp := t.TempDir()
	src := filepath.Join(tmp, "k.cu")
	_ = os.WriteFile(src, []byte("// kernel\n"), 0o644)
	cacheDir := filepath.Join(tmp, "cache")
	spec := CmdAdapterSpec{
		CompileCmd:    []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		CheckMultiCmd: []string{"/bin/sh", "-c", "exit 0"},
		SanitizerCmd:  []string{"/bin/sh", "-c", "if [ \"$1\" = \"2\" ]; then echo 'ERROR SUMMARY: 1 errors' >&2; exit 1; fi; exit 0", "sh", "{case}"},
		BenchMultiCmd: []string{"/bin/sh", "-c", "printf '{\"cases\":{\"1\":{\"samples_us\":[10.0]},\"2\":{\"samples_us\":[10.0]}}}\\n'"},
		TimeoutSec:    10,
	}
	specPath := filepath.Join(tmp, "spec.json")
	sb, _ := json.Marshal(spec)
	_ = os.WriteFile(specPath, sb, 0o644)

	var pout bytes.Buffer
	if err := RunCmdAdapterCLI([]string{
		"--spec", specPath, "preflight-multi",
		"--source", src, "--cases", "1,2",
		"--cache-dir", cacheDir,
	}, &pout); err != nil {
		t.Fatalf("preflight-multi failed: %v", err)
	}
	var pres struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(pout.Bytes(), &pres); err != nil {
		t.Fatalf("decode preflight-multi: %v", err)
	}
	r1 := pres.Results["1"]
	r2 := pres.Results["2"]
	if !r1.Correct || r1.SanitizerPassed == nil || !*r1.SanitizerPassed {
		t.Fatalf("expected case 1 to pass sanitizer, got %+v", r1)
	}
	if r2.Correct || r2.ErrorStage != "sanitizer" || r2.SanitizerPassed == nil || *r2.SanitizerPassed || !strings.Contains(r2.SanitizerStderr, "ERROR SUMMARY") {
		t.Fatalf("expected case 2 sanitizer failure, got %+v", r2)
	}
	matches, _ := filepath.Glob(filepath.Join(evalStateDirFor(cacheDir), "check-*.ok"))
	if len(matches) != 1 {
		t.Fatalf("expected exactly 1 .ok stamp (only passing case 1), got %v", matches)
	}

	var mout bytes.Buffer
	if err := RunCmdAdapterCLI([]string{
		"--spec", specPath, "measure-multi",
		"--source", src, "--cases", "1,2", "--timing-mode", "warm",
		"--cache-dir", cacheDir,
	}, &mout); err != nil {
		t.Fatalf("measure-multi failed: %v", err)
	}
	var mres struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(mout.Bytes(), &mres); err != nil {
		t.Fatalf("decode measure-multi: %v", err)
	}
	if !mres.Results["1"].CheckCached || mres.Results["1"].SanitizerPassed == nil || !*mres.Results["1"].SanitizerPassed {
		t.Fatalf("expected case 1 check cached + sanitizer passed, got %+v", mres.Results["1"])
	}
	if mres.Results["2"].Correct || mres.Results["2"].ErrorStage != "sanitizer" || mres.Results["2"].SanitizerPassed == nil || *mres.Results["2"].SanitizerPassed {
		t.Fatalf("expected case 2 measure-multi sanitizer failure, got %+v", mres.Results["2"])
	}
}

func TestBuildEnvExpandsIsolateEnvAndInjectsWarmupSeedOffset(t *testing.T) {
	dev := 2
	exec := &cmdExec{
		cmdFlags: cmdFlags{deviceIndex: &dev},
		spec: CmdAdapterSpec{
			IsolateEnv: []string{
				"TRITON_CACHE_DIR={cache_dir}",
				"CUSTOM_DEV={device_index}",
			},
		},
		specPath:  "/tmp/spec/adapter-spec.json",
		workCache: "/tmp/work-cache",
	}
	exec.buildEnv(256)
	envMap := map[string]string{}
	for _, kv := range exec.env {
		if i := strings.IndexByte(kv, '='); i > 0 {
			envMap[kv[:i]] = kv[i+1:]
		}
	}
	if envMap["TRITON_CACHE_DIR"] != "/tmp/work-cache" {
		t.Fatalf("expected TRITON_CACHE_DIR expanded, got %q", envMap["TRITON_CACHE_DIR"])
	}
	if envMap["CUSTOM_DEV"] != "2" {
		t.Fatalf("expected CUSTOM_DEV expanded to 2, got %q", envMap["CUSTOM_DEV"])
	}
	if envMap[EnvWarmupSeedOffset] != "31337" {
		t.Fatalf("expected %s=31337, got %q", EnvWarmupSeedOffset, envMap[EnvWarmupSeedOffset])
	}
}
