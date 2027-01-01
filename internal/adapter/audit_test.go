package adapter

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestMain lets the test binary act as the adapter-cmd bridge process.
func TestMain(m *testing.M) {
	if os.Getenv("KARSI_TEST_BRIDGE") == "1" && len(os.Args) > 1 && os.Args[1] == "adapter-cmd" {
		if err := RunCmdAdapterCLI(os.Args[2:], os.Stdout); err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	dir, err := os.MkdirTemp("", "karsi-adapter-test-*")
	if err != nil {
		panic(err)
	}
	_ = os.Setenv("KARSI_GPU_LOCK_DIR", dir) // never wait for the GPU of a real campaign
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

type fixture struct {
	dir, src, spec string
}

func newFixture(t *testing.T, spec map[string]any) fixture {
	t.Helper()
	d := t.TempDir()
	f := fixture{dir: d, src: filepath.Join(d, "k.c"), spec: filepath.Join(d, "spec.json")}
	if _, ok := spec["bench_cmd"]; !ok {
		spec["bench_cmd"] = []string{"/bin/sh", "-c", "echo '[10.0]'"}
	}
	f.write(t, spec)
	if err := os.WriteFile(f.src, []byte("x\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return f
}

func (f fixture) write(t *testing.T, spec map[string]any) {
	t.Helper()
	b, _ := json.Marshal(spec)
	if err := os.WriteFile(f.spec, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// cli runs adapter-cmd in process.
func (f fixture) cli(action string, extra ...string) ([]byte, error) {
	var out bytes.Buffer
	args := []string{"--spec", f.spec, action, "--source", f.src, "--cache-dir", filepath.Join(f.dir, "cache")}
	err := RunCmdAdapterCLI(append(args, extra...), &out)
	return out.Bytes(), err
}

func (f fixture) single(t *testing.T, action string, extra ...string) (MeasureResult, error) {
	t.Helper()
	raw, err := f.cli(action, extra...)
	var res MeasureResult
	if err == nil {
		if jerr := json.Unmarshal(raw, &res); jerr != nil {
			t.Fatalf("bad JSON %q: %v", raw, jerr)
		}
	}
	return res, err
}

func (f fixture) runner(t *testing.T) *Runner {
	t.Helper()
	t.Setenv("KARSI_TEST_BRIDGE", "1")
	return &Runner{BridgeCmd: []string{os.Args[0], "adapter-cmd", "--spec", f.spec}}
}

func readPID(path string) int {
	for i := 0; i < 600; i++ {
		b, _ := os.ReadFile(path)
		if pid, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil && pid > 0 {
			return pid
		}
		time.Sleep(5 * time.Millisecond)
	}
	return 0
}

func requireDead(t *testing.T, pid int, within time.Duration) {
	t.Helper()
	if pid <= 0 {
		t.Fatal("step never started")
	}
	for end := time.Now().Add(within); time.Now().Before(end); time.Sleep(10 * time.Millisecond) {
		if errors.Is(syscall.Kill(pid, 0), syscall.ESRCH) {
			return
		}
	}
	_ = syscall.Kill(-pid, syscall.SIGKILL)
	t.Fatalf("step process %d survived", pid)
}

// sleeper returns a bench command that records its pid and hangs.
func sleeper(pidFile string) []string {
	return []string{"/bin/sh", "-c", "echo $$ > " + pidFile + "; exec sleep 30"}
}

func TestOuterTimeoutKillsStepGroup(t *testing.T) {
	pf := filepath.Join(t.TempDir(), "pid")
	f := newFixture(t, map[string]any{"bench_cmd": sleeper(pf), "timeout_sec": 60})
	_, err := f.runner(t).Measure(MeasureRequest{SourcePath: f.src, Samples: 1, TimingMode: "warm", Mode: "public", Monitor: "noop", Timeout: 2 * time.Second})
	if err == nil {
		t.Fatal("want timeout error")
	}
	requireDead(t, readPID(pf), 3*time.Second)
}

func testBridgeSignal(t *testing.T, sig syscall.Signal) {
	pf := filepath.Join(t.TempDir(), "pid")
	f := newFixture(t, map[string]any{"bench_cmd": sleeper(pf), "timeout_sec": 60})
	cmd := exec.Command(os.Args[0], "adapter-cmd", "--spec", f.spec, "measure", "--source", f.src, "--timing-mode", "warm")
	cmd.Env = append(os.Environ(), "KARSI_TEST_BRIDGE=1")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := readPID(pf)
	_ = cmd.Process.Signal(sig)
	_ = cmd.Wait()
	requireDead(t, pid, 3*time.Second)
}

func TestBridgeSIGTERMKillsStep(t *testing.T) { t.Parallel(); testBridgeSignal(t, syscall.SIGTERM) }
func TestBridgeSIGINTKillsStep(t *testing.T)  { t.Parallel(); testBridgeSignal(t, syscall.SIGINT) }
func TestBridgeSIGKILLKillsStep(t *testing.T) { t.Parallel(); testBridgeSignal(t, syscall.SIGKILL) }

func TestFailedReferenceIsNotReused(t *testing.T) {
	t.Parallel()
	flagFile := filepath.Join(t.TempDir(), "once")
	f := newFixture(t, map[string]any{
		"reference_cmd": []string{"/bin/sh", "-c", "if [ ! -f " + flagFile + " ]; then touch " + flagFile + "; printf PART > {ref_out}; exit 1; fi; printf FULL > {ref_out}"},
		"check_cmd":     []string{"/bin/sh", "-c", `test "$(cat {ref_out})" = FULL`},
	})
	if _, err := f.single(t, "preflight"); !errors.Is(err, ErrInfra) {
		t.Errorf("reference failure must be ErrInfra, got %v", err)
	}
	res, err := f.single(t, "preflight")
	if err != nil || !res.Correct {
		t.Fatalf("partial reference reused: correct=%v err=%v", res.Correct, err)
	}
}

func TestFailedMultiReferenceIsNotReused(t *testing.T) {
	t.Parallel()
	flagFile := filepath.Join(t.TempDir(), "once")
	f := newFixture(t, map[string]any{
		"reference_cmd": []string{"/bin/sh", "-c", "if [ ! -f " + flagFile + " ]; then touch " + flagFile + "; printf PART > {ref_out}; exit 1; fi; printf FULL > {ref_out}"},
		"check_cmd":     []string{"/bin/sh", "-c", `test "$(cat {ref_out})" = FULL`},
	})
	if _, err := f.cli("preflight-multi", "--cases", "1"); !errors.Is(err, ErrInfra) {
		t.Fatalf("first multi reference failure must be ErrInfra, got %v", err)
	}
	raw, err := f.cli("preflight-multi", "--cases", "1")
	if err != nil || !strings.Contains(string(raw), `"correct":true`) {
		t.Fatalf("partial reference reused: %s err=%v", raw, err)
	}
}

func TestMissingExecutablesAreInfra(t *testing.T) {
	t.Parallel()
	missing := []string{"/nonexistent/tool"}
	for _, key := range []string{"compile_cmd", "reference_cmd", "check_cmd", "sanitizer_cmd", "bench_cmd"} {
		f := newFixture(t, map[string]any{key: missing, "structured_errors": true})
		if _, err := f.single(t, "measure", "--timing-mode", "warm"); !errors.Is(err, ErrInfra) {
			t.Errorf("%s: want ErrInfra, got %v", key, err)
		}
	}
}

func TestInfraCrossesBridgeProcess(t *testing.T) {
	f := newFixture(t, map[string]any{"check_cmd": []string{"/nonexistent/checker"}})
	_, err := f.runner(t).Preflight(MeasureRequest{SourcePath: f.src, Mode: "public"})
	if !errors.Is(err, ErrInfra) || !errors.Is(err, ErrSetup) {
		t.Fatalf("a missing checker is a setup fault, got %v", err)
	}
	f = newFixture(t, map[string]any{"flush_cmd": []string{"/bin/sh", "-c", "exit 1"}, "reference_cmd": []string{"/bin/sh", "-c", "exit 1"}})
	_, err = f.runner(t).Preflight(MeasureRequest{SourcePath: f.src, Mode: "public"})
	if !errors.Is(err, ErrInfra) || errors.Is(err, ErrSetup) {
		t.Fatalf("a failing reference command may recover, got %v", err)
	}
}

func TestCheckTimeoutAndCrashStayCandidateFailures(t *testing.T) {
	t.Parallel()
	for name, cmd := range map[string]string{"timed out": "sleep 5", "segv": "kill -SEGV $$", "x127": "exit 127"} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			f := newFixture(t, map[string]any{"check_cmd": []string{"/bin/sh", "-c", cmd}, "timeout_sec": 1})
			res, err := f.single(t, "preflight")
			if err != nil || res.Correct {
				t.Fatalf("%q: want candidate failure, correct=%v err=%v", cmd, res.Correct, err)
			}
			if name == "timed out" && !strings.Contains(res.CheckStderr, name) {
				t.Errorf("diagnostic must say timed out: %q", res.CheckStderr)
			}
			if res.TimedOut != (name == "timed out") {
				t.Errorf("%q: TimedOut = %v", cmd, res.TimedOut)
			}
		})
	}
}

func TestCompileTimeoutIsReported(t *testing.T) {
	t.Parallel()
	spec := map[string]any{"compile_cmd": []string{"/bin/sh", "-c", "sleep 20"}, "structured_errors": true, "timeout_sec": 15, "compile_timeout_sec": 1}
	check := func(res MeasureResult, err error) {
		t.Helper()
		if err != nil || res.CompileOK == nil || *res.CompileOK || res.ErrorStage != "compile" {
			t.Fatalf("want a compile failure of the candidate, got %+v err=%v", res, err)
		}
		if !strings.Contains(res.CompileStderr, "compile step timed out after 1s") {
			t.Fatalf("the diagnostic must name the compile timeout: %q", res.CompileStderr)
		}
		// The same limit on the baseline can pass when the host is less busy, so the evaluation is tried again.
		if fault := ControlFault(1, res); !errors.Is(fault, ErrInfra) || errors.Is(fault, ErrSetup) {
			t.Fatalf("a baseline that ran into the limit: %v, want ErrInfra without ErrSetup", fault)
		}
		res.TimedOut = false
		if fault := ControlFault(1, res); !errors.Is(fault, ErrSetup) {
			t.Fatalf("a baseline that does not build: %v, want ErrSetup", fault)
		}
	}
	f := newFixture(t, spec)
	check(f.single(t, "preflight"))
	raw, err := f.cli("preflight-multi", "--cases", "1,2")
	var multi struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err == nil {
		err = json.Unmarshal(raw, &multi)
	}
	check(multi.Results["2"], err)
}

func TestResidentDiscardsStaleReply(t *testing.T) {
	t.Parallel()
	sh := filepath.Join(t.TempDir(), "w.sh")
	reply := func(id, us int) string {
		return fmt.Sprintf(`echo '{"id":%d,"ok":true,"result":{"median_us":%d,"correct":true}}'`, id, us)
	}
	script := "#!/bin/sh\nread l\n" + reply(1, 111) + "\n" + reply(1, 111) + "\nread l\n" + reply(2, 222) + "\nread l\n" + reply(9, 999) + "\nread l\n"
	if err := os.WriteFile(sh, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	w := &ResidentWorker{Cmd: []string{sh}, Timeout: 30 * time.Second}
	defer w.Close()
	for _, want := range []float64{111, 222} {
		m, err := w.Measure(MeasureRequest{SourcePath: sh, Case: 1})
		if err != nil || m.MedianUs == nil || *m.MedianUs != want {
			t.Fatalf("want %v, got %+v err=%v", want, m.MedianUs, err)
		}
	}
	if _, err := w.Measure(MeasureRequest{SourcePath: sh, Case: 3}); err == nil {
		t.Fatal("a reply for an unknown id must be an error")
	}
}

func lines(path string) int {
	b, _ := os.ReadFile(path)
	return strings.Count(string(b), "\n")
}

func TestCacheKeysCoverHarnessAndCommands(t *testing.T) {
	t.Parallel()
	d := t.TempDir()
	count := func(n string) string { return filepath.Join(d, n) }
	spec := map[string]any{
		"compile_cmd":   []string{"/bin/sh", "-c", "echo x >> " + count("compile") + "; cp {source} {artifact}"},
		"reference_cmd": []string{"/bin/sh", "-c", "echo v1 >> " + count("ref") + "; echo A > {ref_out}"},
		"check_cmd":     []string{"/bin/sh", "-c", "echo x >> " + count("check")},
		"harness_files": []string{"h.c"},
	}
	f := newFixture(t, spec)
	harness := filepath.Join(f.dir, "h.c")
	run := func() {
		if _, err := f.single(t, "preflight"); err != nil {
			t.Fatal(err)
		}
	}
	expect := func(step string, compile, ref, check int) {
		t.Helper()
		if c, r, k := lines(count("compile")), lines(count("ref")), lines(count("check")); c != compile || r != ref || k != check {
			t.Fatalf("%s: compile/ref/check=%d/%d/%d want %d/%d/%d", step, c, r, k, compile, ref, check)
		}
	}
	_ = os.WriteFile(harness, []byte("v1"), 0o644)
	run()
	run()
	expect("cached", 1, 1, 1)
	_ = os.WriteFile(harness, []byte("v2"), 0o644)
	run()
	expect("harness changed", 2, 2, 2)
	spec["reference_cmd"] = []string{"/bin/sh", "-c", "echo v2 >> " + count("ref") + "; echo B > {ref_out}"}
	f.write(t, spec)
	run()
	expect("reference_cmd changed", 2, 3, 3)
	spec["isolate_env"] = []string{"FOO=1"}
	f.write(t, spec)
	run()
	expect("isolate_env changed", 3, 4, 4)
}

func TestMultiCaseRunsConfiguredGuards(t *testing.T) {
	t.Parallel()
	d := t.TempDir()
	mark := func(n string) []string { return []string{"/bin/sh", "-c", "echo x >> " + filepath.Join(d, n)} }
	f := newFixture(t, map[string]any{
		"flush_cmd":               mark("flush"),
		"candidate_before_ref":    true,
		"candidate_preflight_cmd": mark("pre"),
		"bench_multi_cmd":         []string{"/bin/sh", "-c", `echo '{"cases":{"1":{"samples_us":[5],"pre_call_flushes":1},"2":{"samples_us":[6],"pre_call_flushes":1}}}'`},
	})
	raw, err := f.cli("measure-multi", "--cases", "1,2", "--samples", "3", "--timing-mode", "cold")
	if err != nil {
		t.Fatal(err)
	}
	if lines(filepath.Join(d, "pre")) != 2 || lines(filepath.Join(d, "flush")) != 3 {
		t.Fatalf("preflight=%d flush=%d want 2/3", lines(filepath.Join(d, "pre")), lines(filepath.Join(d, "flush")))
	}
	var env struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		t.Fatal(err)
	}
	if got := env.Results["2"]; len(got.SamplesUs) != 3 || got.ColdProtocol["pre_call_flushes"].(float64) != 3 {
		t.Fatalf("bad flushed samples: %+v", got)
	}
	f.write(t, map[string]any{"min_free_mem_mb": 1 << 30, "bench_cmd": []string{"true"}, "bench_multi_cmd": []string{"true"}})
	if _, err := f.cli("preflight-multi", "--cases", "1"); err == nil || !strings.Contains(err.Error(), "host guard") {
		t.Fatalf("host guard not applied: %v", err)
	}
}

func TestMultiWithoutBenchMultiCmdDoesNotPanic(t *testing.T) {
	t.Parallel()
	f := newFixture(t, map[string]any{"check_multi_cmd": []string{"true"}})
	raw, err := f.cli("measure-multi", "--cases", "1,2", "--timing-mode", "warm")
	if err != nil || !strings.Contains(string(raw), `"samples_us":[10]`) {
		t.Fatalf("err=%v out=%s", err, raw)
	}
}

func TestMissingOracleOutputDoesNotPass(t *testing.T) {
	t.Parallel()
	for _, cmd := range []string{"true {oracle_out}", ": > {oracle_out}"} {
		f := newFixture(t, map[string]any{"check_cmd": []string{"/bin/sh", "-c", cmd}})
		if res, err := f.single(t, "preflight"); !errors.Is(err, ErrInfra) {
			t.Errorf("%q single: correct=%v err=%v", cmd, res.Correct, err)
		}
		if raw, err := f.cli("preflight-multi", "--cases", "1"); !errors.Is(err, ErrInfra) {
			t.Errorf("%q multi: out=%s err=%v", cmd, raw, err)
		}
	}
	f := newFixture(t, map[string]any{"check_multi_cmd": []string{"true", "{oracle_out}"}})
	if _, err := f.cli("preflight-multi", "--cases", "1"); !errors.Is(err, ErrInfra) {
		t.Errorf("check_multi_cmd with {oracle_out} must be a config error: %v", err)
	}
}

func TestMultiCasePublishesOraclePath(t *testing.T) {
	t.Parallel()
	checkLog := filepath.Join(t.TempDir(), "checks.log")
	f := newFixture(t, map[string]any{"check_cmd": []string{"/bin/sh", "-c", "echo x >> " + checkLog + "; echo {case} > {oracle_out}"}})
	var firstA, firstB string
	for i := 0; i < 2; i++ { // second pass hits the check stamp
		raw, err := f.cli("preflight-multi", "--cases", "1,2")
		if err != nil {
			t.Fatal(err)
		}
		var env struct {
			Results map[string]MeasureResult `json:"results"`
		}
		if err := json.Unmarshal(raw, &env); err != nil {
			t.Fatalf("pass %d: unmarshal: %v", i, err)
		}
		a, b := env.Results["1"].OracleOutPath, env.Results["2"].OracleOutPath
		if a == "" || b == "" || a == b {
			t.Fatalf("pass %d: oracle paths %q %q", i, a, b)
		}
		if i == 0 {
			firstA, firstB = a, b
			if got := lines(checkLog); got != 2 {
				t.Fatalf("pass 0: expected 2 check invocations, got %d", got)
			}
		} else {
			if got := lines(checkLog); got != 2 {
				t.Fatalf("pass 1: expected check cache hit (still 2 invocations), got %d", got)
			}
			if a != firstA || b != firstB {
				t.Fatalf("pass 1: expected cached oracle paths (%q, %q), got (%q, %q)", firstA, firstB, a, b)
			}
		}
	}
}

func TestMultiCaseColdPerCaseFlushesEachCase(t *testing.T) {
	t.Parallel()
	d := t.TempDir()
	flushLog := filepath.Join(d, "flushes")
	f := newFixture(t, map[string]any{
		"check_multi_cmd": []string{"true"},
		"flush_cmd":       []string{"/bin/sh", "-c", "echo f >> " + flushLog},
	})
	raw, err := f.cli("measure-multi", "--cases", "1,2", "--timing-mode", "cold", "--samples", "3", "--flush-bytes", "1024")
	if err != nil {
		t.Fatal(err)
	}
	if got := lines(flushLog); got != 6 {
		t.Fatalf("2 cases x 3 samples must execute 6 flushes, got %d", got)
	}
	var env struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		t.Fatal(err)
	}
	for _, cid := range []string{"1", "2"} {
		if fl := env.Results[cid].ColdProtocol["pre_call_flushes"]; fl != float64(3) {
			t.Fatalf("case %s expected pre_call_flushes=3, got %v", cid, fl)
		}
	}
}

func TestMultiCaseColdBatchedRequiresPerCaseFlushProof(t *testing.T) {
	t.Parallel()
	d := t.TempDir()
	flushLog := filepath.Join(d, "flushes")
	f := newFixture(t, map[string]any{
		"check_multi_cmd": []string{"true"},
		"flush_cmd":       []string{"/bin/sh", "-c", "echo f >> " + flushLog},
		"bench_multi_cmd": []string{"/bin/sh", "-c", `echo '{"cases":{"1":{"samples_us":[5]},"2":{"samples_us":[6]}}}'`},
	})
	raw, err := f.cli("measure-multi", "--cases", "1,2", "--timing-mode", "cold", "--samples", "3", "--flush-bytes", "1024")
	if err != nil {
		t.Fatal(err)
	}
	var env struct {
		Results map[string]MeasureResult `json:"results"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		t.Fatal(err)
	}
	for _, cid := range []string{"1", "2"} {
		if fl := env.Results[cid].ColdProtocol["pre_call_flushes"]; fl != float64(0) {
			t.Fatalf("case %s without per-call proof must report pre_call_flushes=0, got %v", cid, fl)
		}
	}
}
