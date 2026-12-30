package funnel

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

var funnelTestDir string

// TestMain lets the test binary act as the adapter-cmd bridge process.
func TestMain(m *testing.M) {
	if os.Getenv("KARSI_TEST_BRIDGE") == "1" && len(os.Args) > 1 && os.Args[1] == "adapter-cmd" {
		if err := adapter.RunCmdAdapterCLI(os.Args[2:], os.Stdout); err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	dir, err := os.MkdirTemp("", "karsi-funnel-test-*")
	if err != nil {
		panic(err)
	}
	funnelTestDir = dir
	_ = os.Setenv("KARSI_GPU_LOCK_DIR", filepath.Join(dir, "locks"))
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

// auditScreen builds a T1-only screen over a shell adapter. The control source holds "control".
func auditScreen(t *testing.T, spec map[string]any) ScreenConfig {
	t.Helper()
	t.Setenv("KARSI_TEST_BRIDGE", "1")
	d := t.TempDir()
	if _, ok := spec["bench_cmd"]; !ok {
		spec["bench_cmd"] = []string{"/bin/sh", "-c", "echo '[10.0]'"}
	}
	b, _ := json.Marshal(spec)
	write := func(name, body string) string {
		p := filepath.Join(d, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	specPath := write("spec.json", string(b))
	return ScreenConfig{
		ControlPath:   write("control.c", "control"),
		CandidatePath: write("cand.c", "candidate"),
		Cases:         []int{1},
		Adapter:       &adapter.Runner{BridgeCmd: []string{os.Args[0], "adapter-cmd", "--spec", specPath}},
		SkipT0:        true,
		T1Only:        true,
		TimingMode:    "warm",
		OutputDir:     filepath.Join(d, "out"),
	}
}

func withMemory(t *testing.T, cfg *ScreenConfig) string {
	t.Helper()
	c, err := verify.NewClient("")
	if err != nil {
		t.Skip("karsi-verify unavailable:", err)
	}
	t.Cleanup(func() { c.Close() })
	dir := filepath.Join(t.TempDir(), "mem")
	st, err := memory.Open(dir, c)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	cfg.Verifier, cfg.MemoryStore = c, st
	cfg.EpisodeID = "ep-audit"
	return dir
}

func TestControlFailureIsInfraAndUnrecorded(t *testing.T) {
	failControl := []string{"/bin/sh", "-c", `test "$(cat {source})" != control`}
	for name, spec := range map[string]map[string]any{
		"check":   {"check_cmd": failControl, "structured_errors": true},
		"compile": {"compile_cmd": []string{"/bin/sh", "-c", `test "$(cat {source})" != control && cp {source} {artifact}`}, "structured_errors": true},
		"bench":   {"bench_cmd": []string{"/bin/sh", "-c", `test "$(cat {source})" != control && echo '[1]'`}},
	} {
		cfg := auditScreen(t, spec)
		cfg.CacheFile = filepath.Join(t.TempDir(), "baseline.json")
		withMemory(t, &cfg)
		rep, err := RunScreen(cfg)
		if !errors.Is(err, adapter.ErrInfra) {
			t.Errorf("%s: want ErrInfra, got stage=%s err=%v", name, rep.StageReached, err)
		}
		if rep.EpisodeRecorded != "" {
			t.Errorf("%s: episode recorded for an infrastructure failure", name)
		}
		if b, _ := os.ReadFile(cfg.CacheFile); strings.Contains(string(b), "median_us") {
			t.Errorf("%s: broken control cached: %s", name, b)
		}
	}
}

func TestMissingCheckerIsInfraAndUnrecorded(t *testing.T) {
	cfg := auditScreen(t, map[string]any{"check_cmd": []string{"/nonexistent/checker"}, "structured_errors": true})
	withMemory(t, &cfg)
	rep, err := RunScreen(cfg)
	if !errors.Is(err, adapter.ErrInfra) || rep.EpisodeRecorded != "" {
		t.Fatalf("err=%v episode=%q", err, rep.EpisodeRecorded)
	}
}

func readPid(path string) int {
	for i := 0; i < 250; i++ {
		b, _ := os.ReadFile(path)
		if pid, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil && pid > 0 {
			return pid
		}
		time.Sleep(20 * time.Millisecond)
	}
	return 0
}

func TestScreenCancelStopsProcesses(t *testing.T) {
	pf := filepath.Join(t.TempDir(), "pid")
	cfg := auditScreen(t, map[string]any{"bench_cmd": []string{"/bin/sh", "-c", "echo $$ > " + pf + "; exec sleep 8"}})
	ctx, cancel := context.WithCancel(context.Background())
	cfg.Ctx = ctx
	done := make(chan error, 1)
	go func() {
		_, err := RunScreen(cfg)
		done <- err
	}()
	pid := readPid(pf)
	start := time.Now()
	cancel()
	err := <-done
	if !errors.Is(err, context.Canceled) || time.Since(start) > 5*time.Second {
		t.Fatalf("err=%v after %v", err, time.Since(start))
	}
	if pid <= 0 {
		t.Fatal("bench never started")
	}
	reaped := false
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(10 * time.Millisecond) {
		if errors.Is(syscall.Kill(pid, 0), syscall.ESRCH) {
			reaped = true
			break
		}
	}
	if !reaped {
		_ = syscall.Kill(pid, syscall.SIGKILL)
		t.Fatalf("bench %d survived", pid)
	}
}

func TestScreensOnOneDeviceTakeTurns(t *testing.T) {
	t.Setenv("KARSI_GPU_LOCK_DIR", t.TempDir())
	busy := filepath.Join(t.TempDir(), "busy")
	bench := []string{"/bin/sh", "-c", "mkdir " + busy + " || exit 1; sleep 0.08; rmdir " + busy + "; echo '[10]'"}
	cfgs := []ScreenConfig{auditScreen(t, map[string]any{"bench_cmd": bench}), auditScreen(t, map[string]any{"bench_cmd": bench})}
	var wg sync.WaitGroup
	errs := make([]error, len(cfgs))
	for i := range cfgs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, errs[i] = RunScreen(cfgs[i])
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			t.Fatalf("screens overlapped on one device: %v", err)
		}
	}
}

// The control passes T1 and breaks in T2: that must not count against the candidate.
func TestControlFailureDuringT2IsInfra(t *testing.T) {
	mark := filepath.Join(t.TempDir(), "seen")
	cfg := auditScreen(t, map[string]any{"bench_cmd": []string{"/bin/sh", "-c",
		`if [ "$(cat {source})" = control ]; then [ -e ` + mark + ` ] && exit 1; : > ` + mark + `; fi; echo '[10]'`}})
	cfg.T1Only = false
	withMemory(t, &cfg)
	rep, err := RunScreen(cfg)
	if !errors.Is(err, adapter.ErrInfra) || rep.EpisodeRecorded != "" {
		t.Fatalf("err=%v episode=%q", err, rep.EpisodeRecorded)
	}
}
