package probe

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestHostProbeMockAndFailClosed(t *testing.T) {
	t.Setenv("KARSI_MOCK_FREE_MEM_MB", "1024")
	t.Setenv("KARSI_MOCK_RUNNABLE_PROCS", "2")

	pass := CheckHost(HostConfig{MinFreeMemMB: 512, MaxRunnableProcs: 4})
	if !pass.Passed() || pass.Coverage != CoverageComplete {
		t.Fatalf("expected pass+complete, got %+v", pass)
	}

	fail := CheckHost(HostConfig{MinFreeMemMB: 2048, MaxRunnableProcs: 4})
	if fail.Passed() || fail.Status != StatusFail {
		t.Fatalf("expected fail on low mem, got %+v", fail)
	}
}

func TestGPUProbeMockAndRegistryPreflight(t *testing.T) {
	t.Setenv("KARSI_MOCK_GPU_UTIL", "12")
	db, err := store.Open(filepath.Join(t.TempDir(), "probe.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	gp, err := NewGPUProbe(GPUConfig{Backend: "mock", DeviceIndex: 0, MaxUtilPct: 50})
	if err != nil {
		t.Fatalf("NewGPUProbe: %v", err)
	}
	reg := NewRegistry().WithStore(db)
	reg.Register(gp)
	reg.Register(NewFuncProbe("ok-fn", KindEndpoint, func(_ context.Context) Report {
		return Report{Status: StatusPass, Metrics: map[string]any{"ok": true}}
	}))

	ctx := context.Background()
	reps, err := reg.Preflight(ctx, "gpu-0", "ok-fn")
	if err != nil || len(reps) != 2 {
		t.Fatalf("expected preflight pass, got reps=%d err=%v", len(reps), err)
	}

	// Unregistered probe must fail closed.
	if _, err := reg.Preflight(ctx, "missing"); err == nil {
		t.Fatalf("expected error for unregistered probe")
	}

	// High GPU util must fail preflight.
	t.Setenv("KARSI_MOCK_GPU_UTIL", "95")
	if _, err := reg.Preflight(ctx, "gpu-0"); err == nil {
		t.Fatalf("expected preflight failure on high GPU util")
	}

	evs, err := db.ListProbeEvents(ctx, "", 10)
	if err != nil {
		t.Fatalf("ListProbeEvents: %v", err)
	}
	if len(evs) != 3 {
		t.Fatalf("expected 3 persisted probe events, got %d", len(evs))
	}
}

func TestRegistryConcurrentRunRace(t *testing.T) {
	reg := NewRegistry()
	reg.Register(NewFuncProbe("p1", KindHost, func(_ context.Context) Report {
		return Report{Status: StatusPass}
	}))
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = reg.RunAll(context.Background())
		}()
	}
	wg.Wait()
}

func TestLivenessProbeLocal(t *testing.T) {
	dir := t.TempDir()
	p := LivenessProbe{Config: LivenessConfig{Transport: "local", LocalDir: dir}}
	st, err := p.Inspect(context.Background())
	if err != nil || st.State != "PREPARED" {
		t.Fatalf("expected PREPARED, got %+v err=%v", st, err)
	}
	if err := os.WriteFile(filepath.Join(dir, "exit_code"), []byte("0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	st, err = p.Inspect(context.Background())
	if err != nil || st.State != "SUCCEEDED" || st.ExitCode == nil || *st.ExitCode != 0 {
		t.Fatalf("expected SUCCEEDED(0), got %+v err=%v", st, err)
	}
}
