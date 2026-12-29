package probe

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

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
	reg.Register(NewFuncProbe("ok-fn", KindEnvironment, func(_ context.Context) Report {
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
	var calls int64
	reg.Register(NewFuncProbe("p1", KindHost, func(_ context.Context) Report {
		atomic.AddInt64(&calls, 1)
		return Report{Status: StatusPass}
	}))
	const workers = 8
	errs := make(chan string, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			reps := reg.RunAll(context.Background())
			if len(reps) != 1 || reps[0].ProbeID != "p1" || reps[0].Status != StatusPass {
				errs <- fmt.Sprintf("unexpected RunAll reports: %+v", reps)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Fatal(msg)
	}
	if got := atomic.LoadInt64(&calls); got != workers {
		t.Fatalf("expected %d probe invocations, got %d", workers, got)
	}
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

func TestMxSmiExclusiveParsers(t *testing.T) {
	if pids, err := ParseMxSmiPIDList("No running processes found\n", ""); err != nil || len(pids) != 0 {
		t.Fatalf("expected 0 pids, got %d err=%v", len(pids), err)
	}
	if _, err := ParseMxSmiPIDList("", "ERROR: driver not initialized"); err == nil {
		t.Fatalf("expected error on driver failure")
	}
	table := "+-----+-------+------+--------------+\n| GPU | PID   | Type | Process Name |\n+-----+-------+------+--------------+\n| 0   | 43210 | C    | python3      |\n| 0   | 43211 | C    | bench        |\n+-----+-------+------+--------------+\n"
	if pids, err := ParseMxSmiPIDList(table, ""); err != nil || len(pids) != 2 {
		t.Fatalf("expected 2 unique pids from table, got %d err=%v", len(pids), err)
	}
	if pids, err := ParseMxSmiPIDList("GPU 0 PID: 12345\nGPU 0 PID: 12345\n", ""); err != nil || len(pids) != 1 {
		t.Fatalf("expected 1 deduped pid, got %d err=%v", len(pids), err)
	}
	if mode, maint := ParseMxSmiOpMode("Op-Mode: 0 (Normal)\n"); maint || mode == "" {
		t.Fatalf("expected normal op-mode, got mode=%q maint=%v", mode, maint)
	}
	if _, maint := ParseMxSmiOpMode("Op-Mode: 1 (Maintenance)\n"); !maint {
		t.Fatalf("expected maintenance op-mode")
	}
	if r := ParseMxSmiUnavailableReasonForDevice("Unavailable Reason: None\n", 0); r != "" {
		t.Fatalf("expected empty unavailable reason, got %q", r)
	}
	if r := ParseMxSmiUnavailableReasonForDevice("Unavailable Reason: ECC Error\n", 0); r != "ECC Error" {
		t.Fatalf("expected ECC Error, got %q", r)
	}
	if ParseMxSmiSGPUSlicedForDevice("sGPU Mode: Disabled\n", 0) {
		t.Fatalf("expected sGPU disabled")
	}
	if !ParseMxSmiSGPUSlicedForDevice("sGPU Mode: Fixed Share\n", 0) {
		t.Fatalf("expected sGPU slicing active")
	}
	if ParseMxSmiSRIOVActive("VF Count: 0\n") {
		t.Fatalf("expected no active VF")
	}
	if !ParseMxSmiSRIOVActive("VF Count: 2\n") {
		t.Fatalf("expected active VF")
	}
}

func TestParseMxSmiRealHardware234Outputs(t *testing.T) {
	opOut := "mx-smi  version: 2.3.4\n\n=================== MetaX System Management Interface Log ===================\nTimestamp                                         : Thu Dec 24 09:40:09 2026\n\nAttached GPUs                                     : 2\nSystem Operation Mode                             : Normal\nEnd of Log\n"
	mode, maint := ParseMxSmiOpMode(opOut)
	if mode != "Normal" || maint {
		t.Fatalf("expected Normal/false, got mode=%q maint=%v", mode, maint)
	}

	unavailOut := "mx-smi  version: 2.3.4\n\n=================== MetaX System Management Interface Log ===================\nTimestamp                                         : Thu Dec 24 09:40:09 2026\n\nAttached GPUs                                     : 2\nGPU#0  MXC600-A  0000:ab:00.0\n    available\n\nGPU#1  MXC600-A  0000:e8:00.0\n    available\n\nGPU#2  MXC600-A  0000:06:00.0\n    unavailable reason\n        reason                                    : MetaX Sysfs File Unaccessible \n        suggestion                                : Please mount device if in a container scenairo \n\nEnd of Log\n"
	if got := ParseMxSmiUnavailableReasonForDevice(unavailOut, 0); got != "" {
		t.Fatalf("expected GPU#0 available (empty reason), got %q", got)
	}
	if got := ParseMxSmiUnavailableReasonForDevice(unavailOut, 1); got != "" {
		t.Fatalf("expected GPU#1 available (empty reason), got %q", got)
	}
	if got := ParseMxSmiUnavailableReasonForDevice(unavailOut, 2); got != "MetaX Sysfs File Unaccessible" {
		t.Fatalf("expected GPU#2 sysfs reason, got %q", got)
	}

	sgpuOut := "mx-smi  version: 2.3.4\n\n=================== MetaX System Management Interface Log ===================\nTimestamp                                         : Thu Dec 24 09:40:09 2026\n\nAttached GPUs                                     : 2\nGPU#0  MXC600-A  0000:ab:00.0\n        sgpu mode                                 : Disable \n\nGPU#1  MXC600-A  0000:e8:00.0\n        sgpu mode                                 : Disable \n\nEnd of Log\n"
	if ParseMxSmiSGPUSlicedForDevice(sgpuOut, 0) || ParseMxSmiSGPUSlicedForDevice(sgpuOut, 1) {
		t.Fatalf("expected sgpu mode 'Disable' (without trailing d) to be unsliced")
	}

	vfOut := "mx-smi  version: 2.3.4\nVirtualization mode has been disabled\n"
	if ParseMxSmiSRIOVActive(vfOut) {
		t.Fatalf("expected SR-IOV inactive on disabled virtualization message")
	}

	clkOut := "mx-smi  version: 2.3.4\n\n=================== MetaX System Management Interface Log ===================\nTimestamp                                         : Thu Dec 24 10:16:47 2026\n\nAttached GPUs                                     : 2\nGPU#0  MXC600-A  0000:ab:00.0\n    Clock\n        XCORE                                     : 504 MHz\n        MC                                        : 3200 MHz\n\nGPU#1  MXC600-A  0000:e8:00.0\n    Clock\n        XCORE                                     : 1475 MHz\n        MC                                        : 3200 MHz\n\nEnd of Log\n"
	if c0 := ParseMxSmiCoreClockMHz(clkOut, 0); c0 != 504 {
		t.Fatalf("expected GPU#0 XCORE clock 504 MHz (not MC 3200), got %d", c0)
	}
	if c1 := ParseMxSmiCoreClockMHz(clkOut, 1); c1 != 1475 {
		t.Fatalf("expected GPU#1 XCORE clock 1475 MHz (not MC 3200), got %d", c1)
	}
}

func TestGPUProbeMxSmiExclusiveGate(t *testing.T) {
	binDir := t.TempDir()
	script := `#!/bin/sh
case "$*" in
  *"--show-process"*)
    if [ "${MOCK_MX_PID:-0}" = "1" ]; then
      printf '| GPU | PID | Type | Process |\n| 0 | 43210 | C | python |\n'
    else
      printf 'No running processes found\n'
    fi
    ;;
  *"--show-op-mode"*)
    if [ "${MOCK_MX_MAINT:-0}" = "1" ]; then
      printf 'Op-Mode: 1 (Maintenance)\n'
    else
      printf 'Op-Mode: 0 (Normal)\n'
    fi
    ;;
  *"--show-unavailable-reason"*)
    printf 'Unavailable Reason: None\n'
    ;;
  *"sgpu --show-mode"*)
    if [ "${MOCK_MX_SGPU:-0}" = "1" ]; then
      printf 'sGPU Mode: Fixed Share\n'
    else
      printf 'sGPU Mode: Disabled\n'
    fi
    ;;
  *"vm --show-vf"*)
    if [ "${MOCK_MX_VF:-0}" = "1" ]; then
      printf 'VF Count: 2\n'
    else
      printf 'VF Count: 0\n'
    fi
    ;;
  *"--show-usage"*)
    printf 'GPU Usage: 0%%\n'
    ;;
  *)
    exit 1
    ;;
esac
`
	if err := os.WriteFile(filepath.Join(binDir, "mx-smi"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", binDir+string(os.PathListSeparator)+os.Getenv("PATH"))

	gp, err := NewGPUProbe(GPUConfig{Backend: "mx-smi", DeviceIndex: 0, MaxUtilPct: 10, Timeout: 30 * time.Second})
	if err != nil {
		t.Fatalf("NewGPUProbe: %v", err)
	}
	if !gp.SupportsForeignProcs() {
		t.Fatalf("expected mx-smi SupportsForeignProcs=true")
	}

	// Clean idle card -> Pass + Complete.
	rep := gp.Check(context.Background())
	if rep.Status != StatusPass || rep.Coverage != CoverageComplete {
		t.Fatalf("expected clean mx-smi pass+complete, got %+v", rep)
	}
	if rep.Metrics["foreign_compute_procs"] != 0 {
		t.Fatalf("expected 0 foreign procs, got %+v", rep.Metrics)
	}

	// Foreign process -> Fail.
	t.Setenv("MOCK_MX_PID", "1")
	rep = gp.Check(context.Background())
	if rep.Status != StatusFail || rep.Metrics["foreign_compute_procs"] != 1 {
		t.Fatalf("expected fail with foreign_compute_procs=1, got %+v", rep)
	}
	t.Setenv("MOCK_MX_PID", "0")

	// Maintenance op-mode -> Fail.
	t.Setenv("MOCK_MX_MAINT", "1")
	rep = gp.Check(context.Background())
	if rep.Status != StatusFail {
		t.Fatalf("expected fail on maintenance op-mode, got %+v", rep)
	}
	t.Setenv("MOCK_MX_MAINT", "0")

	// sGPU slicing -> Fail.
	t.Setenv("MOCK_MX_SGPU", "1")
	rep = gp.Check(context.Background())
	if rep.Status != StatusFail {
		t.Fatalf("expected fail on active sGPU slicing, got %+v", rep)
	}
	t.Setenv("MOCK_MX_SGPU", "0")

	// SR-IOV VF active -> Fail.
	t.Setenv("MOCK_MX_VF", "1")
	rep = gp.Check(context.Background())
	if rep.Status != StatusFail {
		t.Fatalf("expected fail on active SR-IOV VF, got %+v", rep)
	}
}

func TestGPUProbeExcludePGID(t *testing.T) {
	selfPID := os.Getpid()
	// Own PID matches ExcludePGID=selfPID (or its PGID), while PID 1 is outside.
	if n := countForeignPIDs([]int{selfPID}, selfPID); n != 0 {
		t.Fatalf("expected own PID excluded, got %d", n)
	}
	if n := countForeignPIDs([]int{selfPID, 1}, selfPID); n != 1 {
		t.Fatalf("expected only PID 1 counted as foreign, got %d", n)
	}
}
