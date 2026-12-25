package verify

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

func writeMockScript(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "mock-karsi-verify.sh")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestClientConcurrentCallsAndLargePayload(t *testing.T) {
	c, err := NewClient("")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer c.Close()

	// Concurrent selftests verify mutex safety under -race.
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			res, err := c.Selftest()
			if err != nil {
				errs <- err
				return
			}
			if res["passed"] != true {
				errs <- fmt.Errorf("expected passed=true, got %v", res)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent call failed: %v", err)
	}

	// Large payload (> 2 MiB JSON) roundtrip through redact_secrets.
	big := strings.Repeat("safe_kernel_line_0123456789\n", 80000)
	red, cnt, err := c.RedactSecrets(big)
	if err != nil {
		t.Fatalf("large payload call failed: %v", err)
	}
	if cnt != 0 || len(red) != len(big) {
		t.Fatalf("unexpected redact result: cnt=%d len=%d (want %d)", cnt, len(red), len(big))
	}
}

func TestClientRecoversAfterCrashOnFirstRequest(t *testing.T) {
	flag := filepath.Join(t.TempDir(), "crashed_once")
	script := writeMockScript(t, fmt.Sprintf(`
if [ ! -f %q ]; then
  touch %q
  exit 137
fi
while IFS= read -r line; do
  printf '{"schema":"karsi-ipc/v1","id":1,"ok":true,"result":{"passed":true}}\n'
done
`, flag, flag))

	c, err := NewClient(script)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	res, err := c.Selftest()
	if err != nil {
		t.Fatalf("expected automatic restart recovery, got error: %v", err)
	}
	if res["passed"] != true {
		t.Fatalf("unexpected result: %v", res)
	}
}

func TestClientTimeoutKillsHungWorkerProcessGroup(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "worker.pid")
	script := writeMockScript(t, fmt.Sprintf(`
printf '%%s\n' "$$" > %q
sleep 60
`, pidFile))

	// On a loaded machine the worker can be killed before it writes its pid, which proves nothing
	// about the kill. Retry with a longer timeout until the worker has really started.
	for _, timeout := range []time.Duration{1500 * time.Millisecond, 6 * time.Second, 20 * time.Second} {
		c, err := NewClient(script)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Close() // only after the liveness probe: the timeout itself must kill the worker
		c.CallTimeout = timeout
		start := time.Now()
		_, err = c.Selftest()
		elapsed := time.Since(start)
		if err == nil || !strings.Contains(err.Error(), "timed out") {
			t.Fatalf("expected timeout error, got: %v", err)
		}
		if elapsed > timeout+2500*time.Millisecond {
			t.Fatalf("timeout %v took too long: %v", timeout, elapsed)
		}
		b, err := os.ReadFile(pidFile)
		if err != nil || len(b) == 0 {
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
		if err != nil {
			t.Fatalf("invalid pid: %v", err)
		}
		time.Sleep(50 * time.Millisecond)
		if err := syscall.Kill(pid, 0); err == nil {
			_ = syscall.Kill(pid, syscall.SIGKILL)
			t.Fatalf("hung worker pid %d is still alive after timeout", pid)
		}
		return
	}
	t.Fatal("worker never wrote its pid")
}

func TestClientMalformedJSONAndUnknownOp(t *testing.T) {
	bad := writeMockScript(t, `
IFS= read -r line
printf 'not-valid-json\n'
`)
	cBad, err := NewClient(bad)
	if err != nil {
		t.Fatal(err)
	}
	defer cBad.Close()
	if _, err := cBad.Selftest(); err == nil || !strings.Contains(err.Error(), "invalid response") {
		t.Fatalf("expected invalid response error, got: %v", err)
	}

	real, err := NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer real.Close()
	if err := real.Call("nonexistent_op", nil, nil); err == nil || !strings.Contains(err.Error(), "unknown IPC op") {
		t.Fatalf("expected unknown IPC op error, got: %v", err)
	}
}

func TestV06AttentionRooflineCompilerDiagAndRouter(t *testing.T) {
	c, err := NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	peak := 100000.0
	bw := 2000.0
	lf := 2.0
	kvb := uint64(2)
	arch := ArchSpec{PeakGFLOPS: &peak, CopyBandwidthGBPS: &bw, LaunchFloorUs: &lf}
	arep, err := c.AttentionRoofline(AttentionWorkloadSpec{
		OpType:       "flash_mla",
		Batch:        8,
		NumHeadsQ:    8,
		NumHeadsKV:   1,
		SeqQ:         1,
		SeqKV:        16384,
		HeadDimQK:    576,
		HeadDimV:     512,
		DtypeBytes:   2,
		KVDtypeBytes: &kvb,
		MeasuredUs:   150.0,
	}, arch)
	if err != nil {
		t.Fatalf("AttentionRoofline: %v", err)
	}
	if arep.Regime != "decode_memory" || arep.MinHBMBytes == 0 {
		t.Fatalf("unexpected AttentionRoofline: %+v", arep)
	}

	drep, err := c.ParseCompilerDiag("kernel.cu:10:3: error: bad token\nin instantiation of foo\nVGPR: 160, Scratch: 16\n", 4)
	if err != nil {
		t.Fatalf("ParseCompilerDiag: %v", err)
	}
	if drep.TotalErrors != 1 || !drep.HasSpills || drep.OmittedLines < 1 {
		t.Fatalf("unexpected CompilerDiagReport: %+v", drep)
	}

	mrep, err := c.ParseCompilerDiag("resource: 96 MT + 40 ST, WSM: 32 KiB\n.text\n__builtin_mxc_mma_16x16x16f16(b,a,c)\n", 4)
	if err != nil {
		t.Fatalf("ParseCompilerDiag mxcc: %v", err)
	}
	if mrep.MMAInstCount == nil || *mrep.MMAInstCount != 1 || mrep.MaxRegistersPerThread == nil || *mrep.MaxRegistersPerThread != 96 {
		t.Fatalf("unexpected mxcc CompilerDiagReport: %+v", mrep)
	}

	macaRes, err := c.ParseCompilerDiag("Function properties for layoutA_gemm_softfp8_kernel: 16 bytes stack frame, 24 bytes spill stores, 24 bytes spill loads\nMTregisters=112, STregisters=40, staticMaxWarps=8, group_segment_fixed_size: 32768\n", 4)
	if err != nil {
		t.Fatalf("ParseCompilerDiag maca -resource-usage: %v", err)
	}
	if !macaRes.HasSpills || macaRes.MaxRegistersPerThread == nil || *macaRes.MaxRegistersPerThread != 112 || len(macaRes.GenericResources) != 1 {
		t.Fatalf("unexpected maca resource report: %+v", macaRes)
	}
	mr0 := macaRes.GenericResources[0]
	if mr0.Name != "layoutA_gemm_softfp8_kernel" || mr0.SmemBytes != 32768 || mr0.SpillBytes != 48 || mr0.StaticMaxWarps == nil || *mr0.StaticMaxWarps != 8 {
		t.Fatalf("unexpected maca resource fields: %+v", mr0)
	}
	cuBridgeRes, err := c.ParseCompilerDiag("Function properties for soft_fp8_moe_g1_kernel:\n0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\nmaca info : Used 252 MTregisters, 28 STregisters, 66560 bytes shared mem, staticMaxWarps: 2\n", 4)
	if err != nil {
		t.Fatalf("ParseCompilerDiag cu-bridge -resource-usage: %v", err)
	}
	if len(cuBridgeRes.Ptxas.Kernels) != 0 || !cuBridgeRes.HasSpills || cuBridgeRes.MaxRegistersPerThread == nil || *cuBridgeRes.MaxRegistersPerThread != 252 || len(cuBridgeRes.GenericResources) != 1 {
		t.Fatalf("unexpected cu-bridge resource report: %+v", cuBridgeRes)
	}
	cr0 := cuBridgeRes.GenericResources[0]
	if cr0.SmemBytes != 66560 || cr0.SpillBytes != 32 || cr0.StaticMaxWarps == nil || *cr0.StaticMaxWarps != 2 {
		t.Fatalf("unexpected cu-bridge resource fields: %+v", cr0)
	}

	feats := [][]float64{{1, 512}, {1, 8192}, {64, 512}, {64, 8192}}
	lats := [][]float64{{10, 20}, {12, 30}, {50, 20}, {80, 25}}
	rrep, err := c.FitRouterReport(feats, lats, 4, 0, "interpolate")
	if err != nil {
		t.Fatalf("FitRouterReport: %v", err)
	}
	if len(rrep.SelectedArms) != 4 || rrep.PortfolioSpeedupVsBestSingle <= 1.0 {
		t.Fatalf("expected portfolio to beat best single, got %+v", rrep)
	}
	var rmap map[string]any
	rawRouter, _ := json.Marshal(rrep)
	if err := json.Unmarshal(rawRouter, &rmap); err != nil {
		t.Fatalf("unmarshal router report: %v", err)
	}
	sel, err := c.SelectRouter(rmap, []float64{64, 8192}, true)
	if err != nil {
		t.Fatalf("SelectRouter: %v", err)
	}
	if sel != 1 {
		t.Fatalf("expected arm 1 for prefill shape, got %d", sel)
	}
}

func TestDiscoverBinaryRelativeToExecutable(t *testing.T) {
	t.Setenv("KARSI_VERIFY_BIN", "")
	repo := t.TempDir()
	other := t.TempDir()
	verifyPath := filepath.Join(repo, "target", "release", "karsi-verify")
	if err := os.MkdirAll(filepath.Dir(verifyPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(verifyPath, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	exePath := filepath.Join(repo, "bin", "kernel-agent-rsi")
	if err := os.MkdirAll(filepath.Dir(exePath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(exePath, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	got, err := discoverBinaryFrom("", other, exePath)
	if err != nil {
		t.Fatalf("discoverBinaryFrom: %v", err)
	}
	// Resolve symlinks on macOS (/var -> /private/var).
	wantResolved, _ := filepath.EvalSymlinks(verifyPath)
	gotResolved, _ := filepath.EvalSymlinks(got)
	if gotResolved != wantResolved {
		t.Fatalf("got %q, want %q", got, verifyPath)
	}
}

func TestSyncBufferCapsTailAndResponseIDMismatch(t *testing.T) {
	var sb syncBuffer
	head := strings.Repeat("A", maxStderrBytes)
	tail := "TAIL_MARKER_END"
	if _, err := sb.Write([]byte(head)); err != nil {
		t.Fatal(err)
	}
	if _, err := sb.Write([]byte(tail)); err != nil {
		t.Fatal(err)
	}
	got := sb.String()
	if len(got) != maxStderrBytes {
		t.Fatalf("expected capped len %d, got %d", maxStderrBytes, len(got))
	}
	if !strings.HasSuffix(got, tail) {
		t.Fatalf("expected tail marker preserved")
	}

	mismatch := writeMockScript(t, `
IFS= read -r line
printf '{"schema":"karsi-ipc/v1","id":999,"ok":true,"result":{"passed":true}}\n'
`)
	c, err := NewClient(mismatch)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	if _, err := c.Selftest(); err == nil || !strings.Contains(err.Error(), "ID mismatch") {
		t.Fatalf("expected response ID mismatch error, got: %v", err)
	}
}

func TestInferBackendFromArchAndPolicyWithArch(t *testing.T) {
	cases := []struct {
		arch string
		want string
	}{
		{"gfx1100", "rocm"},
		{"rx7900xtx-gfx1100", "rocm"},
		{"rocm-radeon", "rocm"},
		{"maca-c600", "maca"},
		{"metax-c500", "maca"},
		{"sm_89", "cuda"},
		{"nvidia-l4-sm89", "cuda"},
		{"cpu-arm64", ""},
	}
	for _, tc := range cases {
		if got := InferBackendFromArch(tc.arch); got != tc.want {
			t.Fatalf("InferBackendFromArch(%q) = %q, want %q", tc.arch, got, tc.want)
		}
	}

	ws := uint64(32)
	pol := PolicyWithArch(&PreflightPolicy{Language: "triton"}, &ArchSpec{Name: "gfx1100", WarpSize: &ws})
	if pol == nil || pol.TargetBackend != "rocm" {
		t.Fatalf("expected TargetBackend=rocm from gfx1100 ArchSpec, got %+v", pol)
	}
	if pol.TargetWarpSize == nil || *pol.TargetWarpSize != 32 {
		t.Fatalf("expected TargetWarpSize=32 from ArchSpec, got %+v", pol)
	}
	// Explicit policy TargetBackend must not be overwritten.
	keep := PolicyWithArch(&PreflightPolicy{TargetBackend: "maca"}, &ArchSpec{Name: "gfx1100"})
	if keep.TargetBackend != "maca" {
		t.Fatalf("expected explicit TargetBackend=maca preserved, got %+v", keep)
	}
}

func TestAnalyzeProfileHandlesNilSlicesAndCeilingUnderestimation(t *testing.T) {
	c, err := NewClient("")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer c.Close()

	// 1. Nil slices/maps must serialize cleanly without Rust "invalid type: null, expected a sequence".
	emptyRep, err := c.AnalyzeProfile(ProfileAnalyzeRequest{
		Backend:  "mcprofiler",
		ArchSpec: &ArchSpec{Name: "maca-c600"},
	})
	if err != nil {
		t.Fatalf("AnalyzeProfile nil slices: %v", err)
	}
	if emptyRep.Schema == "" {
		t.Fatalf("expected non-empty schema on empty profile, got %+v", emptyRep)
	}

	// 2. 105.1% of peak_gflops WITHOUT dram_bytes or copy_bandwidth_gbps must still emit arch_spec_ceiling_underestimated.
	dt := 1000.0         // 1 ms
	flops := 52.55 * 1e9 // 52,550 GFLOPS = 105.1% of 50,000 GFLOPS
	peak := 50000.0
	rep, err := c.AnalyzeProfile(ProfileAnalyzeRequest{
		Backend: "mcprofiler",
		Kernels: []ProfileKernelInput{{
			Name:         "gemm_bf16",
			DeviceTimeUs: &dt,
			FLOPs:        &flops,
		}},
		ArchSpec: &ArchSpec{
			Name:       "maca-c600",
			PeakGFLOPS: &peak,
		},
	})
	if err != nil {
		t.Fatalf("AnalyzeProfile 105.1%% peak: %v", err)
	}
	found := false
	for _, w := range rep.Warnings {
		if strings.Contains(w, "arch_spec_ceiling_underestimated") {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected arch_spec_ceiling_underestimated warning at 105.1%% peak without dram_bytes, got %+v", rep.Warnings)
	}
}
