package main

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func stripVolatileToolFields(v any) any {
	switch x := v.(type) {
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			switch k {
			case "episode_recorded", "episode_id", "timestamp", "updated_at", "output_dir", "pre_lock_cpu_ms", "verdict_markdown_path":
				continue
			}
			out[k] = stripVolatileToolFields(val)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, elem := range x {
			out[i] = stripVolatileToolFields(elem)
		}
		return out
	default:
		return v
	}
}

func decodeNormalizedToolJSON(t *testing.T, label, raw string) any {
	t.Helper()
	var parsed any
	if err := json.Unmarshal([]byte(strings.TrimSpace(raw)), &parsed); err != nil {
		t.Fatalf("%s invalid JSON: %v\nraw=%s", label, err, raw)
	}
	return stripVolatileToolFields(parsed)
}

// TestCLIAndMCPReturnSameResult verifies all 12 shared deterministic tools execute through
// internal/tools.NewBuiltinRegistry + Registry.Dispatch and return matching JSON payloads across
// real CLI subprocess invocations and MCP JSON-RPC tools/call.
func TestCLIAndMCPReturnSameResult(t *testing.T) {
	t.Parallel()
	f := scopedCampaign(t)

	// Seed an L2 opt-* episode and note in c1's memory ("mymem") so recall and kb_get(opt-*) hit real items.
	memDir := filepath.Join(f.dir, "mymem")
	mem, err := memory.Open(memDir, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID: "opt-shared-12", Kind: "experiment", Family: "tiling_smem", Verdict: "GAIN",
		Summary:  "Shared tiling_smem optimization +20%",
		Metadata: map[string]string{memory.MetaArch: "sm_89"},
	}); err != nil {
		t.Fatal(err)
	}
	if err := mem.Close(); err != nil {
		t.Fatal(err)
	}

	ctrlSrc := f.write("ctrl12.c", kernelSource(100, ""))
	candSrc := f.write("cand12.c", kernelSource(80, ""))
	ctrlLog := f.write("ctrl_ptxas.log", "ptxas info    : Compiling entry function 'k' for 'sm_89'\nptxas info    : Used 32 registers, 4096 bytes smem, 320 bytes cmem[0]\n")
	candLog := f.write("cand_ptxas.log", "ptxas info    : Compiling entry function 'k' for 'sm_89'\nptxas info    : Used 96 registers, 8192 bytes smem, 320 bytes cmem[0]\n")
	compLog := f.write("compiler.log", "k.cu:9:2: warning: unused variable\nptxas info : Used 64 registers, 4096 bytes smem\n")
	irFile := f.write("cand12.ptx", ".version 8.0\n.target sm_89\n.visible .entry k() {\n  fma.rn.f32 %f1, %f2, %f3, %f4;\n  ret;\n}\n")
	mcprofPath := f.write("mcprof_sample.json", `{"schema":"mcprofiler","kernels":[{"name":"k","duration_us":42.5,"dram_bw_pct":68.0}]}`)
	if fixtureBytes, err := os.ReadFile("../../testdata/profilers/mcprofiler_report.json"); err == nil {
		mcprofPath = f.write("mcprof_sample.json", string(fixtureBytes))
	}

	runCLI := func(args ...string) (string, error) {
		cmd := f.command(args...)
		cmd.Dir = f.dir
		cmd.Env = append(cmd.Env, "KARSI_ROOT="+f.root, "KARSI_CAMPAIGN_ROOT="+f.root, "KARSI_CAMPAIGN=c1")
		out, err := cmd.CombinedOutput()
		return string(out), err
	}
	mcpSrv := f.serve("--tools", "all", "c1")

	cases := []struct {
		tool    string
		cliArgs []string
		mcpArgs map[string]any
	}{
		{
			tool:    "recall",
			cliArgs: []string{"memory", "recall", "--query", "tiling_smem"},
			mcpArgs: map[string]any{"query": "tiling_smem"},
		},
		{
			tool:    "kb_search",
			cliArgs: []string{"kb", "search", "tiling"},
			mcpArgs: map[string]any{"query": "tiling"},
		},
		{
			tool:    "kb_get",
			cliArgs: []string{"kb", "get", "only-here"},
			mcpArgs: map[string]any{"id": "only-here"},
		},
		{
			tool:    "lint",
			cliArgs: []string{"lint", "kernel", candSrc},
			mcpArgs: map[string]any{"domain": "kernel", "path": candSrc},
		},
		{
			// Note: CLI screen omits --adapter-spec here, verifying it resolves c1's locked adapter automatically.
			tool:    "screen",
			cliArgs: []string{"screen", "--compile-only", "--control", ctrlSrc, "--candidate", candSrc, "--cases", "1,2"},
			mcpArgs: map[string]any{"control_path": ctrlSrc, "candidate_path": candSrc, "cases": []int{1, 2}, "compile_only": true},
		},
		{
			tool:    "profile_analyze",
			cliArgs: []string{"profile", "--backend", "auto", "--parse-file", mcprofPath},
			mcpArgs: map[string]any{"backend": "auto", "parse_file": mcprofPath},
		},
		{
			tool:    "diag_ptxas",
			cliArgs: []string{"diag", "ptxas", "--file", candLog},
			mcpArgs: map[string]any{"path": candLog},
		},
		{
			tool:    "diag_compiler",
			cliArgs: []string{"diag", "compiler", "--file", compLog},
			mcpArgs: map[string]any{"path": compLog},
		},
		{
			tool:    "diag_resource_diff",
			cliArgs: []string{"diag", "resource-diff", "--control-log", ctrlLog, "--candidate-log", candLog, "--threads", "256"},
			mcpArgs: map[string]any{"control_path": ctrlLog, "candidate_path": candLog, "threads_per_block": 256},
		},
		{
			tool:    "diag_ir",
			cliArgs: []string{"diag", "ir", "--file", irFile, "--format", "ptx"},
			mcpArgs: map[string]any{"path": irFile, "format": "ptx"},
		},
		{
			tool:    "hw_record",
			cliArgs: []string{"hw", "record", "--id", "parity-hw-prof", "--finding", "LDS 48KB occupancy cliff", "--category", "quirk", "--status", "tentative"},
			mcpArgs: map[string]any{"profile_id": "parity-hw-prof", "kind": "finding", "category": "quirk", "summary": "LDS 48KB occupancy cliff", "status": "tentative"},
		},
		{
			tool:    "hw_get",
			cliArgs: []string{"hw", "show", "--id", "parity-hw-prof"},
			mcpArgs: map[string]any{"profile_id": "parity-hw-prof"},
		},
	}

	if len(cases) != 12 {
		t.Fatalf("expected all 12 shared tools in parity table, got %d", len(cases))
	}

	for _, tc := range cases {
		t.Run(tc.tool, func(t *testing.T) {
			cliOut, err := runCLI(tc.cliArgs...)
			if err != nil {
				t.Fatalf("CLI %v failed: %v\nout=%s", tc.cliArgs, err, cliOut)
			}
			mcpOut := callText(t, mcpSrv, tc.tool, tc.mcpArgs)
			if strings.HasPrefix(mcpOut, "ERROR ") {
				t.Fatalf("MCP %s failed: %s", tc.tool, mcpOut)
			}
			cliNorm := decodeNormalizedToolJSON(t, "CLI "+tc.tool, cliOut)
			mcpNorm := decodeNormalizedToolJSON(t, "MCP "+tc.tool, mcpOut)
			if !reflect.DeepEqual(cliNorm, mcpNorm) {
				cb, _ := json.MarshalIndent(cliNorm, "", "  ")
				mb, _ := json.MarshalIndent(mcpNorm, "", "  ")
				t.Fatalf("%s CLI vs MCP result mismatch:\n--- CLI ---\n%s\n--- MCP ---\n%s", tc.tool, cb, mb)
			}
		})
	}

	// kb get --arch has no MCP argument: it narrows the scope, so an episode of another architecture is refused.
	if out, err := runCLI("kb", "get", "opt-shared-12", "--arch", "sm_89"); err != nil || !strings.Contains(out, "opt-shared-12") {
		t.Fatalf("kb get with the matching arch: %v\n%s", err, out)
	}
	if out, err := runCLI("kb", "get", "opt-shared-12", "--arch", "gfx1100"); err == nil {
		t.Fatalf("kb get --arch gfx1100 returned an sm_89 episode:\n%s", out)
	}
}

type syncBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (s *syncBuf) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.buf.Write(p)
}

func (s *syncBuf) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.buf.String()
}

func testVerifyBinEnv(t *testing.T) string {
	t.Helper()
	if env := strings.TrimSpace(os.Getenv("KARSI_VERIFY_BIN")); env != "" {
		return "KARSI_VERIFY_BIN=" + env
	}
	abs, err := filepath.Abs("../../target/release/karsi-verify")
	if err != nil {
		t.Fatal(err)
	}
	return "KARSI_VERIFY_BIN=" + abs
}

func TestProfileLocksRequestedDevice(t *testing.T) {
	lockDir := filepath.Join(t.TempDir(), "locks")
	if err := os.MkdirAll(lockDir, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("KARSI_GPU_LOCK_DIR", lockDir)

	// Hold device slot-2 (NOT slot-0) and verify `profile --device 2` contends on slot-2 and emits stderr notice.
	ctx := context.Background()
	_, unlock2, err := proc.LockSlot(ctx, "slot-2")
	if err != nil {
		t.Fatalf("LockSlot(2): %v", err)
	}
	unlocked := false
	defer func() {
		if !unlocked {
			unlock2()
		}
	}()

	cmd := exec.Command(testCLIBin(t), "profile",
		"--device", "2",
		"--backend", "custom",
		"--custom-cmd", `["/bin/echo","{\"backend\":\"custom\",\"kernels\":[{\"name\":\"ck\",\"device_time_us\":15.0}]}"]`,
		"--", "/bin/true",
	)
	cmd.Dir = t.TempDir()
	cmd.Env = append(os.Environ(), "KARSI_GPU_LOCK_DIR="+lockDir, testVerifyBinEnv(t))
	var stdout, stderr syncBuf
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		t.Fatalf("start profile: %v", err)
	}

	deadline := time.Now().Add(8 * time.Second)
	sawWait := false
	for time.Now().Before(deadline) {
		if strings.Contains(stderr.String(), "GPU slot 2 is busy") {
			sawWait = true
			break
		}
		time.Sleep(30 * time.Millisecond)
	}
	if !sawWait {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("expected stderr contention notice for slot-2 while device 2 is busy, got stderr=%q stdout=%q", stderr.String(), stdout.String())
	}

	// Verify slot-0 remained completely unlocked while profile waited on slot-2.
	ctx0, cancel0 := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel0()
	_, unlock0, err0 := proc.LockSlot(ctx0, "slot-0")
	if err0 != nil {
		t.Fatalf("slot-0 should not have been locked by profile --device 2: %v", err0)
	}
	unlock0()

	unlock2()
	unlocked = true
	if err := cmd.Wait(); err != nil {
		t.Fatalf("profile --device 2 failed after slot-2 release: %v\nstderr=%s\nstdout=%s", err, stderr.String(), stdout.String())
	}
}

func TestRecallFailsWhenScopeUnavailableCLI(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	root := filepath.Join(dir, ".karsi")
	rsiDir := store.RSIDir(root)
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(store.RatchetEvictedPath(rsiDir), []byte("{corrupt"), 0o644); err != nil {
		t.Fatal(err)
	}
	memDir := store.MemoryDir(root)
	initCmd := exec.Command(testCLIBin(t), "memory", "append", "--root", memDir, "--id", "opt-1", "--family", "tiling", "--verdict", "GAIN", "--summary", "tiling gain")
	initCmd.Dir = dir
	initCmd.Env = append(os.Environ(), "KARSI_ROOT="+root, "KARSI_CAMPAIGN_ROOT="+root, testVerifyBinEnv(t))
	if out, err := initCmd.CombinedOutput(); err != nil {
		t.Fatalf("seed memory: %v\n%s", err, out)
	}

	recCmd := exec.Command(testCLIBin(t), "memory", "recall", "--root", memDir, "--query", "tiling")
	recCmd.Dir = dir
	recCmd.Env = append(os.Environ(), "KARSI_ROOT="+root, "KARSI_CAMPAIGN_ROOT="+root, testVerifyBinEnv(t))
	out, err := recCmd.CombinedOutput()
	if err == nil {
		t.Fatalf("CLI memory recall must fail closed when ratchet file is corrupt, got: %s", out)
	}
	if !strings.Contains(string(out), "corrupt") {
		t.Fatalf("expected corrupt ratchet error from CLI memory recall, got: %s", out)
	}
}
