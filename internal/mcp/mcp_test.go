package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

var (
	mcpCLIOnce sync.Once
	mcpCLIPath string
	mcpCLIErr  error
)

func buildCLIBin(t *testing.T, root string) string {
	t.Helper()
	mcpCLIOnce.Do(func() {
		if envBin := os.Getenv("KARSI_TEST_CLI_BIN"); envBin != "" {
			if info, err := os.Stat(envBin); err == nil && !info.IsDir() {
				mcpCLIPath = envBin
				return
			}
		}
		dir, err := os.MkdirTemp("", "karsi-mcp-cli-*")
		if err != nil {
			mcpCLIErr = err
			return
		}
		bin := filepath.Join(dir, "kernel-agent-rsi")
		cmd := exec.Command("go", "build", "-o", bin, "./cmd/kernel-agent-rsi")
		cmd.Dir = root
		cmd.Env = append(os.Environ(), "CGO_ENABLED=0")
		if out, err := cmd.CombinedOutput(); err != nil {
			mcpCLIErr = fmt.Errorf("build CLI failed: %w\n%s", err, string(out))
			return
		}
		mcpCLIPath = bin
	})
	if mcpCLIErr != nil {
		t.Fatal(mcpCLIErr)
	}
	return mcpCLIPath
}

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("could not find repo root")
		}
		dir = parent
	}
}

func TestMCPStdioRoundtrip(t *testing.T) {
	client, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer client.Close()

	st, err := memory.Open(t.TempDir(), client)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	q, err := queue.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}

	if _, err := st.AppendEpisode(memory.EpisodeInput{
		ID:      "ep-42",
		Verdict: "GAIN",
		Summary: "Register blocking cut shared memory bank conflicts",
	}); err != nil {
		t.Fatal(err)
	}

	root := repoRoot(t)
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.json")
	cand := filepath.Join(tmp, "cand.json")
	_ = os.WriteFile(ctrl, []byte(`{"latency_us": 50.0, "jitter_pct": 0.3, "correct": true}`), 0o644)
	_ = os.WriteFile(cand, []byte(`{"latency_us": 80.0, "jitter_pct": 0.3, "correct": true}`), 0o644)
	cliBin := buildCLIBin(t, root)
	ar := &adapter.Runner{
		BridgeCmd: []string{cliBin, "adapter-synthetic"},
	}

	srv := &Server{Memory: st, Verifier: client, Queue: q, Adapter: ar, Roots: []string{tmp, root}}
	screenReq, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      9,
		"method":  "tools/call",
		"params": map[string]any{
			"name": "screen",
			"arguments": map[string]any{
				"control_path":   ctrl,
				"candidate_path": cand,
				"cases":          []int{1, 2, 3},
				"cache_file":     filepath.Join(tmp, "cache.json"),
			},
		},
	})
	profReq, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      10,
		"method":  "tools/call",
		"params": map[string]any{
			"name": "profile_analyze",
			"arguments": map[string]any{
				"backend":        "mcprofiler",
				"parse_file":     filepath.Join(root, "testdata", "profilers", "mcprofiler_report.json"),
				"arch_spec_path": filepath.Join(root, "testdata", "profilers", "arch_public_example.json"),
				"family":         "occupancy",
				"cases":          []string{"6"},
			},
		},
	})
	reqs := []string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"note_write","arguments":{"slug":"bad","content":"---\nverified: 2026-12-21\nsources: [ep-missing]\n---\nhi\n"}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"note_write","arguments":{"slug":"regblock","content":"---\nverified: 2026-12-21\nsources: [ep-42]\n---\n# Reg Blocking\nCut bank conflicts.\n"}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"recall","arguments":{"query":"bank conflicts"}}}`,
		`{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"queue_status","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"lint","arguments":{"domain":"memory","content":"---\nverified: 2026-12-21\nsources: [ep-fake]\n---\nhi\n"}}}`,
		`{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"lint","arguments":{"domain":"kernel","content":"import subprocess\n"}}}`,
		string(screenReq),
		string(profReq),
		`{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"closed_index","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"mixed_effects","arguments":{}}}`,
	}

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(strings.Join(reqs, "\n")+"\n"), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 12 {
		t.Fatalf("expected 12 responses (notification skipped), got %d: %s", len(lines), out.String())
	}

	var rBad, rGood, rRecall, rQueue, rLintMem, rLintKrn, rScreen, rProf, rClosed, rMixed map[string]any
	_ = json.Unmarshal([]byte(lines[2]), &rBad)
	_ = json.Unmarshal([]byte(lines[3]), &rGood)
	_ = json.Unmarshal([]byte(lines[4]), &rRecall)
	_ = json.Unmarshal([]byte(lines[5]), &rQueue)
	_ = json.Unmarshal([]byte(lines[6]), &rLintMem)
	_ = json.Unmarshal([]byte(lines[7]), &rLintKrn)
	_ = json.Unmarshal([]byte(lines[8]), &rScreen)
	_ = json.Unmarshal([]byte(lines[9]), &rProf)
	_ = json.Unmarshal([]byte(lines[10]), &rClosed)
	_ = json.Unmarshal([]byte(lines[11]), &rMixed)

	if rBad["result"].(map[string]any)["isError"] != true {
		t.Fatalf("expected bad note_write blocked: %v", rBad)
	}
	if rGood["result"].(map[string]any)["isError"] != false {
		t.Fatalf("expected good note_write accepted: %v", rGood)
	}
	recallText := rRecall["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(recallText, "ep-42") || !strings.Contains(recallText, "Register blocking") {
		t.Fatalf("expected recall with L2 excerpt, got %s", recallText)
	}
	qText := rQueue["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(qText, `"queued_count":0`) {
		t.Fatalf("unexpected queue_status: %s", qText)
	}
	if rLintMem["result"].(map[string]any)["isError"] != true {
		t.Fatalf("expected MCP lint memory to catch ep-fake: %v", rLintMem)
	}
	if rLintKrn["result"].(map[string]any)["isError"] != true {
		t.Fatalf("expected MCP lint kernel to catch KP01: %v", rLintKrn)
	}
	scrText := rScreen["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(scrText, `"stage_reached":"T1"`) || !strings.Contains(scrText, `"t1_early_stopped":1`) {
		t.Fatalf("expected MCP screen to early-stop slow candidate at T1: %s", scrText)
	}
	profText := rProf["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(profText, `"karsi-profile/v1"`) || !strings.Contains(profText, "mcprofiler_fixed_window_total_cycles") {
		t.Fatalf("expected MCP profile_analyze mcprofiler warning: %s", profText)
	}
	if rClosed["result"].(map[string]any)["isError"] != false || rMixed["result"].(map[string]any)["isError"] != false {
		t.Fatalf("expected closed_index and mixed_effects OK: %v / %v", rClosed, rMixed)
	}
}

func TestMCPV05DiagKBAndRLVRTools(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	tmp := t.TempDir()
	st, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	_, _ = st.AppendEpisode(memory.EpisodeInput{
		ID: "ep-1", Family: "vec4", Verdict: "GAIN", Summary: "win",
	})
	kbDir := filepath.Join(tmp, "kb")
	_ = os.MkdirAll(kbDir, 0o755)
	_ = os.WriteFile(filepath.Join(kbDir, "vec4.md"), []byte("# Vec4\nUse aligned float4 loads for coalesced memory bandwidth.\n"), 0o644)

	srv := &Server{Memory: st, Verifier: c, KBDir: kbDir, Roots: []string{tmp}}
	rlvrOut := filepath.Join(tmp, "rlvr.jsonl")
	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"kb_search","arguments":{"query":"float4 bandwidth"}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"diag_ptxas","arguments":{"stderr":"ptxas info : Compiling entry function 'k'\nptxas info : Used 168 registers, 4096 bytes smem, 32 bytes lmem, 16 bytes spill stores, 16 bytes spill loads\n"}}}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"diag_sanitizer","arguments":{"output":"========= ERROR SUMMARY: 0 errors\n"}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"amdahl_rank","arguments":{"ops":[{"name":"attn","duration_us":60},{"name":"ffn","duration_us":40}]}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"export_rlvr","arguments":{"out_path":"` + rlvrOut + `"}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 5 {
		t.Fatalf("expected 5 responses, got %d: %s", len(lines), out.String())
	}
	textOf := func(line string) string {
		var r map[string]any
		_ = json.Unmarshal([]byte(line), &r)
		return r["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	}
	if !strings.Contains(textOf(lines[0]), "vec4") {
		t.Fatalf("expected kb_search hit: %s", lines[0])
	}
	if !strings.Contains(textOf(lines[1]), `"has_spills":true`) {
		t.Fatalf("expected diag_ptxas spill: %s", lines[1])
	}
	if !strings.Contains(textOf(lines[2]), `"passed":true`) {
		t.Fatalf("expected diag_sanitizer pass: %s", lines[2])
	}
	if !strings.Contains(textOf(lines[3]), `"name":"attn"`) {
		t.Fatalf("expected amdahl_rank attn first: %s", lines[3])
	}
	if !strings.Contains(textOf(lines[4]), `"exported":1`) {
		t.Fatalf("expected export_rlvr exported=1: %s", lines[4])
	}
}

func TestMCPV06SlowLLMAndFlashMLATools(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	tmp := t.TempDir()
	st, err := memory.Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	_, _ = st.AppendEpisode(memory.EpisodeInput{
		ID: "ep-reg-1", Family: "unroll8", Cases: []string{"1"}, Verdict: "REGRESSION", Summary: "spilled regs",
	})
	ctrl := filepath.Join(tmp, "ctrl.cu")
	outCand := filepath.Join(tmp, "cand.cu")
	hdrOut := filepath.Join(tmp, "dispatch_router.h")
	_ = os.WriteFile(ctrl, []byte("#define BLOCK_M 64\nvoid k(){ int x = BLOCK_M; }\n"), 0o644)

	srv := &Server{Memory: st, Verifier: c, Roots: []string{tmp}}
	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"context_pack","arguments":{"family":"vec4","parent_id":"root","target_cases":[1],"max_bytes":1800}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"apply_patch","arguments":{"control_path":"` + ctrl + `","out_path":"` + outCand + `","param_overrides":{"BLOCK_M":"128"}}}}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"attention_roofline","arguments":{"workload":{"op_type":"flash_mla","batch":8,"num_heads_q":8,"num_heads_kv":1,"seq_q":1,"seq_kv":16384,"head_dim_qk":576,"head_dim_v":512,"dtype_bytes":2,"measured_us":150},"arch_spec":{"peak_gflops":100000,"copy_bandwidth_gbps":2000,"launch_floor_us":2}}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"diag_compiler","arguments":{"stderr":"k.cu:9:2: error: missing semi\nVGPR: 140, Scratch: 32\n"}}}`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"router_fit","arguments":{"features":[[1,512],[64,4096]],"latencies":[[10,20],[50,20]],"variant_ids":["decode_opt","prefill_opt"],"emit_header_path":"` + hdrOut + `"}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 5 {
		t.Fatalf("expected 5 responses, got %d: %s", len(lines), out.String())
	}
	textOf := func(line string) string {
		var r map[string]any
		_ = json.Unmarshal([]byte(line), &r)
		return r["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	}
	if !strings.Contains(textOf(lines[0]), "CLOSED_REFUTED") {
		t.Fatalf("expected context_pack guardrail: %s", lines[0])
	}
	if !strings.Contains(textOf(lines[1]), `"ok":true`) {
		t.Fatalf("expected apply_patch ok: %s", lines[1])
	}
	if !strings.Contains(textOf(lines[2]), `"regime":"decode_memory"`) {
		t.Fatalf("expected attention_roofline decode_memory: %s", lines[2])
	}
	if !strings.Contains(textOf(lines[3]), `"has_spills":true`) {
		t.Fatalf("expected diag_compiler spill: %s", lines[3])
	}
	if !strings.Contains(textOf(lines[4]), `"portfolio_speedup_vs_best_single"`) {
		t.Fatalf("expected router_fit portfolio metric: %s", lines[4])
	}
	hb, herr := os.ReadFile(hdrOut)
	if herr != nil || !strings.Contains(string(hb), "karsi_select_variant") {
		t.Fatalf("expected dispatch_router.h generated, err=%v", herr)
	}
}

func TestMCPV07DiagResourceDiffAndNumerical(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	srv := &Server{Verifier: c}
	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"diag_resource_diff","arguments":{"control_stderr":"ptxas info : Used 64 registers, 16384 bytes smem","candidate_stderr":"ptxas info : Used 128 registers, 32768 bytes smem, 32 bytes spill stores"}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"diag_numerical","arguments":{"actual":[0,0,0,0],"expected":[1,2,3,4]}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 responses, got %d: %s", len(lines), out.String())
	}
	textOf := func(line string) string {
		var r map[string]any
		_ = json.Unmarshal([]byte(line), &r)
		return r["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	}
	if !strings.Contains(textOf(lines[0]), `"regressed_spill":true`) || !strings.Contains(textOf(lines[0]), `"delta_regs":64`) {
		t.Fatalf("expected resource diff regression: %s", lines[0])
	}
	if !strings.Contains(textOf(lines[1]), `"category":"ALL_ZERO_OUTPUT"`) {
		t.Fatalf("expected ALL_ZERO_OUTPUT: %s", lines[1])
	}
}

func TestMCPDreamOnlyPolicyAndEpisodeAppend(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	st, err := memory.Open(t.TempDir(), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	if err := st.SetPolicy(memory.Policy{NoteWriter: "dream"}); err != nil {
		t.Fatal(err)
	}

	srv := &Server{Memory: st, Verifier: c}
	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"note_write","arguments":{"slug":"blocked","content":"---\nverified: 2026-12-22\n---\nhi\n"}}}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"episode_append","arguments":{"kind":"remember","family":"splitkv","summary":"Keep warp64 splitkv barrier aligned","content":"Learned from C600 run"}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"recall","arguments":{"query":"warp64 splitkv"}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 4 {
		t.Fatalf("expected 4 responses, got %d: %s", len(lines), out.String())
	}

	// tools/list must omit note_write and advertise episode_append with dream instruction.
	if strings.Contains(lines[0], `"name":"note_write"`) {
		t.Fatalf("expected note_write hidden in dream mode: %s", lines[0])
	}
	if !strings.Contains(lines[0], `"name":"episode_append"`) || !strings.Contains(lines[0], "note_writer=dream") {
		t.Fatalf("expected episode_append with dream description: %s", lines[0])
	}

	var rWrite, rAppend, rRecall map[string]any
	_ = json.Unmarshal([]byte(lines[1]), &rWrite)
	_ = json.Unmarshal([]byte(lines[2]), &rAppend)
	_ = json.Unmarshal([]byte(lines[3]), &rRecall)

	if rWrite["result"].(map[string]any)["isError"] != true {
		t.Fatalf("expected direct note_write rejected in dream mode: %v", rWrite)
	}
	if rAppend["result"].(map[string]any)["isError"] != false {
		t.Fatalf("expected episode_append success: %v", rAppend)
	}
	recallText := rRecall["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(recallText, "warp64") {
		t.Fatalf("expected appended episode searchable via recall: %s", recallText)
	}
}

func TestMCPCodeOutlineAndSlice(t *testing.T) {
	cudaDir := filepath.Join(repoRoot(t), "examples", "cuda_adapter")
	srv := &Server{Roots: []string{repoRoot(t)}}
	reqOutline, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      "code_outline",
			"arguments": map[string]any{"path": cudaDir},
		},
	})
	reqSlice, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/call",
		"params": map[string]any{
			"name": "code_slice",
			"arguments": map[string]any{
				"path":      cudaDir,
				"symbol":    "axpby_scalar",
				"depth":     2,
				"max_bytes": 2400,
			},
		},
	})
	reqs := string(reqOutline) + "\n" + string(reqSlice) + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 responses, got %d: %s", len(lines), out.String())
	}
	textOf := func(line string) string {
		var r map[string]any
		_ = json.Unmarshal([]byte(line), &r)
		if r["result"].(map[string]any)["isError"] != false {
			t.Fatalf("unexpected tool error: %s", line)
		}
		return r["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	}
	outlineText := textOf(lines[0])
	if !strings.Contains(outlineText, "axpby_scalar") || !strings.Contains(outlineText, "launch_kernel") {
		t.Fatalf("expected outline symbols, got: %s", outlineText)
	}
	var sliceResp struct {
		Bytes    int `json:"bytes"`
		MaxBytes int `json:"max_bytes"`
		Blast    []struct {
			Name string `json:"name"`
		} `json:"blast_radius"`
		Markdown string `json:"markdown"`
	}
	if err := json.Unmarshal([]byte(textOf(lines[1])), &sliceResp); err != nil {
		t.Fatalf("decode code_slice response: %v", err)
	}
	if sliceResp.Bytes > 2400 || sliceResp.MaxBytes != 2400 {
		t.Fatalf("unexpected byte budget: %d / %d", sliceResp.Bytes, sliceResp.MaxBytes)
	}
	foundLauncher := false
	for _, b := range sliceResp.Blast {
		if b.Name == "launch_kernel" {
			foundLauncher = true
		}
	}
	if !foundLauncher || !strings.Contains(sliceResp.Markdown, "axpby_scalar") {
		t.Fatalf("expected launch_kernel blast radius and axpby_scalar slice, got: %+v", sliceResp)
	}
}

// Regression (review 2026-12-22): code_outline/code_slice read any agent-supplied path.
func TestMCPCodeToolsRejectPathsOutsideRoots(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	_ = os.WriteFile(filepath.Join(outside, "secret.cu"), []byte("__global__ void k() {}\n"), 0o644)
	_ = os.Symlink(outside, filepath.Join(root, "link"))
	srv := &Server{Roots: []string{root}}
	var reqs strings.Builder
	for i, p := range []string{outside, filepath.Join(outside, "secret.cu"), filepath.Join(root, "link"), filepath.Join(root, "..")} {
		b, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": i + 1, "method": "tools/call",
			"params": map[string]any{"name": "code_outline", "arguments": map[string]any{"path": p}}})
		reqs.Write(b)
		reqs.WriteString("\n")
	}
	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs.String()), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	for _, line := range strings.Split(strings.TrimSpace(out.String()), "\n") {
		var r map[string]any
		_ = json.Unmarshal([]byte(line), &r)
		if r["result"].(map[string]any)["isError"] != true || strings.Contains(line, "secret.cu") && !strings.Contains(line, "outside the allowed roots") {
			t.Fatalf("expected out-of-root path rejected: %s", line)
		}
	}
}

func TestMCPSharedToolsReadHashlinesAndLintPatch(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	root := t.TempDir()
	src := "__global__ void k(int n) {\n    int x = n;\n}\n"
	fp := filepath.Join(root, "k.cu")
	if err := os.WriteFile(fp, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	srv := &Server{Verifier: c, Roots: []string{root}}

	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"read_hashlines","arguments":{"path":"` + fp + `"}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"lint_and_check_patch","arguments":{"path":"` + fp + `","edits":[{"search":"int x = n;","replace":"int x = n + 1;"}]}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 responses, got %d: %s", len(lines), out.String())
	}
	if !strings.Contains(lines[0], "int x = n;") || strings.Contains(lines[0], `"isError":true`) {
		t.Fatalf("unexpected read_hashlines response: %s", lines[0])
	}
	if !strings.Contains(lines[1], `\"ok\":true`) || strings.Contains(lines[1], `"isError":true`) {
		t.Fatalf("unexpected lint_and_check_patch response: %s", lines[1])
	}
}

func TestMCPKBAutoDiscoveryFromEnvInEmptyCwd(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	tmp := t.TempDir()
	kbDir := filepath.Join(tmp, "bundle-kb")
	emptyCwd := filepath.Join(tmp, "empty-cwd")
	if err := os.MkdirAll(kbDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(emptyCwd, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(kbDir, "flash_mla_tip.md"), []byte("---\nid: flash_mla_tip\ntitle: FlashMLA Tip\ntags: [flashmla, split-kv]\n---\nUse Split-KV LSE merging for long decode FlashMLA workloads.\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Setenv("KARSI_KB_DIR", kbDir)
	origWD, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(emptyCwd); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(origWD) })

	srv := &Server{Verifier: c}
	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"kb_search","arguments":{"query":"FlashMLA Split-KV"}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"context_pack","arguments":{"query":"FlashMLA Split-KV","max_bytes":3600}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 responses, got %d: %s", len(lines), out.String())
	}
	if !strings.Contains(lines[0], "flash_mla_tip") || strings.Contains(lines[0], `"isError":true`) {
		t.Fatalf("expected kb_search to hit flash_mla_tip via KARSI_KB_DIR: %s", lines[0])
	}
	if strings.Contains(lines[1], `"isError":true`) || !strings.Contains(lines[1], "FlashMLA") {
		t.Fatalf("expected context_pack to include FlashMLA KB hit via KARSI_KB_DIR: %s", lines[1])
	}
}

func TestMCPHardwareToolsProvenanceAndGet(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	st, err := memory.Open(t.TempDir(), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	srv := &Server{
		Verifier:    c,
		Memory:      st,
		HardwareDir: filepath.Join(repoRoot(t), "hardware", "profiles"),
	}
	badRes := srv.callTool("hw_record", json.RawMessage(`{"profile_id":"p-mcp","kind":"metric","key":"ceiling.copy_bandwidth_gbps","value":900,"status":"verified"}`))
	if badRes["isError"] != true {
		t.Fatalf("expected hw_record without evidence to return isError=true, got %+v", badRes)
	}
	goodRes := srv.callTool("hw_record", json.RawMessage(`{"profile_id":"p-mcp","kind":"metric","key":"ceiling.copy_bandwidth_gbps","value":912.5,"unit":"GB/s","status":"verified","raw_evidence":"bw=912.5"}`))
	if goodRes["isError"] != false {
		t.Fatalf("expected hw_record with raw_evidence to succeed, got %+v", goodRes)
	}
	getRes := srv.callTool("hw_get", json.RawMessage(`{"profile_id":"rx7900xtx-gfx1100"}`))
	if getRes["isError"] != false {
		t.Fatalf("expected hw_get public seed to succeed, got %+v", getRes)
	}
}

func TestMCPReadHashlinesOversizedAutoOutlineAndHintSeparation(t *testing.T) {
	root := t.TempDir()
	var sb strings.Builder
	sb.WriteString("// KARSI-PROTECTED-BEGIN\n")
	for i := 0; i < 35; i++ {
		sb.WriteString("constexpr int kGuard_" + string(rune('a'+(i%26))) + " = 1;\n")
	}
	sb.WriteString("// KARSI-PROTECTED-END\n")
	sb.WriteString("__global__ void hot_decode_kernel(float* out, int n) {\n")
	for i := 0; i < 120; i++ {
		sb.WriteString("    out[0] += 1.0f;\n")
	}
	sb.WriteString("}\n")
	fp := filepath.Join(root, "big.cu")
	if err := os.WriteFile(fp, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}

	srv := &Server{Roots: []string{root}}
	res := srv.callTool("read_hashlines", json.RawMessage(`{"path":"`+fp+`"}`))
	if res["isError"] != false {
		t.Fatalf("read_hashlines failed: %+v", res)
	}
	blocks := res["content"].([]map[string]any)
	if len(blocks) != 2 {
		t.Fatalf("expected pure JSON data block + separate <hint> block, got %d blocks: %+v", len(blocks), blocks)
	}
	dataText := blocks[0]["text"].(string)
	hintText := blocks[1]["text"].(string)
	if strings.Contains(dataText, "<hint>") {
		t.Fatalf("data track must stay pure JSON without <hint>: %s", dataText)
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(dataText), &payload); err != nil {
		t.Fatalf("data track is not valid JSON: %v\n%s", err, dataText)
	}
	if payload["downgraded_to_outline"] != true || payload["outline"] == nil || payload["tail_lines"] == "" {
		t.Fatalf("expected oversized auto-outline downgrade payload, got: %+v", payload)
	}
	if !strings.HasPrefix(hintText, "<hint>\n") || !strings.HasSuffix(hintText, "\n</hint>") || !strings.Contains(hintText, "read_hashlines(start_line=38") {
		t.Fatalf("expected <hint> pointing to editable hot_decode_kernel line 38, got: %s", hintText)
	}

	// Explicit bounded slice <=120 lines reaching EOF returns pure JSON without extra hint spam.
	sliceRes := srv.callTool("read_hashlines", json.RawMessage(`{"path":"`+fp+`","start_line":140,"end_line":165}`))
	sliceBlocks := sliceRes["content"].([]map[string]any)
	if len(sliceBlocks) != 1 {
		t.Fatalf("expected single data block when explicit slice reaches EOF, got %d: %+v", len(sliceBlocks), sliceBlocks)
	}
}

type countToolErrorsOps struct {
	okCampaigns
	calls []string
}

func (c *countToolErrorsOps) ObserveToolError(_ context.Context, _, tool, msg string) string {
	// Mirror CampaignService's 4xx/policy filter contract in end-to-end MCP serveTool testing.
	if strings.Contains(msg, "arguments must be a JSON object") ||
		strings.Contains(msg, "cannot unmarshal ") ||
		strings.Contains(msg, " is off in this server") ||
		strings.Contains(msg, "is outside the allowed roots") {
		return ""
	}
	c.calls = append(c.calls, tool+":"+msg)
	if len(c.calls) >= 2 {
		return "repeated error hint"
	}
	return ""
}

func TestServeToolSkips4xxSyntaxAndPolicyErrorsAndStaysSilentOnSingleUnknownArg(t *testing.T) {
	root := t.TempDir()
	ops := &countToolErrorsOps{}
	srv := &Server{Roots: []string{root}, Campaigns: ops, Focused: true}

	// 1. Malformed JSON, type unmarshal error, disabled tool, and root escape produce 0 ledger calls and 0 <hint>.
	for _, tc := range []struct {
		tool string
		raw  string
	}{
		{"campaign_submit", `"not-an-object"`},
		{"campaign_submit", `{"path":"` + filepath.Join(root, "k.cu") + `","parent":"root","cases":"bad-type"}`},
		{"screen", `{}`},
		{"campaign_submit", `{"path":"/etc/passwd","parent":"root"}`},
	} {
		for range 2 {
			res := srv.serveTool(tc.tool, json.RawMessage(tc.raw))
			if res["isError"] != true {
				t.Fatalf("expected isError=true for %s %s", tc.tool, tc.raw)
			}
			if blocks := res["content"].([]map[string]any); len(blocks) != 1 {
				t.Fatalf("expected 0 <hint> on 4xx/policy error %s, got %+v", tc.tool, blocks)
			}
		}
	}
	if len(ops.calls) != 0 {
		t.Fatalf("expected 0 recorded frictions for 4xx/policy errors, got %v", ops.calls)
	}

	// 2. Single unknown argument is silent on hit 1 (1 block), and only asks on repeat (2 blocks).
	res1 := srv.serveTool("campaign_next", json.RawMessage(`{"typo_field":1}`))
	if blocks := res1["content"].([]map[string]any); len(blocks) != 1 {
		t.Fatalf("single unknown arg must not emit <hint>, got %+v", blocks)
	}
	res2 := srv.serveTool("campaign_next", json.RawMessage(`{"typo_field":1}`))
	if blocks := res2["content"].([]map[string]any); len(blocks) != 2 {
		t.Fatalf("repeated unknown arg should emit <hint>, got %+v", blocks)
	}
}

type scopedCampaignOpsStub struct {
	countToolErrorsOps
	scope kb.SearchOptions
}

func (s *scopedCampaignOpsStub) ActiveKBScope(_ context.Context, _ string) kb.SearchOptions {
	return s.scope
}

func TestMCPKBSearchAutoBindsActiveCampaignArchAndSignalVeto(t *testing.T) {
	kbDir, err := filepath.Abs("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	stub := &scopedCampaignOpsStub{
		scope: kb.SearchOptions{
			RequireArch:     "rx7900xtx-gfx1100",
			RequireWaveMode: "wave32",
			PreferBackends:  []string{"triton", "rocm", "generic"},
			ExcludeBackends: []string{"maca", "cuda"},
			Stage:           "draft",
		},
	}
	srv := &Server{
		KBDir:     kbDir,
		Roots:     []string{t.TempDir()},
		Campaigns: stub,
		Focused:   true,
	}
	// Agent omits "arch" and "limit", reproducing Muse session 001.log L625.
	res := srv.callTool("kb_search", json.RawMessage(`{"query":"triton flash decoding split kv gqa attention sliding window"}`))
	if res["isError"] != false {
		t.Fatalf("kb_search failed: %+v", res)
	}
	blocks := res["content"].([]map[string]any)
	txt := blocks[0]["text"].(string)
	if len(txt) > 3600 {
		t.Fatalf("expected compact kb_search JSON payload <=3600B (was 9KB+ before slimming), got %dB", len(txt))
	}
	if strings.Contains(txt, "zoo-flash-mla-decode-prefill") || strings.Contains(txt, "dual-bf16-residual-mma") {
		t.Fatalf("active-campaign draft veto failed: high-cost MLA/Dual-BF16 card leaked into general GQA query:\n%s", txt)
	}
}
