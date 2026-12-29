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

	srv := &Server{Memory: st, Verifier: client, Adapter: ar, Roots: []string{tmp, root}}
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
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"recall","arguments":{"query":"bank conflicts"}}}`,
		`{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"lint","arguments":{"domain":"memory","content":"---\nverified: 2026-12-21\nsources: [ep-fake]\n---\nhi\n"}}}`,
		`{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"lint","arguments":{"domain":"kernel","content":"import subprocess\n"}}}`,
		string(screenReq),
		string(profReq),
	}

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(strings.Join(reqs, "\n")+"\n"), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 7 {
		t.Fatalf("expected 7 responses (notification skipped), got %d: %s", len(lines), out.String())
	}

	var rRecall, rLintMem, rLintKrn, rScreen, rProf map[string]any
	_ = json.Unmarshal([]byte(lines[2]), &rRecall)
	_ = json.Unmarshal([]byte(lines[3]), &rLintMem)
	_ = json.Unmarshal([]byte(lines[4]), &rLintKrn)
	_ = json.Unmarshal([]byte(lines[5]), &rScreen)
	_ = json.Unmarshal([]byte(lines[6]), &rProf)

	recallText := rRecall["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	if !strings.Contains(recallText, "ep-42") || !strings.Contains(recallText, "Register blocking") {
		t.Fatalf("expected recall with L2 excerpt, got %s", recallText)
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
}

func TestMCPV05DiagKBAndCompilerTools(t *testing.T) {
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
	kbDir := filepath.Join(tmp, "kb")
	_ = os.MkdirAll(kbDir, 0o755)
	_ = os.WriteFile(filepath.Join(kbDir, "vec4.md"), []byte("# Vec4\nUse aligned float4 loads for coalesced memory bandwidth.\n"), 0o644)

	srv := &Server{Memory: st, Verifier: c, KBDir: kbDir, Roots: []string{tmp}}
	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"kb_search","arguments":{"query":"float4 bandwidth"}}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"diag_ptxas","arguments":{"stderr":"ptxas info : Compiling entry function 'k'\nptxas info : Used 168 registers, 4096 bytes smem, 32 bytes lmem, 16 bytes spill stores, 16 bytes spill loads\n"}}}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"diag_compiler","arguments":{"stderr":"k.cu:9:2: error: missing semi\nVGPR: 140, Scratch: 32\n"}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 3 {
		t.Fatalf("expected 3 responses, got %d: %s", len(lines), out.String())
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
	if !strings.Contains(textOf(lines[2]), `"has_spills":true`) {
		t.Fatalf("expected diag_compiler spill: %s", lines[2])
	}
}

func TestMCPV07DiagResourceDiffAndKBSearchSchemaSlim(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	srv := &Server{Verifier: c}
	defs := srv.toolDefs()
	if len(defs) > 22 {
		t.Fatalf("expected <= 22 MCP tools, got %d", len(defs))
	}
	foundKBSearch := false
	for _, d := range defs {
		if d["name"] == "kb_search" {
			foundKBSearch = true
			props := d["inputSchema"].(map[string]any)["properties"].(map[string]any)
			if len(props) != 5 {
				t.Fatalf("expected kb_search to expose 5 properties, got %d: %v", len(props), props)
			}
		}
	}
	if !foundKBSearch {
		t.Fatalf("kb_search tool missing from toolDefs()")
	}
	reqs := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"diag_resource_diff","arguments":{"control_stderr":"ptxas info : Used 64 registers, 16384 bytes smem","candidate_stderr":"ptxas info : Used 128 registers, 32768 bytes smem, 32 bytes spill stores"}}}`,
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 response, got %d: %s", len(lines), out.String())
	}
	textOf := func(line string) string {
		var r map[string]any
		_ = json.Unmarshal([]byte(line), &r)
		return r["result"].(map[string]any)["content"].([]any)[0].(map[string]any)["text"].(string)
	}
	if !strings.Contains(textOf(lines[0]), `"regressed_spill":true`) || !strings.Contains(textOf(lines[0]), `"delta_regs":64`) {
		t.Fatalf("expected resource diff regression: %s", lines[0])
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
	}, "\n") + "\n"

	var out bytes.Buffer
	if err := srv.Serve(strings.NewReader(reqs), &out); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 1 {
		t.Fatalf("expected 1 response, got %d: %s", len(lines), out.String())
	}
	if !strings.Contains(lines[0], "flash_mla_tip") || strings.Contains(lines[0], `"isError":true`) {
		t.Fatalf("expected kb_search to hit flash_mla_tip via KARSI_KB_DIR: %s", lines[0])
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
	if !strings.HasPrefix(hintText, "<hint>\n") || !strings.HasSuffix(hintText, "\n</hint>") || !strings.Contains(hintText, ", start_line=38") {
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

func (s *scopedCampaignOpsStub) ActiveKBScope(_ context.Context, _ string) (kb.SearchOptions, error) {
	return s.scope, nil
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
	var searchResp struct {
		Count int               `json:"count"`
		Hits  []json.RawMessage `json:"hits"`
	}
	if err := json.Unmarshal([]byte(txt), &searchResp); err != nil {
		t.Fatalf("decode kb_search payload: %v\n%s", err, txt)
	}
	if len(searchResp.Hits) == 0 {
		t.Fatalf("expected non-empty kb_search hits for GQA flash decoding query, got:\n%s", txt)
	}
	if len(txt) > 3600 {
		t.Fatalf("expected compact kb_search JSON payload <=3600B (was 9KB+ before slimming), got %dB", len(txt))
	}
	if strings.Contains(txt, "zoo-flash-mla-decode-prefill") || strings.Contains(txt, "dual-bf16-residual-mma") {
		t.Fatalf("active-campaign draft veto failed: high-cost MLA/Dual-BF16 card leaked into general GQA query:\n%s", txt)
	}
}

func TestMCPHidesHeldOutCards(t *testing.T) {
	kbDir, err := filepath.Abs("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	const card = "zoo-sparse-attention-dsa"
	for task, held := range map[string]bool{"": false, "dsa_sparse_attention": true} {
		stub := &scopedCampaignOpsStub{scope: kb.SearchOptions{HoldoutTask: task}}
		srv := &Server{KBDir: kbDir, Roots: []string{t.TempDir()}, Campaigns: stub}
		for tool, args := range map[string]string{
			"kb_get":    `{"id":"` + card + `","dir":"` + kbDir + `"}`,
			"kb_search": `{"query":"dynamic sparse attention dsa top-k gather half128_skip","limit":10}`,
		} {
			txt := srv.callTool(tool, json.RawMessage(args))["content"].([]map[string]any)[0]["text"].(string)
			if visible := strings.Contains(txt, "Dynamic Sparse Attention"); visible == held {
				t.Errorf("%s: held out=%v but visible=%v", tool, held, visible)
			}
		}
	}
}

func TestEditOpListAcceptsStringifiedArrayAndKBGetFallsBackToEpisode(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID: "opt-abc-w5-cdro-s0002", Kind: "experiment", Family: "fused", Verdict: "GAIN",
		Summary: "Fused CDRO kernel",
	}); err != nil {
		t.Fatal(err)
	}
	kbDir, err := filepath.Abs("../../kb")
	if err != nil {
		t.Fatal(err)
	}
	stub := &stubFusedCampaignOps{}
	srv := &Server{
		Verifier:  vc,
		Memory:    mem,
		KBDir:     kbDir,
		Roots:     []string{t.TempDir()},
		Campaigns: stub,
	}
	// 1. Stringified JSON array for campaign_submit.edits must parse cleanly.
	raw := `{"path":"` + filepath.Join(srv.Roots[0], "k.py") + `","parent":"root","edits":"[{\"search\":\"a = 1\",\"replace\":\"a = 2\"}]"}`
	res := srv.callTool("campaign_submit", json.RawMessage(raw))
	if res["isError"] != false {
		t.Fatalf("expected stringified edits accepted, got %+v", res)
	}
	if len(stub.gotSubmit.Edits) != 1 || stub.gotSubmit.Edits[0].Replace != "a = 2" {
		t.Fatalf("unexpected parsed edits: %+v", stub.gotSubmit.Edits)
	}
	// 2. kb_get with opt-* episode ID should return the archived episode cleanly.
	epRes := srv.callTool("kb_get", json.RawMessage(`{"id":"opt-abc-w5-cdro-s0002"}`))
	if epRes["isError"] != false {
		t.Fatalf("expected kb_get opt-* fallback to succeed, got %+v", epRes)
	}
	epTxt := epRes["content"].([]map[string]any)[0]["text"].(string)
	if !strings.Contains(epTxt, `"episode"`) || !strings.Contains(epTxt, "opt-abc-w5-cdro-s0002") {
		t.Fatalf("expected episode payload, got %s", epTxt)
	}
}
