package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
)

func sha256HexBytes(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func seedCandidateCacheArtifacts(t *testing.T, campDir, sha string, regs, smem int, ptxBody string, mcprofReport []byte) {
	t.Helper()
	short := sha[:16]
	shared := filepath.Join(campDir, "eval", "shared-caches")
	evalDir := filepath.Join(shared, ".karsi-eval-cache-"+short)
	cacheDir := filepath.Join(shared, "cache-"+short)
	for _, d := range []string{evalDir, cacheDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	diagLog := fmt.Sprintf(
		"ptxas info : Compiling entry function 'kernel_run' for 'sm_89'\nptxas info : Function properties for kernel_run\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info : Used %d registers, %d bytes smem, 368 bytes cmem[0]\n",
		regs, smem,
	)
	if err := os.WriteFile(filepath.Join(evalDir, "kernel.karsi-stamp.diag"), []byte(diagLog), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cacheDir, "kernel_run.ptx"), []byte(ptxBody), 0o644); err != nil {
		t.Fatal(err)
	}
	if len(mcprofReport) > 0 {
		if err := os.WriteFile(filepath.Join(cacheDir, "mcprofiler_report.json"), mcprofReport, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestFocusedNoFinishSubprocessExposesAll19ToolsAndCandidateRefsWithoutRawStderr(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()

	baseBytes, err := os.ReadFile(filepath.Join(f.dir, "base.c"))
	if err != nil {
		t.Fatal(err)
	}
	rootSHA := sha256HexBytes(baseBytes)

	var score search.ScoreOutcome
	rep := f.judged(&score, kernelSource(60, "int tuned = 1;"), "score", "root", "tiling")
	if !score.Accepted || rep.SourceSHA256 == "" {
		t.Fatalf("expected accepted scored candidate, got rep=%+v score=%+v", rep, score)
	}

	mcprofFixture, err := os.ReadFile(filepath.Join("..", "..", "testdata", "profilers", "mcprofiler_report.json"))
	if err != nil {
		t.Fatal(err)
	}
	campDir := filepath.Join(f.root, "c1")
	seedCandidateCacheArtifacts(t, campDir, rootSHA, 24, 0,
		".version 8.0\n.target sm_89\n.visible .entry kernel_run() {\n  ld.global.f32 %f1, [%rd1];\n  ret;\n}\n",
		nil,
	)
	seedCandidateCacheArtifacts(t, campDir, rep.SourceSHA256, 48, 4096,
		".version 8.0\n.target sm_89\n.visible .entry kernel_run() {\n  ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd1];\n  ret;\n}\n",
		mcprofFixture,
	)

	// Start a real managed-mode MCP subprocess (--tools campaign --no-finish c1).
	c := f.mcp("--tools", "campaign", "--no-finish", "c1")
	var listed struct {
		Tools []struct {
			Name        string         `json:"name"`
			InputSchema map[string]any `json:"inputSchema"`
		} `json:"tools"`
	}
	c.request("tools/list", map[string]any{}, &listed)
	if len(listed.Tools) != 19 {
		var names []string
		for _, tl := range listed.Tools {
			names = append(names, tl.Name)
		}
		t.Fatalf("expected exactly 19 focused --no-finish tools, got %d: %v", len(listed.Tools), names)
	}
	seen := map[string]map[string]any{}
	for _, tl := range listed.Tools {
		seen[tl.Name] = tl.InputSchema
	}
	for _, blocked := range []string{"campaign_start", "campaign_finish", "screen"} {
		if _, ok := seen[blocked]; ok {
			t.Fatalf("expected %s hidden in focused --no-finish mode", blocked)
		}
	}
	if _, ok := seen["read_hashlines"]; !ok {
		t.Fatalf("expected read_hashlines exposed in focused --no-finish mode")
	}
	lintProps, _ := seen["lint_and_check_patch"]["properties"].(map[string]any)
	if _, ok := lintProps["hashline_edits"]; !ok {
		t.Fatalf("expected lint_and_check_patch to expose hashline_edits alongside read_hashlines")
	}

	// 1. read_hashlines without path/source falls back to active campaign parent (rep.ID) and returns line#hash anchors.
	var hashRes struct {
		Lines string `json:"lines"`
	}
	if msg := c.call("read_hashlines", map[string]any{"start_line": 1, "end_line": 2}, &hashRes); msg != "" {
		t.Fatalf("read_hashlines active-parent fallback failed: %s", msg)
	}
	firstLine := strings.Split(strings.TrimSpace(hashRes.Lines), "\n")[0]
	anchor, _, ok := strings.Cut(firstLine, "|")
	_, lineHash, okHash := strings.Cut(anchor, "#")
	if !ok || !okHash || len(strings.TrimSpace(lineHash)) == 0 {
		t.Fatalf("unexpected hashline format: %q", firstLine)
	}

	// 2. lint_and_check_patch with hashline_edits and omitted path/source validates against active campaign parent.
	var patchRes struct {
		OK bool `json:"ok"`
	}
	if msg := c.call("lint_and_check_patch", map[string]any{
		"hashline_edits": []map[string]any{{
			"op":         "replace",
			"start_line": 1,
			"start_hash": strings.TrimSpace(lineHash),
			"content":    "static const int latency_us = 45;",
		}},
	}, &patchRes); msg != "" || !patchRes.OK {
		t.Fatalf("lint_and_check_patch hashline_edits failed: msg=%q res=%+v", msg, patchRes)
	}

	// 3. lint, diag_ptxas, diag_compiler, diag_resource_diff (default control="root"), diag_ir, and profile_analyze all accept candidate refs.
	var lintRep map[string]any
	if msg := c.call("lint", map[string]any{"domain": "kernel", "path": rep.ID}, &lintRep); msg != "" {
		t.Fatalf("MCP lint by submission ID failed: %s", msg)
	}
	var ptxasRep map[string]any
	if msg := c.call("diag_ptxas", map[string]any{"path": rep.ID}, &ptxasRep); msg != "" {
		t.Fatalf("MCP diag_ptxas by submission ID failed: %s", msg)
	}
	if raw, _ := json.Marshal(ptxasRep); !strings.Contains(string(raw), "48") {
		t.Fatalf("expected 48 registers in diag_ptxas output, got %s", raw)
	}
	var compRep map[string]any
	if msg := c.call("diag_compiler", map[string]any{"path": "best"}, &compRep); msg != "" {
		t.Fatalf("MCP diag_compiler by 'best' ref failed: %s", msg)
	}
	var resDiffRep map[string]any
	if msg := c.call("diag_resource_diff", map[string]any{"candidate_path": rep.ID}, &resDiffRep); msg != "" {
		t.Fatalf("MCP diag_resource_diff with implicit root control failed: %s", msg)
	}
	if raw, _ := json.Marshal(resDiffRep); !strings.Contains(string(raw), "24") || !strings.Contains(string(raw), "48") {
		t.Fatalf("expected 24 -> 48 register delta in diag_resource_diff output, got %s", raw)
	}
	var irRep map[string]any
	if msg := c.call("diag_ir", map[string]any{"path": rep.ID, "control_path": "root", "format": "ptx"}, &irRep); msg != "" {
		t.Fatalf("MCP diag_ir by candidate refs failed: %s", msg)
	}
	var profRep struct {
		Schema string `json:"schema"`
	}
	if msg := c.call("profile_analyze", map[string]any{"parse_file": rep.ID, "backend": "mcprofiler"}, &profRep); msg != "" || profRep.Schema != "karsi-profile/v1" {
		t.Fatalf("MCP profile_analyze by submission ID failed: msg=%q rep=%+v", msg, profRep)
	}

	// 3b. Omitting path/parse_file on lint(domain="kernel"), diag_ptxas, diag_compiler, diag_ir, and profile_analyze falls back to active parent.
	if msg := c.call("lint", map[string]any{"domain": "kernel"}, &lintRep); msg != "" {
		t.Fatalf("MCP lint active-parent fallback failed: %s", msg)
	}
	if msg := c.call("diag_ptxas", map[string]any{}, &ptxasRep); msg != "" {
		t.Fatalf("MCP diag_ptxas active-parent fallback failed: %s", msg)
	}
	if msg := c.call("diag_compiler", map[string]any{}, &compRep); msg != "" {
		t.Fatalf("MCP diag_compiler active-parent fallback failed: %s", msg)
	}
	if msg := c.call("diag_ir", map[string]any{"format": "ptx"}, &irRep); msg != "" {
		t.Fatalf("MCP diag_ir active-parent fallback failed: %s", msg)
	}
	if msg := c.call("profile_analyze", map[string]any{"backend": "mcprofiler"}, &profRep); msg != "" || profRep.Schema != "karsi-profile/v1" {
		t.Fatalf("MCP profile_analyze active-parent fallback failed: msg=%q rep=%+v", msg, profRep)
	}

	// 4. Verify CLI parity on the exact same virtual candidate references in real subprocesses.
	runScopedCLI := func(cliArgs ...string) string {
		t.Helper()
		cmd := f.command(cliArgs...)
		cmd.Env = append(cmd.Env, "KARSI_ROOT="+f.root, "KARSI_CAMPAIGN_ROOT="+f.root, "KARSI_CAMPAIGN=c1")
		out, cerr := cmd.CombinedOutput()
		if cerr != nil {
			t.Fatalf("CLI %v failed: %v\n%s", cliArgs, cerr, out)
		}
		return string(out)
	}
	runScopedCLI("lint", "kernel", rep.ID)
	if out := runScopedCLI("diag", "ptxas", "--file", rep.ID); !strings.Contains(out, "48") {
		t.Fatalf("CLI diag ptxas --file %s missing 48 registers: %s", rep.ID, out)
	}
	runScopedCLI("diag", "compiler", "--file", "best")
	if out := runScopedCLI("diag", "resource-diff", "--candidate-log", rep.ID); !strings.Contains(out, "48") {
		t.Fatalf("CLI diag resource-diff --candidate-log %s missing register delta: %s", rep.ID, out)
	}
	runScopedCLI("diag", "ir", "--file", rep.ID, "--format", "ptx")
	if out := runScopedCLI("profile", "--backend", "mcprofiler", "--parse-file", rep.ID); !strings.Contains(out, "karsi-profile/v1") {
		t.Fatalf("CLI profile --parse-file %s missing karsi-profile/v1: %s", rep.ID, out)
	}
}

func TestOversizedParentSnapshotEmitsSymbolOutlineAndReconcilesPrompts(t *testing.T) {
	t.Parallel()
	ws1, ws2 := t.TempDir(), t.TempDir()
	var lines []string
	lines = append(lines,
		"import torch",
		"import triton",
		"import triton.language as tl",
		"",
		"@triton.jit",
		"def _paged_attn_fwd(Q, K, V, Out, stride_qb, BLOCK_M: tl.constexpr):",
	)
	for i := range 160 {
		lines = append(lines, fmt.Sprintf("    acc_%d = tl.load(Q + stride_qb * %d) # padded body line for >6 KiB threshold", i, i))
	}
	lines = append(lines,
		"",
		"class Model(torch.nn.Module):",
		"    def forward(self, q, k, v):",
		"        return q",
	)
	bigSrc := strings.Join(lines, "\n") + "\n"
	if len(bigSrc) <= session.MaxInlineSnapshotSourceBytes {
		t.Fatalf("fixture too small (%d bytes <= %d)", len(bigSrc), session.MaxInlineSnapshotSourceBytes)
	}
	refPath := filepath.Join(t.TempDir(), "baseline.py")
	if err := os.WriteFile(refPath, []byte(bigSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	st1 := session.PrestageWorkspaceBaseline(ws1, refPath)
	st2 := session.PrestageWorkspaceBaseline(ws2, refPath)

	view := search.CampaignNextView{
		Campaign:      "mla-oversized",
		Arch:          "sm_89",
		ObjectiveMode: "geomean",
		Parent:        search.CampaignParent{ID: "root", SourcePath: refPath},
		Workloads:     []string{"case 1: batch=32 seqlen=4096 heads=16 d=128"},
	}
	snap1, oversized := session.BuildWorkerSessionSnapshot(ws1, view, st1, 1, 2, []int{1, 2}, "short-kv")
	if !oversized {
		t.Fatalf("expected oversized=true for %d-byte kernel", len(bigSrc))
	}
	for _, want := range []string{"Symbol Outline:", "_paged_attn_fwd", "Model", `read_hashlines(path="./kernel.py", start_line=`} {
		if !strings.Contains(snap1, want) {
			t.Fatalf("oversized snapshot missing %q:\n%s", want, snap1)
		}
	}
	if strings.Contains(snap1, "acc_95 = tl.load") {
		t.Fatalf("oversized snapshot inlined middle body lines instead of symbol outline + head/tail preview")
	}

	l := &session.Launcher{
		Service:           &search.CampaignService{Root: "/tmp/karsi", WorkerCmd: []string{"/bin/karsi"}},
		Campaign:          "mla-oversized",
		Workspace:         ws1,
		Agent:             "claude",
		ToolPolicy:        "on_demand",
		AllowShell:        false,
		Snapshot:          snap1,
		OversizedSnapshot: oversized,
	}
	promptText := l.Prompt()
	if strings.Contains(promptText, "submit Turn 1 directly without calling Read") {
		t.Fatalf("oversized prompt still commands skipping Read:\n%s", promptText)
	}
	if !strings.Contains(promptText, "inspect the symbol outline in the inline Campaign Snapshot below") {
		t.Fatalf("oversized prompt missing outline-first Turn-1 rule:\n%s", promptText)
	}
	cmdNoShell, err := l.Command(filepath.Join(ws1, "mcp.json"))
	if err != nil {
		t.Fatal(err)
	}
	joinedNoShell := strings.Join(cmdNoShell, "\n")
	if strings.Contains(joinedNoShell, "without calling Read first") || !strings.Contains(joinedNoShell, "read_hashlines(path=..., start_line=..., end_line=...)") {
		t.Fatalf("oversized claude --system-prompt did not switch to symbol-span read:\n%s", joinedNoShell)
	}

	lShell := *l
	lShell.AllowShell = true
	cmdShell, err := lShell.Command(filepath.Join(ws1, "mcp.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(cmdShell, "\n"), "--append-system-prompt=") {
		t.Fatalf("expected --allow-shell=true to attach --append-system-prompt guidance")
	}

	lForcedOversized := *l
	lForcedOversized.ToolPolicy = "forced"
	forcedOversizedPrompt := lForcedOversized.Prompt()
	if strings.Contains(forcedOversizedPrompt, "instead of calling Read on the pre-staged kernel") {
		t.Fatalf("forced + oversized prompt contradicted symbol-outline read instruction:\n%s", forcedOversizedPrompt)
	}
	if !strings.Contains(forcedOversizedPrompt, "read only the target editable symbol span") || !strings.Contains(forcedOversizedPrompt, "Tool & Verifier Policy (FORCED)") {
		t.Fatalf("forced + oversized prompt missing reconciled FORCED + symbol-span rule:\n%s", forcedOversizedPrompt)
	}

	// Verify parallel sharded KV-cache prefix ratio remains >= 92% even on oversized >6 KiB kernels.
	snap2, _ := session.BuildWorkerSessionSnapshot(ws2, view, st2, 2, 2, []int{3, 4}, "long-kv")
	base := harness.RenderCampaignPrompt(harness.Tree{"campaign_prompt.md": harness.DefaultCampaignPromptTemplate}, harness.PromptRenderOptions{
		CampaignID:        "mla-oversized",
		WorkerBin:         "/bin/karsi",
		Root:              "/tmp/karsi",
		OversizedSnapshot: true,
	})
	p1 := session.AssembleWorkerPrompt(base, snap1)
	p2 := session.AssembleWorkerPrompt(base, snap2)
	ratio := float64(commonPrefixLen(p1, p2)) / float64(min(len(p1), len(p2)))
	if ratio < 0.92 {
		t.Fatalf("expected oversized sharded workers to share >=92%% static prefix, got %.1f%%", ratio*100)
	}
}

func TestCLIAndMCPSharedToolsParityKBGetOptEpisodeAndProfileAuto(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start()

	var score search.ScoreOutcome
	rep := f.judged(&score, kernelSource(55, "int fast = 2;"), "score", "root", "tiling")
	if !score.Accepted || rep.SourceSHA256 == "" {
		t.Fatalf("expected accepted score submission, got %+v", score)
	}

	// Seed an L2 opt-* episode in the campaign's memory root and verify both CLI `kb get opt-*`
	// and MCP `kb_get(id="opt-*")` resolve the exact same episode via internal/tools.LookupKBCardOrEpisode.
	addEpCmd := f.command("memory", "append",
		"--root", filepath.Join(f.root, "memory"),
		"--id", "opt-parity-ep",
		"--family", "tiling",
		"--verdict", "GAIN",
		"--summary", "Shared L2 opt episode resolved by both CLI kb get and MCP kb_get",
	)
	if out, err := addEpCmd.CombinedOutput(); err != nil {
		t.Fatalf("memory append opt-parity-ep: %v\n%s", err, out)
	}

	kbDir, err := filepath.Abs(filepath.Join("..", "..", "kb"))
	if err != nil {
		t.Fatal(err)
	}
	cliKB := f.command("kb", "get", "opt-parity-ep")
	cliKB.Env = append(cliKB.Env, "KARSI_CAMPAIGN=c1", "KARSI_CAMPAIGN_ROOT="+f.root, "KARSI_KB_DIR="+kbDir)
	cliKBOut, err := cliKB.CombinedOutput()
	if err != nil {
		t.Fatalf("CLI kb get opt-parity-ep failed: %v\n%s", err, cliKBOut)
	}
	if !strings.Contains(string(cliKBOut), "opt-parity-ep") || !strings.Contains(string(cliKBOut), "Shared L2 opt episode") {
		t.Fatalf("CLI kb get opt-parity-ep unexpected payload:\n%s", cliKBOut)
	}

	mc := f.mcp("--tools", "campaign", "--no-finish", "--kb-dir", kbDir, "c1")
	var mcpKB map[string]any
	if errTxt := mc.call("kb_get", map[string]any{"id": "opt-parity-ep"}, &mcpKB); errTxt != "" {
		t.Fatalf("MCP kb_get opt-parity-ep failed: %s", errTxt)
	}
	rawMCPKB, _ := json.Marshal(mcpKB)
	if !strings.Contains(string(rawMCPKB), "opt-parity-ep") || !strings.Contains(string(rawMCPKB), "Shared L2 opt episode") {
		t.Fatalf("MCP kb_get opt-parity-ep unexpected payload:\n%s", rawMCPKB)
	}

	// Seed an offline profiler artifact on the winning candidate and verify CLI `profile --backend auto --parse-file best`
	// and MCP `profile_analyze(backend="auto", parse_file="best")` resolve identically via tools.ArtifactResolver.
	mcprofFixture, err := os.ReadFile(filepath.Join("..", "..", "testdata", "profilers", "mcprofiler_report.json"))
	if err != nil {
		t.Fatal(err)
	}
	seedCandidateCacheArtifacts(t, filepath.Join(f.root, "c1"), rep.SourceSHA256, 32, 2048,
		".version 8.0\n.target sm_89\n.visible .entry kernel_run() {\n  ret;\n}\n",
		mcprofFixture,
	)

	cliProf := f.command("profile", "--backend", "auto", "--parse-file", "best")
	cliProf.Env = append(cliProf.Env, "KARSI_CAMPAIGN=c1", "KARSI_CAMPAIGN_ROOT="+f.root)
	cliProfOut, err := cliProf.CombinedOutput()
	if err != nil {
		t.Fatalf("CLI profile --backend auto --parse-file best failed: %v\n%s", err, cliProfOut)
	}
	if !strings.Contains(string(cliProfOut), "mcprofiler") {
		t.Fatalf("expected CLI profile --backend auto to parse mcprofiler report, got:\n%s", cliProfOut)
	}

	var mcpProf map[string]any
	if errTxt := mc.call("profile_analyze", map[string]any{"backend": "auto", "parse_file": "best"}, &mcpProf); errTxt != "" {
		t.Fatalf("MCP profile_analyze(backend=auto, parse_file=best) failed: %s", errTxt)
	}
	rawMCPProf, _ := json.Marshal(mcpProf)
	if !strings.Contains(string(rawMCPProf), "mcprofiler") {
		t.Fatalf("expected MCP profile_analyze to parse mcprofiler report, got:\n%s", rawMCPProf)
	}
}
