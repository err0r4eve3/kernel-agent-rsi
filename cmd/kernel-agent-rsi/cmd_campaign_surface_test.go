package main

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCampaignLauncherConsumesPromotedLiveHarnessSurface(t *testing.T) {
	root := t.TempDir()
	liveDir := harness.LiveHarnessDir(root)
	if err := os.MkdirAll(liveDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, "campaign_prompt.md"),
		[]byte("Evolved prompt for {campaign} using {worker_bin} under {root}."), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, "brief.md"),
		[]byte("Always run ablate before multi-stage rewrite."), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, "hooks.json"),
		[]byte(`{"hooks":{"Stop":[{"hooks":[{"type":"command","command":"echo evolved-stop-guard","timeout":5}]}]}}`), 0o644); err != nil {
		t.Fatal(err)
	}

	l := &session.Launcher{
		Service:  &search.CampaignService{Root: root, WorkerCmd: []string{"/usr/local/bin/kernel-agent-rsi"}},
		Campaign: "mla-decode",
		Agent:    "claude",
	}
	p := l.Prompt()
	if !strings.Contains(p, "Evolved prompt for mla-decode using /usr/local/bin/kernel-agent-rsi") {
		t.Fatalf("launcher did not read promoted campaign_prompt.md:\n%s", p)
	}
	if !strings.Contains(p, "Always run ablate before multi-stage rewrite.") {
		t.Fatalf("launcher did not read promoted brief.md:\n%s", p)
	}
	cmd, err := l.Command(filepath.Join(root, "mcp.json"))
	if err != nil {
		t.Fatalf("l.command: %v", err)
	}
	joined := strings.Join(cmd, " ")
	if !strings.Contains(joined, "evolved-stop-guard") {
		t.Fatalf("claude command settings missing promoted hooks.json Stop hook:\n%s", joined)
	}
	if !strings.Contains(joined, "--tools=Read,Edit,Write") || !strings.Contains(joined, "--disable-slash-commands") {
		t.Fatalf("expected slim built-in toolset by default on claude, got:\n%s", joined)
	}

	ws := t.TempDir()
	refFile := filepath.Join(ws, "reference.py")
	if err := os.WriteFile(refFile, []byte("import torch\nclass Model(torch.nn.Module):\n    pass\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	staged := session.PrestageWorkspaceBaseline(ws, refFile)
	snap, _ := session.BuildWorkerSessionSnapshot(ws, search.CampaignNextView{
		Campaign:      "mla-decode",
		Arch:          "rx7900xtx-gfx1100",
		ObjectiveMode: "geomean",
		Parent:        search.CampaignParent{ID: "root", SourcePath: refFile},
		Workloads:     []string{"case 1: q bfloat16[1 32 128]; k_cache bfloat16[1 1024 2 128]"},
	}, staged, 0, 1, nil, "")
	if !strings.Contains(snap, "./kernel.py") || !strings.Contains(snap, "class Model") || strings.Contains(snap, "NOTES.md") {
		t.Fatalf("unexpected Turn-1 snapshot:\n%s", snap)
	}
	if !strings.Contains(snap, "workloads.json") || !strings.Contains(snap, "PRIMARY 1-turn Action Fusion") || !strings.Contains(snap, "edits=[{search, replace}]") {
		t.Fatalf("expected Turn-1 snapshot to promote inline Action Fusion & skip workloads.json:\n%s", snap)
	}

	// Verify claude session env defaults (CLI default 32000, disabled 0, explicit 2048) & caller override respect.
	t.Setenv("MAX_THINKING_TOKENS", "")
	t.Setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "")
	l.MaxThinkingTokens = 32000
	l.MaxOutputTokens = 65536
	envCLIDefault := strings.Join(l.SessionEnv(), "\n")
	if !strings.Contains(envCLIDefault, "MAX_THINKING_TOKENS=32000") || !strings.Contains(envCLIDefault, "CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536") {
		t.Fatalf("expected CLI default claude sessionEnv to set MAX_THINKING_TOKENS=32000 and 65536 output cap, got %q", envCLIDefault)
	}
	l.MaxThinkingTokens = 0
	envDisabled := strings.Join(l.SessionEnv(), "\n")
	if strings.Contains(envDisabled, "MAX_THINKING_TOKENS=") || !strings.Contains(envDisabled, "CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536") {
		t.Fatalf("expected disabled maxThinkingTokens=0 to omit MAX_THINKING_TOKENS and keep 65536 output cap, got %q", envDisabled)
	}
	l.MaxThinkingTokens = 2048
	env := strings.Join(l.SessionEnv(), "\n")
	if !strings.Contains(env, "MAX_THINKING_TOKENS=2048") || !strings.Contains(env, "CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536") {
		t.Fatalf("expected explicit maxThinkingTokens=2048 injected in sessionEnv, got %q", env)
	}
	t.Setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "4096")
	env2 := strings.Join(l.SessionEnv(), "\n")
	if strings.Contains(env2, "CLAUDE_CODE_MAX_OUTPUT_TOKENS=65536") {
		t.Fatalf("expected caller CLAUDE_CODE_MAX_OUTPUT_TOKENS override to be respected, got %q", env2)
	}

	// Verify workspace parent resync on session resume preserves dirty draft in kernel.prev_session.py.
	dirtyDraft := []byte("# rejected draft s0009\n")
	championSrc := []byte("# champion s0007\n")
	champFile := filepath.Join(ws, "s0007.py")
	if err := os.WriteFile(staged, dirtyDraft, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(champFile, championSrc, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := session.SyncWorkspaceParent(ws, staged, champFile); err != nil {
		t.Fatalf("session.SyncWorkspaceParent: %v", err)
	}
	gotCur, _ := os.ReadFile(staged)
	gotBak, _ := os.ReadFile(filepath.Join(ws, "kernel.prev_session.py"))
	if string(gotCur) != string(championSrc) || string(gotBak) != string(dirtyDraft) {
		t.Fatalf("session.SyncWorkspaceParent mismatch: cur=%q bak=%q", gotCur, gotBak)
	}
}

func TestAgentLauncherGPUIsolationAndMalformedToolFriction(t *testing.T) {
	t.Setenv("MACA_VISIBLE_DEVICES", "8")
	t.Setenv("LITELLM_API_KEY", "dummy-credential-for-unit-test")

	masked := strings.Join(session.AgentGPUIsolationEnv(true), " ")
	if !strings.Contains(masked, "MACA_VISIBLE_DEVICES=-1") {
		t.Fatalf("missing MACA_VISIBLE_DEVICES=-1 in session.AgentGPUIsolationEnv: %q", masked)
	}
	if len(session.AgentGPUIsolationEnv(false)) != 0 {
		t.Fatalf("expected empty env when isolateAgentGPU=false")
	}

	root := t.TempDir()
	l := &session.Launcher{
		Service:         &search.CampaignService{Root: root, WorkerCmd: []string{"/usr/local/bin/kernel-agent-rsi"}},
		Campaign:        "c600-dense",
		Agent:           "codex",
		IsolateAgentGPU: true,
	}
	cmd, err := l.Command(filepath.Join(root, "mcp.json"))
	if err != nil {
		t.Fatalf("codex l.command: %v", err)
	}
	joined := strings.Join(cmd, " ")
	if !strings.Contains(joined, `mcp_servers.kernel-agent-rsi.env.MACA_VISIBLE_DEVICES="8"`) {
		t.Fatalf("expected real MACA_VISIBLE_DEVICES forwarded to MCP server config:\n%s", joined)
	}

	for _, kv := range proc.ChildEnv(false, nil) {
		if strings.HasPrefix(kv, "LITELLM_API_KEY=") {
			t.Fatalf("eval child env must strip LITELLM_API_KEY")
		}
	}

	if !session.HasMalformedToolJSONEvent([]byte(`{"type":"error","message":"invalid_function_arguments"}`)) {
		t.Fatalf("expected malformed tool JSON event detected")
	}
	if session.HasMalformedToolJSONEvent([]byte(`{"type":"turn.completed"}`)) {
		t.Fatalf("unexpected malformed tool JSON false positive")
	}

	// Session index & log allocation must never clobber an orphan 001.log left by an interrupted run.
	sessDir := filepath.Join(root, "c600-dense", "sessions")
	if err := os.MkdirAll(sessDir, 0o755); err != nil {
		t.Fatal(err)
	}
	orphanLog := filepath.Join(sessDir, "001.log")
	if err := os.WriteFile(orphanLog, []byte("precious tokens\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	journal := filepath.Join(sessDir, "sessions.jsonl")
	nextIdx := session.NextSessionIndex(sessDir, journal)
	if nextIdx != 2 {
		t.Fatalf("expected session.NextSessionIndex=2 when orphan 001.log exists without sessions.jsonl, got %d", nextIdx)
	}
	nonClobber := session.UniqueWorkerSessionLogPath(sessDir, 0, 1)
	if nonClobber == orphanLog {
		t.Fatalf("session.UniqueWorkerSessionLogPath must not return existing %s", orphanLog)
	}
}

func TestSoLPiEconomicRolloverModelSwitchAndParallelBucketSnapshots(t *testing.T) {
	root := t.TempDir()
	campID := "muse-long"
	campDir := filepath.Join(root, campID)
	sessDir := filepath.Join(campDir, "sessions")
	if err := os.MkdirAll(sessDir, 0o755); err != nil {
		t.Fatal(err)
	}

	// 1. Economic rollover defaults to 350k tokens (43.75 * 8000): stays false when no submission progress
	// or replay is below 350k (including Wave 3's 51k/121k plateau_escape hot sessions!).
	logPath := filepath.Join(sessDir, "001.log")
	_ = os.WriteFile(logPath, []byte(`{"type":"result","usage":{"input_tokens":4200,"cache_read_input_tokens":32000}}`+"\n"), 0o644)
	if ok, _ := session.ShouldEconomicallyRolloverWorkerSession(campDir, 0, false, session.DefaultCacheWriteReadRatio); ok {
		t.Fatalf("must not rollover when session made 0 submission progress")
	}
	if ok, _ := session.ShouldEconomicallyRolloverWorkerSession(campDir, 0, true, session.DefaultCacheWriteReadRatio); ok {
		t.Fatalf("must not rollover when cached replay (36.2k) is below 350k threshold")
	}

	// High cached replay (>=350k) via in-flight claude stream-json nested message.usage triggers clean rollover,
	// and per-worker log prefixes stay isolated (w1 log does not trigger w2 rollover).
	_ = os.Remove(logPath)
	w1Log := filepath.Join(sessDir, "w1-001.log")
	w2Log := filepath.Join(sessDir, "w2-002.log")
	_ = os.WriteFile(w1Log, []byte(`{"type":"assistant","message":{"usage":{"input_tokens":3000,"cache_read_input_tokens":357000}}}`+"\n"), 0o644)
	_ = os.WriteFile(w2Log, []byte(`{"type":"assistant","message":{"usage":{"input_tokens":1500,"cache_read_input_tokens":120000}}}`+"\n"), 0o644)
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(campDir, 1, true, session.DefaultCacheWriteReadRatio); !ok || !strings.Contains(why, "360000") {
		t.Fatalf("expected worker 1 economic rollover from nested message.usage (3k uncached + 357k cache_read = 360k), got ok=%v why=%q", ok, why)
	}
	if ok, _ := session.ShouldEconomicallyRolloverWorkerSession(campDir, 2, true, session.DefaultCacheWriteReadRatio); ok {
		t.Fatalf("worker 2 (121.5k replay) must not rollover due to worker 1 (360k) log")
	}

	// Wave 3 regression: plateau_escape must NOT cold-kill hot 51k or 121k sessions!
	if err := gateway.WriteRouteState(campDir, gateway.RouteState{
		Campaign:        campID,
		Phase:           "plateau_escape",
		RecommendedTier: "strong",
	}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		line string
	}{
		{"51k_plateau", `{"type":"system","subtype":"init","model":"glm-5.3"}` + "\n" + `{"type":"assistant","message":{"usage":{"input_tokens":300,"cache_read_input_tokens":50700}}}` + "\n"},
		{"121k_plateau", `{"type":"system","subtype":"init","model":"glm-5.3"}` + "\n" + `{"type":"assistant","message":{"usage":{"input_tokens":3000,"cache_read_input_tokens":118000}}}` + "\n"},
	} {
		_ = os.WriteFile(logPath, []byte(tc.line), 0o644)
		if ok, why := session.ShouldEconomicallyRolloverWorkerSession(campDir, 0, true, session.DefaultCacheWriteReadRatio); ok {
			t.Fatalf("%s: must NOT rollover hot session below 0.85*350k=297.5k even in plateau_escape: %s", tc.name, why)
		}
	}

	// Model context-window clamping: deepseek (128k window -> clamped to 96k) rolls over at 120k,
	// whereas glm-5.3 (1M window) stays hot at 120k.
	_ = gateway.WriteRouteState(campDir, gateway.RouteState{
		Campaign:        campID,
		Phase:           "routine_repair",
		RecommendedTier: "fast",
	})
	_ = os.WriteFile(logPath, []byte(`{"type":"system","subtype":"init","model":"deepseek-v4.1-flash"}`+"\n"+`{"type":"assistant","message":{"usage":{"input_tokens":2000,"cache_read_input_tokens":118000}}}`+"\n"), 0o644)
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(campDir, 0, true, session.DefaultCacheWriteReadRatio); !ok || !strings.Contains(why, "96000") {
		t.Fatalf("expected deepseek 120k replay to rollover at 96k clamped ceiling, got ok=%v why=%q", ok, why)
	}
	_ = os.WriteFile(logPath, []byte(`{"type":"system","subtype":"init","model":"glm-5.3"}`+"\n"+`{"type":"assistant","message":{"usage":{"input_tokens":2000,"cache_read_input_tokens":118000}}}`+"\n"), 0o644)
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(campDir, 0, true, session.DefaultCacheWriteReadRatio); ok {
		t.Fatalf("expected glm-5.3 120k replay to stay hot, got %s", why)
	}

	// Restore plateau_escape for the strong-model routing check below.
	if err := gateway.WriteRouteState(campDir, gateway.RouteState{
		Campaign:        campID,
		Phase:           "plateau_escape",
		RecommendedTier: "strong",
	}); err != nil {
		t.Fatal(err)
	}

	// 2. Session-level & loopback-proxy Model Switch selection.
	l := &session.Launcher{
		Service:   &search.CampaignService{Root: root, WorkerCmd: []string{"/bin/karsi"}},
		Campaign:  campID,
		Agent:     "claude",
		Model:     "glm-5.3",
		FastModel: "deepseek-v4.1-flash",
	}
	if got := l.ActiveModel(); got != "glm-5.3" {
		t.Fatalf("expected strong model in plateau_escape, got %q", got)
	}
	if err := gateway.WriteRouteState(campDir, gateway.RouteState{
		Campaign:        campID,
		Phase:           "routine_repair",
		RecommendedTier: "fast",
	}); err != nil {
		t.Fatal(err)
	}
	if got := l.ActiveModel(); got != "deepseek-v4.1-flash" {
		t.Fatalf("expected fast model in routine_repair, got %q", got)
	}
	cmd, err := l.Command(filepath.Join(sessDir, "mcp.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.Join(cmd, " "), "--model deepseek-v4.1-flash") {
		t.Fatalf("expected claude command to use switched fast model:\n%s", strings.Join(cmd, " "))
	}

	// Loopback proxy startup injects ANTHROPIC_BASE_URL + placeholder key.
	t.Setenv("ANTHROPIC_API_KEY", "dummy-key-for-proxy-test")
	l.ProxyUpstream = "http://127.0.0.1:18999"
	gw, proxyEnv, err := l.StartModelSwitchProxy(t.Context())
	if err != nil || gw == nil {
		t.Fatalf("startModelSwitchProxy: gw=%v err=%v", gw, err)
	}
	defer gw.Close()
	joinedEnv := strings.Join(proxyEnv, "\n")
	if !strings.Contains(joinedEnv, "ANTHROPIC_BASE_URL="+gw.URL()) || !strings.Contains(joinedEnv, "ANTHROPIC_API_KEY="+gw.PlaceholderToken()) {
		t.Fatalf("unexpected loopback proxy env:\n%s", joinedEnv)
	}
	l.Gateway = gw
	gwCmd, err := l.Command(filepath.Join(sessDir, "mcp.json"))
	if err != nil {
		t.Fatal(err)
	}
	l.Gateway = nil
	if !strings.Contains(strings.Join(gwCmd, " "), `"ANTHROPIC_BASE_URL":"`+gw.URL()+`"`) {
		t.Fatalf("expected claude --settings to pin gateway ANTHROPIC_BASE_URL=%s, got:\n%s", gw.URL(), strings.Join(gwCmd, " "))
	}

	// 3. Multi-bucket parallel worker case partitioning & snapshot specialization.
	cases := []search.CampaignCase{{Case: 1}, {Case: 2}, {Case: 3}, {Case: 4}}
	shardManifest := search.BuildBucketShards(cases, nil, 2)
	b0 := shardManifest.Shards[0].Cases
	b1 := shardManifest.Shards[1].Cases
	if len(b0) != 2 || b0[0] != 1 || b0[1] != 2 || len(b1) != 2 || b1[0] != 3 || b1[1] != 4 {
		t.Fatalf("unexpected 2-worker bucket split: b0=%v b1=%v", b0, b1)
	}
	ws := t.TempDir()
	ref := filepath.Join(ws, "ref.py")
	_ = os.WriteFile(ref, []byte("def f(x): return x\n"), 0o644)
	staged := session.PrestageWorkspaceBaseline(ws, ref)
	wsnap, _ := session.BuildWorkerSessionSnapshot(ws, search.CampaignNextView{
		Campaign:        campID,
		Parent:          search.CampaignParent{ID: "root", SourcePath: ref},
		BaselineProfile: "baseline (root) [tier=timeline_tracer+compiler_static backend=rocprofv3+profile_cmd+ir]:\nprofile: hotspots: _decode_stage1=74.2% (41.2us)",
		Headroom:        []string{"case 3 (memory_bound): headroom=38.4us (62%)"},
	}, staged, 2, 2, b1, shardManifest.Shards[1].Label)
	if !strings.Contains(wsnap, "worker 2/2") || !strings.Contains(wsnap, "[3 4]") || !strings.Contains(wsnap, "team_delta") {
		t.Fatalf("missing parallel bucket specialist guidance in snapshot:\n%s", wsnap)
	}
	if !strings.Contains(wsnap, "Active Profiler Hotspot") || !strings.Contains(wsnap, "_decode_stage1=74.2%") || !strings.Contains(wsnap, "Roofline Headroom:") {
		t.Fatalf("expected Turn-1 snapshot to render Active Profiler Hotspot and Roofline Headroom, got:\n%s", wsnap)
	}
	if !strings.Contains(wsnap, "PRIMARY 1-turn Action Fusion") || !strings.Contains(wsnap, "auto-scopes to your shard") {
		t.Fatalf("expected Turn-1 snapshot to promote Action Fusion and sharded ownership, got:\n%s", wsnap)
	}

	// 4. Unified Claude/Codex rollover usage parity & per-worker plateau_escape isolation.
	isoDir := filepath.Join(root, "iso-camp")
	isoSess := filepath.Join(isoDir, "sessions")
	_ = os.MkdirAll(isoSess, 0o755)
	_ = os.WriteFile(filepath.Join(isoSess, "001.log"),
		[]byte(`{"type":"result","num_turns":6,"usage":{"input_tokens":6000,"cache_read_input_tokens":180000,"output_tokens":600}}`+"\n"), 0o644)
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(isoDir, 0, true, 12.5); ok {
		t.Fatalf("cumulative Claude result (num_turns=6, avg 31k/turn) must NOT trigger false rollover: %s", why)
	}
	codexLog := filepath.Join(isoSess, "002.log")
	_ = os.WriteFile(codexLog,
		[]byte(`{"type":"turn.completed","usage":{"input_tokens":120000,"cached_input_tokens":112000,"output_tokens":500}}`+"\n"), 0o644)
	// Simulate coarse Linux ext4 mtime ticks where consecutive writes share the exact same timestamp.
	fixedTime := time.Unix(1700000000, 0)
	_ = os.Chtimes(filepath.Join(isoSess, "001.log"), fixedTime, fixedTime)
	_ = os.Chtimes(codexLog, fixedTime, fixedTime)
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(isoDir, 0, true, 12.5); !ok || !strings.Contains(why, "120000") {
		t.Fatalf("expected Codex turn.completed (120k replay) to trigger unified rollover, got ok=%v why=%q", ok, why)
	}
	norm := session.NormalizedSessionUsageJSON(codexLog, nil)
	if !strings.Contains(string(norm), `"input_tokens":8000`) || !strings.Contains(string(norm), `"cache_read_input_tokens":112000`) {
		t.Fatalf("expected canonical normalized Codex usage JSON, got %s", norm)
	}
	_ = os.WriteFile(filepath.Join(isoSess, "w1-001.log"),
		[]byte(`{"type":"assistant","message":{"usage":{"input_tokens":10000,"cache_read_input_tokens":300000}}}`+"\n"), 0o644)
	_ = os.WriteFile(filepath.Join(isoSess, "w2-001.log"),
		[]byte(`{"type":"assistant","message":{"usage":{"input_tokens":10000,"cache_read_input_tokens":300000}}}`+"\n"), 0o644)
	_ = gateway.WriteRouteState(isoDir, gateway.RouteState{Campaign: "iso-camp", Phase: "plateau_escape", RecommendedTier: "strong"})
	if err := os.WriteFile(search.WorkerRouteStatePath(isoDir, "1"),
		[]byte(`{"schema":"karsi-route-state/v1","campaign":"iso-camp","phase":"plateau_escape","recommended_tier":"strong"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(search.WorkerRouteStatePath(isoDir, "2"),
		[]byte(`{"schema":"karsi-route-state/v1","campaign":"iso-camp","phase":"routine_repair","recommended_tier":"fast"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(isoDir, 1, true, session.DefaultCacheWriteReadRatio); !ok || !strings.Contains(why, "plateau_escape") {
		t.Fatalf("expected worker 1 (310k >= 0.85*350k=297.5k) to rollover on its own plateau_escape, got ok=%v why=%q", ok, why)
	}
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(isoDir, 2, true, session.DefaultCacheWriteReadRatio); ok {
		t.Fatalf("worker 2 (310k < 350k, routine_repair) must NOT rollover due to worker 1 or global plateau_escape: %s", why)
	}
}

func TestCLICampaignSubmitPatchFileFusion(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	base := f.write("base.c", kernelSource(100, "/* BASE */"))
	var start search.CampaignNextView
	if err := f.try(&start, "start", "--campaign", "cli-fuse", "--baseline", base, "--adapter-spec", f.spec, "--config", f.cfg, "--max-submissions", "4"); err != nil {
		t.Fatalf("campaign start: %v", err)
	}
	patchPath := f.write("fast.patch", "<<<<<<< SEARCH\nstatic const int latency_us = 100;\n=======\nstatic const int latency_us = 35;\n>>>>>>> REPLACE\n")
	candPath := filepath.Join(f.dir, "fused_cand.c")
	var sub search.SubmissionReply
	if err := f.try(&sub, "submit", "--campaign", "cli-fuse", "--path", candPath, "--parent", "root", "--purpose", "quick", "--auto-promote", "--patch-file", patchPath, "--wait"); err != nil {
		t.Fatalf("campaign submit --patch-file: %v", err)
	}
	if sub.FusedEdits != 1 || sub.AutoPromotedFrom == "" || sub.Purpose != "score" {
		t.Fatalf("expected CLI --patch-file fused quick->score promotion, got %+v", sub)
	}
	b, err := os.ReadFile(candPath)
	if err != nil || !strings.Contains(string(b), "latency_us = 35") {
		t.Fatalf("expected fused_cand.c written with latency_us = 35, got %q err=%v", b, err)
	}

	// Verify campaign run --workers 2 end-to-end with a custom agent command produces distinct session IDs and real submissions.
	agentScript := f.write("fake_worker.sh", `#!/bin/sh
set -e
ws="$1"
patch_p="$ws/w.patch"
if echo "$ws" | grep -q "worker-1"; then
  printf '<<<<<<< SEARCH\nstatic const int latency_us = 35;\n=======\nstatic const int latency_us = 25;\n>>>>>>> REPLACE\n' > "$patch_p"
  "`+f.bin+`" campaign submit --root "`+f.root+`" --campaign cli-fuse --path "$ws/kernel.c" --parent cli-fuse-s0002 --purpose quick --patch-file "$patch_p" --wait >/dev/null
else
  printf '<<<<<<< SEARCH\nstatic const int latency_us = 35;\n=======\nstatic const int latency_us = 28;\n>>>>>>> REPLACE\n' > "$patch_p"
  "`+f.bin+`" campaign submit --root "`+f.root+`" --campaign cli-fuse --path "$ws/kernel.c" --parent cli-fuse-s0002 --purpose quick --patch-file "$patch_p" --wait >/dev/null
fi
`)
	runCmd := f.command("campaign", "run", "--root", f.root, "--campaign", "cli-fuse", "--workspace", filepath.Join(f.dir, "multi-ws"), "--workers", "2", "--max-sessions", "1", "--agent", "custom", "--", agentScript, "{workspace}")
	if out, err := runCmd.CombinedOutput(); err != nil {
		t.Fatalf("campaign run --workers 2 failed: %v\n%s", err, out)
	}
	jBytes, err := os.ReadFile(filepath.Join(f.root, "cli-fuse", "sessions", "sessions.jsonl"))
	if err != nil {
		t.Fatalf("read sessions.jsonl: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(jBytes)), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 worker session records, got:\n%s", jBytes)
	}
	seenSessions := map[int]bool{}
	for _, ln := range lines {
		var rec struct {
			Session int `json:"session"`
		}
		if err := json.Unmarshal([]byte(ln), &rec); err != nil {
			t.Fatalf("decode session record %q: %v", ln, err)
		}
		if rec.Session <= 0 || seenSessions[rec.Session] {
			t.Fatalf("expected positive distinct session IDs across parallel workers, got:\n%s", jBytes)
		}
		seenSessions[rec.Session] = true
	}
	dbCheck, err := store.OpenReadOnly(filepath.Join(f.root, "campaigns.db"))
	if err != nil {
		t.Fatalf("open campaigns.db: %v", err)
	}
	subs, err := dbCheck.ListSubmissions(context.Background(), "cli-fuse", "")
	_ = dbCheck.Close()
	if err != nil {
		t.Fatalf("ListSubmissions(cli-fuse): %v", err)
	}
	workerDone := 0
	for _, s := range subs {
		if s.ParentID == "cli-fuse-s0002" && s.State == store.SubmissionDone {
			workerDone++
		}
	}
	if workerDone != 2 {
		t.Fatalf("expected 2 finished worker submissions under cli-fuse-s0002, got %d (total=%d)", workerDone, len(subs))
	}

	// What the launcher showed a worker and what that worker submits must meet in the worker's own pool.
	raw, err := os.ReadFile(filepath.Join(f.root, "cli-fuse", "active_context_refs.json"))
	if err != nil {
		t.Fatal(err)
	}
	var attribution struct {
		Workers map[string]json.RawMessage `json:"workers"`
	}
	if err := json.Unmarshal(raw, &attribution); err != nil {
		t.Fatal(err)
	}
	if attribution.Workers["1"] == nil || attribution.Workers["2"] == nil {
		t.Fatalf("the submissions of the workers used the shared pool: %s", raw)
	}
}

func TestLauncherCancelJournalsAndPreservesPriorLogAndAuditCLI(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--campaign", "cli-cancel", "--max-submissions", "1")

	svc, err := newCampaignService(f.root, campaignJudge{})
	if err != nil {
		t.Fatalf("newCampaignService: %v", err)
	}
	ws := filepath.Join(f.dir, "cancel-ws")
	_ = os.MkdirAll(ws, 0o755)
	readyFile := filepath.Join(ws, "agent1.ready")
	slowAgent := f.write("slow_agent.sh", "#!/bin/sh\necho 'session1-marker'\ntouch "+strconv.Quote(readyFile)+"\nsleep 30\n")

	l := &session.Launcher{
		Service:      svc,
		Campaign:     "cli-cancel",
		Agent:        "custom",
		Workspace:    ws,
		SessionLimit: 30 * time.Second,
		RetryDelay:   time.Millisecond,
		MaxSessions:  1,
		MaxIdle:      2,
		Extra:        []string{slowAgent},
	}
	ctx1, cancel1 := context.WithCancel(context.Background())
	defer cancel1()
	go func() {
		deadline := time.Now().Add(15 * time.Second)
		for time.Now().Before(deadline) {
			if _, err := os.Stat(readyFile); err == nil {
				time.Sleep(30 * time.Millisecond)
				cancel1()
				return
			}
			time.Sleep(15 * time.Millisecond)
		}
		cancel1()
	}()
	_ = l.Run(ctx1)

	sessDir := filepath.Join(f.root, "cli-cancel", "sessions")
	log1Path := filepath.Join(sessDir, "001.log")
	log1Bytes, err := os.ReadFile(log1Path)
	if err != nil || !strings.Contains(string(log1Bytes), "session1-marker") {
		t.Fatalf("expected 001.log to capture session1-marker before cancel, got %q (err=%v)", log1Bytes, err)
	}
	jBytes1, err := os.ReadFile(filepath.Join(sessDir, "sessions.jsonl"))
	if err != nil || !strings.Contains(string(jBytes1), `"status":"canceled"`) {
		t.Fatalf("expected canceled session record in sessions.jsonl, got %q (err=%v)", jBytes1, err)
	}

	// Resume launcher with a quick agent that submits 1 valid kernel and finishes: must write 002.log without truncating 001.log!
	fastAgent := f.write("fast_agent.sh", `#!/bin/sh
echo 'session2-marker'
printf 'static const int latency_us = 45;\nint kernel_run(int a) { return a + latency_us; }\n' > "$1/cand.c"
"`+f.bin+`" campaign submit --root "`+f.root+`" --campaign cli-cancel --path "$1/cand.c" --parent root --purpose score --wait >/dev/null
`)
	runCmd := f.command("campaign", "run", "--root", f.root, "--campaign", "cli-cancel", "--workspace", ws, "--agent", "custom", "--", fastAgent, "{workspace}")
	if out, err := runCmd.CombinedOutput(); err != nil {
		t.Fatalf("resumed campaign run failed: %v\n%s", err, out)
	}
	log1After, _ := os.ReadFile(log1Path)
	if !strings.Contains(string(log1After), "session1-marker") {
		t.Fatalf("expected 001.log to remain intact after resume, got %q", log1After)
	}
	if _, err := os.Stat(filepath.Join(sessDir, "002.log")); err != nil {
		t.Fatalf("expected resumed session to write 002.log: %v", err)
	}

	// Exercise `campaign audit` CLI end-to-end on the closed campaign!
	var auditRep search.CampaignAuditReport
	f.run(&auditRep, "audit", "--campaign", "cli-cancel")
	if !auditRep.Passed {
		b, _ := json.MarshalIndent(auditRep, "", "  ")
		t.Fatalf("expected campaign audit CLI to pass on cli-cancel, got:\n%s", b)
	}

	// Exercise `campaign trace` CLI end-to-end in OTLP and Chrome Trace formats!
	var otlpDoc map[string]any
	f.run(&otlpDoc, "trace", "--campaign", "cli-cancel", "--format", "otlp")
	if otlpDoc["resourceSpans"] == nil {
		t.Fatalf("expected resourceSpans in campaign trace --format otlp output, got: %+v", otlpDoc)
	}
	chromeOut := filepath.Join(f.dir, "trace.chrome.json")
	var traceReceipt map[string]any
	f.run(&traceReceipt, "trace", "--campaign", "cli-cancel", "--format", "chrome", "--out", chromeOut)
	chromeBytes, err := os.ReadFile(chromeOut)
	if err != nil || !strings.Contains(string(chromeBytes), `"traceEvents"`) {
		t.Fatalf("expected traceEvents in %s, err=%v", chromeOut, err)
	}
}

func TestCmdKBPositionalQueryAndGetWithTrailingFlags(t *testing.T) {
	t.Parallel()
	kbDir := filepath.Join("..", "..", "kb")
	flags, pos := reorderTrailingFlags([]string{"dual32-argmax", "--dir", kbDir, "--limit", "3"})
	if len(pos) != 1 || pos[0] != "dual32-argmax" || len(flags) != 4 {
		t.Fatalf("unexpected reorderTrailingFlags result: flags=%v pos=%v", flags, pos)
	}
	if err := cmdKB([]string{"search", "dual32-argmax", "--dir", kbDir, "--arch", "sm_89", "--limit", "2"}); err != nil {
		t.Fatalf("cmdKB positional search failed: %v", err)
	}
	if err := cmdKB([]string{"get", "karsi::nvidia.sm80.ptx.dual32-argmax-vs-int64-pack", "--dir", kbDir}); err != nil {
		t.Fatalf("cmdKB positional get failed: %v", err)
	}
}

func TestNormalizeCampaignWaitArgsAcceptsNumericSeconds(t *testing.T) {
	t.Parallel()
	got := normalizeCampaignWaitArgs("result", []string{"--campaign", "c1", "--wait", "300"})
	want := "--campaign c1 --wait-seconds 300"
	if strings.Join(got, " ") != want {
		t.Fatalf("got %q, want %q", strings.Join(got, " "), want)
	}
	gotEq := normalizeCampaignWaitArgs("submit", []string{"--wait=120", "--purpose", "score"})
	if strings.Join(gotEq, " ") != "--wait --wait-seconds=120 --purpose score" {
		t.Fatalf("unexpected --wait=120 rewrite: %v", gotEq)
	}
	gotBool := normalizeCampaignWaitArgs("result", []string{"--wait", "--submission", "s1"})
	if strings.Join(gotBool, " ") != "--submission s1" {
		t.Fatalf("bare --wait on result should be dropped (waits by default): %v", gotBool)
	}
	gotFin := normalizeCampaignWaitArgs("finish", []string{"--campaign", "c1", "--wait", "45"})
	if strings.Join(gotFin, " ") != "--campaign c1 --wait-seconds 45" {
		t.Fatalf("finish --wait 45 rewrite mismatch: %v", gotFin)
	}
}

func TestPreToolUseWorkspaceSandboxHook(t *testing.T) {
	t.Parallel()
	ws := t.TempDir()
	outside := t.TempDir()
	campRoot := filepath.Join(ws, ".karsi")
	_ = os.MkdirAll(campRoot, 0o755)
	inFile := filepath.Join(ws, "kernel.py")
	outFile := filepath.Join(outside, "fi_harness.py")
	karsiFile := filepath.Join(campRoot, "eval.json")
	_ = os.WriteFile(inFile, []byte("# ok\n"), 0o644)
	_ = os.WriteFile(outFile, []byte("# secret harness\n"), 0o644)
	_ = os.WriteFile(karsiFile, []byte("{}\n"), 0o644)
	symlinkEscape := filepath.Join(ws, "link_harness.py")
	_ = os.Symlink(outFile, symlinkEscape)

	check := func(tool, field, val string) (map[string]any, bool) {
		raw, _ := json.Marshal(map[string]any{
			"hook_event_name": "PreToolUse",
			"tool_name":       tool,
			"cwd":             ws,
			"tool_input":      map[string]any{field: val},
		})
		return session.EvaluateCampaignHookInput(raw, ws, campRoot)
	}
	if dec, handled := check("Read", "file_path", inFile); !handled || dec != nil {
		t.Fatalf("expected workspace kernel.py allowed, got handled=%v dec=%+v", handled, dec)
	}
	if dec, handled := check("Read", "file_path", "kernel.py"); !handled || dec != nil {
		t.Fatalf("expected relative kernel.py allowed, got handled=%v dec=%+v", handled, dec)
	}
	for name, tc := range map[string]struct{ tool, field, val string }{
		"outside_abs":    {"Read", "file_path", outFile},
		"outside_rel":    {"Read", "file_path", "../escape.py"},
		"karsi_internal": {"Read", "file_path", karsiFile},
		"symlink_escape": {"Read", "file_path", symlinkEscape},
		"grep_outside":   {"Grep", "path", outside},
	} {
		dec, handled := check(tc.tool, tc.field, tc.val)
		hso, _ := dec["hookSpecificOutput"].(map[string]any)
		if !handled || hso["permissionDecision"] != "deny" {
			t.Fatalf("%s: expected PreToolUse deny, got handled=%v dec=%+v", name, handled, dec)
		}
	}
	if _, handled := session.EvaluateCampaignHookInput([]byte(`{"hook_event_name":"Stop"}`), ws, campRoot); handled {
		t.Fatalf("expected Stop hook event to fall through to stop-hook logic")
	}
}

func TestClaudeMidSessionZeroUsageRolloverAndBoundary(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	campDir := filepath.Join(root, "camp-cl")
	sessDir := filepath.Join(campDir, "sessions")
	_ = os.MkdirAll(sessDir, 0o755)
	logPath := filepath.Join(sessDir, "001.log")

	// Backdoor #2 regression: 35 short tool_result turns (>> old 28-turn cap, ~17k est tokens << 350k) must NOT rollover.
	var shortSB strings.Builder
	shortPayload := strings.Repeat("s", 500)
	for i := 0; i < 35; i++ {
		shortSB.WriteString(`{"type":"assistant","message":{"usage":{"input_tokens":0,"output_tokens":100},"content":[{"type":"tool_use","name":"campaign_submit"}]}}` + "\n")
		shortSB.WriteString(`{"type":"user","message":{"content":[{"type":"tool_result","content":"` + shortPayload + `"}]}}` + "\n")
	}
	if err := os.WriteFile(logPath, []byte(shortSB.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	if turns := session.CountClaudeCompletedToolResultBoundary(logPath); turns != 35 {
		t.Fatalf("expected 35 completed tool_result turns at boundary, got %d", turns)
	}
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(campDir, 0, true, session.DefaultCacheWriteReadRatio); ok {
		t.Fatalf("35 short tool turns (~17k est tokens << 350k) must NOT trigger rollover: %s", why)
	}

	// Positive case: 30 * 48KB tool_result turns (~368k est tokens >= 350k) triggers rollover.
	var sb strings.Builder
	bigPayload := strings.Repeat("x", 48000)
	for i := 0; i < 30; i++ {
		sb.WriteString(`{"type":"assistant","message":{"usage":{"input_tokens":0,"output_tokens":200},"content":[{"type":"tool_use","name":"campaign_submit"}]}}` + "\n")
		sb.WriteString(`{"type":"user","message":{"content":[{"type":"tool_result","content":"` + bigPayload + `"}]}}` + "\n")
	}
	if err := os.WriteFile(logPath, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	if turns := session.CountClaudeCompletedToolResultBoundary(logPath); turns != 30 {
		t.Fatalf("expected 30 completed tool_result turns at boundary, got %d", turns)
	}
	if ok, why := session.ShouldEconomicallyRolloverWorkerSession(campDir, 0, true, session.DefaultCacheWriteReadRatio); !ok || !strings.Contains(why, "estimated context replay") {
		t.Fatalf("expected zero-usage Claude stream-json rollover at >=350k, got ok=%v why=%q", ok, why)
	}
	// If an assistant tool_use is still in flight at the end of the log, boundary check must return 0.
	sb.WriteString(`{"type":"assistant","message":{"content":[{"type":"tool_use","name":"campaign_submit"}]}}` + "\n")
	_ = os.WriteFile(logPath, []byte(sb.String()), 0o644)
	if turns := session.CountClaudeCompletedToolResultBoundary(logPath); turns != 0 {
		t.Fatalf("expected boundary count=0 while tool_use is in flight, got %d", turns)
	}
}

func TestLauncherWallBudgetWithNoSessionTimeout(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	f.start("--max-wall-seconds", "12") // enough for a loaded machine to start the agent
	agent := f.write("agent.sh", "#!/bin/sh\ntrap '' TERM\necho running\nsleep 40\necho overran\n")
	f.run(&search.CampaignReport{}, "run", "--agent", "custom", "--session-timeout", "0", "--workspace", filepath.Join(f.dir, "ws"), "--", agent)
	dir := filepath.Join(f.root, "c1", "sessions")
	log, err := os.ReadFile(filepath.Join(dir, "001.log"))
	if err != nil || !strings.Contains(string(log), "running") || strings.Contains(string(log), "overran") {
		t.Fatalf("expected agent killed at campaign deadline: log=%q err=%v", log, err)
	}
	journal, err := os.ReadFile(filepath.Join(dir, "sessions.jsonl"))
	if err != nil || !strings.Contains(string(journal), "wall_budget_exhausted") {
		t.Fatalf("expected wall budget journal entry: %s err=%v", journal, err)
	}
}

func TestRelayFastModelFollowsAgent(t *testing.T) {
	t.Parallel()
	l := &session.Launcher{Campaign: "relay", Service: &search.CampaignService{Root: t.TempDir()}, Agent: "claude", Model: "claude-sonnet", FastModel: "glm-5.3"}
	if err := gateway.WriteRouteState(filepath.Join(l.Service.Root, l.Campaign), gateway.RouteState{Phase: "routine_repair", RecommendedTier: "fast"}); err != nil {
		t.Fatal(err)
	}
	ready := map[string]bool{"claude": true, "codex": true}
	for _, tc := range []struct{ target, want string }{{"codex", ""}, {"claude", "glm-5.3"}} {
		if !l.TryRelay("claude", "claude-sonnet", "glm-5.3", 2, ready) || l.Agent != tc.target {
			t.Fatalf("expected relay to %s, got %s", tc.target, l.Agent)
		}
		if got := l.ActiveModel(); got != tc.want {
			t.Fatalf("relay to %s: active model=%q want %q", l.Agent, got, tc.want)
		}
	}
}

func TestCleanGatewayRolloverZeroInterruptedRequestsAndTailSuppression(t *testing.T) {
	t.Parallel()
	// Tail suppression: <120s remaining must block sacrificial rollover.
	shortCtx, shortCancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer shortCancel()
	if session.RemainingWallAllowsRollover(shortCtx, search.CampaignBudget{}) {
		t.Fatal("expected rollover suppressed when ctx deadline < 120s")
	}
	maxW := int64(600)
	if session.RemainingWallAllowsRollover(context.Background(), search.CampaignBudget{MaxWallSeconds: &maxW, WallSecondsUsed: 500}) {
		t.Fatal("expected rollover suppressed when budget remaining wall < 120s")
	}
	if !session.RemainingWallAllowsRollover(context.Background(), search.CampaignBudget{MaxWallSeconds: &maxW, WallSecondsUsed: 300}) {
		t.Fatal("expected rollover allowed when 300s remains")
	}

	var hits atomic.Int32
	var brokenPipe atomic.Int32
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := hits.Add(1)
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		if n == 1 {
			// Turn 1 reports 400k cached tokens only in the final SSE event (claude log stays at 0).
			if _, err := io.WriteString(w, "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"input_tokens\":1000,\"cache_read_input_tokens\":400000,\"output_tokens\":200}}\n\n"); err != nil {
				brokenPipe.Add(1)
			}
			return
		}
		if _, err := io.WriteString(w, "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":500,\"cache_read_input_tokens\":1000,\"output_tokens\":50}}\n\n"); err != nil {
			brokenPipe.Add(1)
		}
	}))
	defer up.Close()

	f := newCampaignFixture(t)
	f.start("--max-submissions", "2", "--max-wall-seconds", "600")
	// Fake claude performs Turn 1 (upstream call 1 + submit), then sends Turn 2 immediately.
	// On session 1, the gateway must answer Turn 2 locally with session_rollover_handover
	// so claude exits 0 without hitting or breaking the upstream!
	f.write("claude", `#!/bin/sh
[ "$1" = --version ] && exit 0
n=$(cat count 2>/dev/null || echo 0); n=$((n+1)); echo $n > count
echo '{"type":"system","subtype":"init","model":"glm-5.3"}'
body=$(curl -sS -N -d '{"model":"glm-5.3","stream":true,"messages":[]}' "$ANTHROPIC_BASE_URL/v1/messages")
printf 'static const int latency_us = %d;\nint kernel_run(int a) {\n    return a + latency_us;\n}\n' $((90 - 10 * n)) > k.c
"`+f.bin+`" campaign submit --root "`+f.root+`" --campaign c1 --path k.c --parent root --purpose score --wait >/dev/null
echo '{"type":"assistant","message":{"usage":{"input_tokens":0,"output_tokens":0},"content":[{"type":"tool_use","name":"campaign_submit"}]}}'
echo '{"type":"user","message":{"content":[{"type":"tool_result","content":"ok"}]}}'
if [ "$n" = "1" ]; then
  resp=$(curl -sS -N -d '{"model":"glm-5.3","stream":true,"messages":[]}' "$ANTHROPIC_BASE_URL/v1/messages")
  echo "$resp" | grep -q 'end_turn' || exit 42
fi
exit 0
`)
	cmd := f.command("campaign", "run", "--root", f.root, "--campaign", "c1", "--workspace", filepath.Join(f.dir, "ws"),
		"--agent", "claude", "--proxy-upstream", up.URL)
	cmd.Env = append(cmd.Env, "PATH="+f.dir+":"+os.Getenv("PATH"))
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("campaign run: %v\n%s", err, out)
	}
	if brokenPipe.Load() != 0 {
		t.Fatalf("expected 0 upstream broken pipes, got %d", brokenPipe.Load())
	}
	if hits.Load() != 2 {
		t.Fatalf("expected exactly 2 upstream hits (1 per session; Turn 2 of session 1 handed over locally), got %d", hits.Load())
	}
	raw, err := os.ReadFile(filepath.Join(f.root, "c1", "sessions", "sessions.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var recs []session.Record
	for line := range strings.Lines(string(raw)) {
		var r session.Record
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatal(err)
		}
		recs = append(recs, r)
	}
	if len(recs) != 2 || recs[0].Status != "rolled_over" || recs[0].ExitCode != 0 || recs[0].Interrupted != 0 {
		t.Fatalf("expected clean rolled_over session 1 (exit 0, interrupted 0), got %+v", recs)
	}
	var rep search.CampaignAuditReport
	out, _ := f.command("campaign", "audit", "--root", f.root, "--campaign", "c1").Output()
	if err := json.Unmarshal(out, &rep); err != nil {
		t.Fatalf("audit: %v\n%s", err, out)
	}
	i := slices.IndexFunc(rep.Checks, func(c search.AuditCheck) bool { return c.Name == "session_token_parity" })
	if i < 0 || !rep.Checks[i].Passed || strings.Contains(rep.Checks[i].Detail, "interrupted") {
		t.Fatalf("expected clean token parity with 0 interrupted requests, got %+v", rep.Checks)
	}
}
