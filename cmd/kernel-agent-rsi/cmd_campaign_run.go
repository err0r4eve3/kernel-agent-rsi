package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

const (
	mcpServerName              = "kernel-agent-rsi"
	defaultCacheWriteReadRatio = 12.5
	estimatedCleanSnapshotToks = 8000
	maxParallelCampaignWorkers = 4
)

// agentLauncher runs a coding agent again and again on one campaign until the budget is used up.
type agentLauncher struct {
	service         *search.CampaignService
	campaign        string
	workspace       string
	harnessDir      string
	agent           string   // codex, claude or custom
	model           string   // optional strong/primary model
	fastModel       string   // optional cheaper execution/repair model (SoL-Pi v2 Model Switch)
	proxyUpstream   string   // optional HTTP(S) upstream URL for in-flight loopback Model Switch proxy
	allowShell      bool     // keep Bash/Glob/Grep built-in tools enabled on claude (default false for slim context)
	isolateAgentGPU bool     // mask *_VISIBLE_DEVICES=-1 on agent process while passing real GPU env to MCP
	extra           []string // custom: the whole command. codex and claude: arguments added before the prompt

	sessionLimit        time.Duration
	retryDelay          time.Duration
	maxSessions         int     // sessions of this launch; 0 means no limit
	maxIdle             int     // stop after this many sessions in a row without a submission
	maxThinkingTokens   int     // injected as MAX_THINKING_TOKENS for claude when unset (0 disables)
	maxOutputTokens     int     // injected as CLAUDE_CODE_MAX_OUTPUT_TOKENS for claude when unset (0 disables)
	cacheWriteReadRatio float64 // SoL-Pi economic compaction/rollover ratio (default 12.5; <=0 disables)
	workers             int     // parallel bucket-specialist workspaces (1..4, default 1)
	workerID            int     // 1-indexed worker slot when workers > 1
	bucketFocusCases    []int   // assigned shape bucket subset when workers > 1
	journalMu           *sync.Mutex
	nextSessionSeq      *atomic.Int64

	snapshot string // optional compact turn-1 snapshot rendered right before launching a session
}

// sessionRecord is one line of sessions/sessions.jsonl in the campaign directory.
type sessionRecord struct {
	Session     int             `json:"session"`
	Agent       string          `json:"agent"`
	Status      string          `json:"status,omitempty"`
	StartedAt   string          `json:"started_at"`
	Seconds     float64         `json:"seconds"`
	ExitCode    int             `json:"exit_code"`
	Error       string          `json:"error,omitempty"`
	Submissions int             `json:"submissions"`     // made during this session
	Usage       json.RawMessage `json:"usage,omitempty"` // tokens, when the agent reports them
	Log         string          `json:"log"`
}

func (l *agentLauncher) liveSurface() harness.Tree {
	dir := strings.TrimSpace(l.harnessDir)
	if dir == "" && l.service != nil {
		dir = harness.LiveHarnessDir(l.service.Root)
	}
	tree, _ := harness.LoadLiveSurface(dir)
	return tree
}

func (l *agentLauncher) prompt() string {
	workerBin := ""
	root := ""
	if l.service != nil {
		if len(l.service.WorkerCmd) > 0 {
			workerBin = l.service.WorkerCmd[0]
		}
		root = l.service.Root
	}
	base := harness.RenderCampaignPrompt(l.liveSurface(), l.campaign, workerBin, root)
	if strings.TrimSpace(l.snapshot) == "" {
		return base
	}
	return strings.TrimRight(base, "\n") + "\n\n" + strings.TrimSpace(l.snapshot) + "\n"
}

func buildSessionSnapshot(workspace string, st search.CampaignNextView, stagedPath string) string {
	return buildWorkerSessionSnapshot(workspace, st, stagedPath, 0, 1, nil)
}

func buildWorkerSessionSnapshot(workspace string, st search.CampaignNextView, stagedPath string, workerID, totalWorkers int, focusCases []int) string {
	var sb strings.Builder
	sb.WriteString("## Campaign Snapshot (Ready-to-Edit — Skip Startup campaign_next / workloads.json Reads)\n")
	if stagedPath != "" {
		rel := filepath.Base(stagedPath)
		fmt.Fprintf(&sb, "- Ready-to-edit file ./%s is already synced to parent %s: apply surgical Edit hunks directly (or pass inline edits/patch to campaign_submit, avoid full-file Write and skip startup Read / campaign_next / workloads.json reads; runtime int tensors like seqlens have no static values in workloads.json). Submit this path with parent=%q.\n", rel, st.Parent.ID, st.Parent.ID)
	} else {
		fmt.Fprintf(&sb, "- Current parent: %s (source_path=%s, gain=%.1f%%)\n", st.Parent.ID, st.Parent.SourcePath, st.Parent.GainPct)
	}
	if st.Arch != "" {
		fmt.Fprintf(&sb, "- Target arch: %s | objective: %s", st.Arch, st.ObjectiveMode)
		if st.Budget.MaxSubmissions != nil {
			fmt.Fprintf(&sb, " | quota: %d/%d submissions used", st.Budget.SubmissionsUsed, *st.Budget.MaxSubmissions)
		}
		sb.WriteString("\n")
	}
	for _, hf := range st.HardwareFacts {
		fmt.Fprintf(&sb, "- Hardware: %s\n", hf)
	}
	activeProfile := strings.TrimSpace(st.BestProfile)
	if activeProfile == "" {
		activeProfile = strings.TrimSpace(st.Parent.Profile)
	}
	if activeProfile == "" {
		activeProfile = strings.TrimSpace(st.BaselineProfile)
	}
	if activeProfile != "" {
		sb.WriteString("- Active Profiler Hotspot (anchor optimizations here):\n")
		for _, pl := range strings.Split(activeProfile, "\n") {
			if pl = strings.TrimSpace(pl); pl != "" {
				fmt.Fprintf(&sb, "  %s\n", pl)
			}
		}
	}
	if len(st.Headroom) > 0 {
		sb.WriteString("- Roofline Headroom:\n")
		for _, hl := range st.Headroom[:min(4, len(st.Headroom))] {
			fmt.Fprintf(&sb, "  %s\n", hl)
		}
	}
	if len(st.Workloads) > 0 {
		sb.WriteString("- Workloads:\n")
		for _, w := range st.Workloads {
			fmt.Fprintf(&sb, "  %s\n", w)
		}
	}
	if len(st.T0Redlines) > 0 {
		sb.WriteString("- T0 Redlines:\n")
		for _, rl := range st.T0Redlines {
			fmt.Fprintf(&sb, "  %s\n", rl)
		}
	}
	if len(st.RecommendedKBCards) > 0 {
		sb.WriteString("- Recommended KB cards (call kb_get(id) ONLY if needed):\n")
		for _, kc := range st.RecommendedKBCards {
			fmt.Fprintf(&sb, "  %s\n", kc)
		}
	}
	if strings.TrimSpace(st.PriorExperience) != "" {
		fmt.Fprintf(&sb, "- Prior experience: %s\n", st.PriorExperience)
	}
	if totalWorkers > 1 && workerID > 0 {
		fmt.Fprintf(&sb, "- Parallel bucket specialist (worker %d/%d): prioritize latency on bucket cases %v (while keeping all cases numerically valid); read next_state.team_delta on campaign_submit for peer breakthroughs, and the launcher will synthesize complementary specialists at finish.\n",
			workerID, totalWorkers, focusCases)
	}
	if workspace != "" {
		if info, err := os.Stat(filepath.Join(workspace, "NOTES.md")); err == nil && info.Size() > 0 {
			sb.WriteString("- Workspace NOTES.md exists: read it if resuming prior session notes.\n")
		}
	}
	src := strings.TrimSpace(st.Parent.Source)
	if src == "" && st.Parent.SourcePath != "" {
		if b, err := os.ReadFile(st.Parent.SourcePath); err == nil && len(b) <= 4096 {
			src = strings.TrimSpace(string(b))
		}
	}
	if src != "" && len(src) <= 4096 {
		ext := strings.TrimPrefix(filepath.Ext(st.Parent.SourcePath), ".")
		if ext == "" {
			ext = "python"
		}
		fmt.Fprintf(&sb, "\nCurrent parent source (`%s`):\n```%s\n%s\n```\n", st.Parent.ID, ext, src)
	}
	return sb.String()
}

func (l *agentLauncher) mcpArgs() []string {
	args := []string{"mcp", "--campaign-root", l.service.Root, "--no-finish",
		"--root", filepath.Join(l.service.Root, "memory"), "--queue-dir", filepath.Join(l.service.Root, "mcp-queue")}
	if l.workerID > 0 {
		args = append(args, "--worker", strconv.Itoa(l.workerID))
	}
	return args
}

// stopHookState counts how often the agent wanted to stop without a new submission in between.
type stopHookState struct {
	Submissions int64 `json:"submissions"`
	Idle        int   `json:"idle"`
}

// maxIdleStops is how often in a row the stop hook sends an agent back to work that submits nothing.
const maxIdleStops = 2

// shouldEconomicallyRolloverSession implements SoL-Pi Online Context Compact's economic gate:
// once the active session has banked >=1 submission, allow a clean turn-end rollover into a fresh
// dehydrated Campaign Snapshot session when either (a) the campaign entered plateau_escape (ArchivePivot
// benefits from fresh context without structural inertia), or (b) the latest turn's cached context replay
// exceeds cacheWriteReadRatio * estimatedCleanSnapshotToks.
func shouldEconomicallyRolloverSession(campaignDir string, madeProgress bool, cacheWriteReadRatio float64) (bool, string) {
	return shouldEconomicallyRolloverWorkerSession(campaignDir, 0, madeProgress, cacheWriteReadRatio)
}

func shouldEconomicallyRolloverWorkerSession(campaignDir string, workerID int, madeProgress bool, cacheWriteReadRatio float64) (bool, string) {
	if !madeProgress || cacheWriteReadRatio <= 0 || campaignDir == "" {
		return false, ""
	}
	if rs, ok := gateway.ReadRouteState(gateway.RouteStatePath(campaignDir)); ok && rs.Phase == "plateau_escape" {
		return true, "plateau_escape reached after progress"
	}
	sessDir := filepath.Join(campaignDir, "sessions")
	entries, err := os.ReadDir(sessDir)
	if err != nil {
		return false, ""
	}
	wantPrefix := ""
	if workerID > 0 {
		wantPrefix = fmt.Sprintf("w%d-", workerID)
	}
	var latestLog string
	var latestMod time.Time
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".log") {
			continue
		}
		if wantPrefix != "" && !strings.HasPrefix(name, wantPrefix) {
			continue
		}
		if wantPrefix == "" && strings.HasPrefix(name, "w") && strings.Contains(name, "-") {
			continue
		}
		if info, ierr := e.Info(); ierr == nil && (latestLog == "" || info.ModTime().After(latestMod)) {
			latestMod = info.ModTime()
			latestLog = filepath.Join(sessDir, name)
		}
	}
	if latestLog == "" {
		return false, ""
	}
	raw, err := os.ReadFile(latestLog)
	if err != nil || len(raw) == 0 {
		return false, ""
	}
	usageRaw := reportedUsage(raw)
	if len(usageRaw) == 0 {
		return false, ""
	}
	var u struct {
		InputTokens          int `json:"input_tokens"`
		CacheReadInputTokens int `json:"cache_read_input_tokens"`
		CachedInputTokens    int `json:"cached_tokens"`
	}
	if json.Unmarshal(usageRaw, &u) != nil {
		return false, ""
	}
	replayToks := max(u.CacheReadInputTokens, u.CachedInputTokens)
	if replayToks == 0 {
		replayToks = u.InputTokens
	}
	threshold := int(cacheWriteReadRatio * float64(estimatedCleanSnapshotToks))
	if threshold > 0 && replayToks >= threshold {
		return true, fmt.Sprintf("context replay %d tokens >= %.1fx snapshot ceiling (%d)", replayToks, cacheWriteReadRatio, threshold)
	}
	return false, ""
}

func cmdCampaignHook(ctx context.Context, s *search.CampaignService, id string) (any, error) {
	return cmdCampaignHookWithOpts(ctx, s, id, defaultCacheWriteReadRatio, 0)
}

func cmdCampaignHookWithOpts(ctx context.Context, s *search.CampaignService, id string, cacheWriteReadRatio float64, workerID int) (any, error) {
	if workerID > 0 {
		own := *s
		own.WorkerID = strconv.Itoa(workerID)
		s = &own
	}
	out, err := s.Next(ctx, tools.CampaignNextArgs{Campaign: id})
	if err != nil {
		return nil, err
	}
	next := out.(search.CampaignNextView)
	if next.State != "active" || next.Budget.Exhausted {
		return nil, nil // no output lets the agent stop
	}
	campDir := filepath.Join(s.Root, next.Campaign)
	sessDir := filepath.Join(campDir, "sessions")
	_ = os.MkdirAll(sessDir, 0o755)
	stateName := "stop-hook.json"
	if workerID > 0 {
		stateName = fmt.Sprintf("stop-hook-w%d.json", workerID)
	}
	path := filepath.Join(sessDir, stateName)
	unlock, lerr := proc.LockFile(ctx, path+".lock")
	if lerr == nil {
		defer unlock()
	}
	var st stopHookState
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st) // an unreadable count starts again
	}
	done := next.Budget.Progress()
	madeProgress := done > st.Submissions
	if madeProgress {
		st = stopHookState{Submissions: done}
	}
	st.Idle++
	b, err := json.Marshal(st)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		return nil, err
	}
	if st.Idle > maxIdleStops {
		return nil, nil
	}
	if rollover, _ := shouldEconomicallyRolloverWorkerSession(campDir, workerID, madeProgress, cacheWriteReadRatio); rollover {
		return nil, nil
	}
	reason := "The campaign still has budget. Submit the next surgical edit via campaign_submit (use inline edits/patch or Edit)."
	if len(next.Pending) > 0 {
		reason = "Submission " + next.Pending[0] + " is still being evaluated. Wait for it with campaign_result, then go on with campaign_submit."
	}
	return map[string]string{"decision": "block", "reason": reason}, nil
}

var gpuVisibleEnvKeys = []string{
	"CUDA_VISIBLE_DEVICES",
	"MACA_VISIBLE_DEVICES",
	"HIP_VISIBLE_DEVICES",
	"ROCR_VISIBLE_DEVICES",
}

func hostGPUEnv() map[string]string {
	out := make(map[string]string)
	for _, k := range gpuVisibleEnvKeys {
		if v, ok := os.LookupEnv(k); ok && strings.TrimSpace(v) != "" {
			out[k] = v
		}
	}
	return out
}

func agentGPUIsolationEnv(isolate bool) []string {
	if !isolate {
		return nil
	}
	// Only mask GPU visibility variables that are explicitly exported on the host and
	// forwarded into the MCP server config, so claude/custom MCP children on default
	// all-GPU hosts never accidentally inherit *-VISIBLE_DEVICES=-1.
	host := hostGPUEnv()
	if len(host) == 0 {
		return nil
	}
	out := make([]string, 0, len(host))
	for _, k := range gpuVisibleEnvKeys {
		if _, ok := host[k]; ok {
			out = append(out, k+"=-1")
		}
	}
	return out
}

func hasMalformedToolJSONEvent(stdout []byte) bool {
	low := strings.ToLower(string(stdout))
	return strings.Contains(low, "invalid_function_arguments") ||
		(strings.Contains(low, "function.arguments") && strings.Contains(low, "json")) ||
		(strings.Contains(low, "tool arguments") && strings.Contains(low, "json"))
}

func (l *agentLauncher) activeModel() string {
	if strings.TrimSpace(l.fastModel) != "" && strings.TrimSpace(l.proxyUpstream) == "" && l.service != nil && l.campaign != "" {
		rsPath := gateway.RouteStatePath(filepath.Join(l.service.Root, l.campaign))
		if rs, ok := gateway.ReadRouteState(rsPath); ok && (rs.RecommendedTier == "fast" || rs.Phase == "routine_repair") {
			return strings.TrimSpace(l.fastModel)
		}
	}
	return strings.TrimSpace(l.model)
}

func partitionBucketFocusCases(cases []search.CampaignCase, workerIdx, totalWorkers int) []int {
	if totalWorkers <= 1 || len(cases) == 0 {
		return nil
	}
	var out []int
	n := len(cases)
	start := (workerIdx * n) / totalWorkers
	end := ((workerIdx + 1) * n) / totalWorkers
	if start >= n {
		start = n - 1
	}
	if end <= start {
		end = min(n, start+1)
	}
	for _, cc := range cases[start:end] {
		out = append(out, cc.Case)
	}
	return out
}

// command builds one agent session. mcpConfig is a file in the common mcpServers format.
func (l *agentLauncher) command(mcpConfig string) ([]string, error) {
	selectedModel := l.activeModel()
	switch l.agent {
	case "codex":
		q := strconv.Quote // a Go string literal of a path is a valid TOML string
		args := make([]string, 0, len(l.mcpArgs()))
		for _, a := range l.mcpArgs() {
			args = append(args, q(a))
		}
		// Codex gives a server only HOME, PATH and the like. The evaluation needs the rest of the user's
		// environment as well, for example CUDA_VISIBLE_DEVICES and LD_LIBRARY_PATH.
		var names []string
		for _, kv := range proc.ChildEnv(false, nil) {
			if name, _, _ := strings.Cut(kv, "="); name != "" {
				names = append(names, q(name))
			}
		}
		slices.Sort(names)
		prefix := "mcp_servers." + mcpServerName + "."
		cmd := []string{"codex", "exec", "--skip-git-repo-check", "--json", "-s", "workspace-write",
			"-c", prefix + "command=" + q(l.service.WorkerCmd[0]),
			"-c", prefix + "args=[" + strings.Join(args, ",") + "]",
			"-c", prefix + "env_vars=[" + strings.Join(names, ",") + "]",
			"-c", prefix + "tool_timeout_sec=120",
			"-c", prefix + `default_tools_approval_mode="approve"`}
		if l.isolateAgentGPU {
			for _, k := range gpuVisibleEnvKeys {
				if v, ok := os.LookupEnv(k); ok && strings.TrimSpace(v) != "" {
					cmd = append(cmd, "-c", prefix+"env."+k+"="+q(v))
				}
			}
		}
		if selectedModel != "" {
			cmd = append(cmd, "-m", selectedModel)
		}
		return append(append(cmd, l.extra...), l.prompt()), nil
	case "claude":
		q := func(s string) string { return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'" }
		hook := q(l.service.WorkerCmd[0]) + " campaign hook --root " + q(l.service.Root) + " --campaign " + q(l.campaign)
		if l.cacheWriteReadRatio > 0 && l.cacheWriteReadRatio != defaultCacheWriteReadRatio {
			hook += fmt.Sprintf(" --cache-write-read-ratio %.2f", l.cacheWriteReadRatio)
		}
		if l.workerID > 0 {
			hook += fmt.Sprintf(" --worker-id %d", l.workerID)
		}
		settings, err := json.Marshal(harness.LoadSurfaceHooks(l.liveSurface(), hook))
		if err != nil {
			return nil, err
		}
		cmd := []string{"claude", "-p", "--output-format", "stream-json", "--verbose", "--permission-mode", "acceptEdits",
			"--strict-mcp-config", "--mcp-config=" + mcpConfig, "--settings=" + string(settings)}
		if l.allowShell {
			cmd = append(cmd, "--allowedTools=mcp__"+mcpServerName+",Read,Edit,Write,Glob,Grep,Bash(cp:*),Bash(diff:*)")
		} else {
			// Physically unload 20+ unused built-in tool schemas (Bash/Task/WebFetch/Cron/etc.) and global skills
			// so Turn-1 prefix shrinks ~9x, MCP tools load eagerly without ToolSearch, and agents never stall on blocked ad-hoc python runs.
			cmd = append(cmd,
				"--disable-slash-commands",
				"--tools=Read,Edit,Write",
				"--system-prompt=You are an expert GPU kernel optimization engineer. The pre-staged kernel file in the working directory is already synced to the current best parent; apply surgical Edit hunks (or pass inline edits/patch to campaign_submit, avoid full-file Write) and keep internal reasoning concise (<1500 tokens). Evaluate candidates via campaign_submit(purpose=\"quick\", auto_promote=true, wait_seconds=90) and read inline case_us and next_state. Shell execution is disabled; campaign_submit compiles, checks correctness, and benchmarks on the GPU.",
				"--allowedTools=mcp__"+mcpServerName+",Read,Edit,Write",
			)
		}
		if selectedModel != "" {
			cmd = append(cmd, "--model", selectedModel)
		}
		return append(append(cmd, l.extra...), "--", l.prompt()), nil
	case "custom":
		if len(l.extra) == 0 {
			return nil, errors.New("--agent custom needs a command after --, for example: -- my-agent --mcp {mcp_config} {prompt}")
		}
		fill := strings.NewReplacer("{prompt}", l.prompt(), "{mcp_config}", mcpConfig, "{workspace}", l.workspace)
		cmd := make([]string, 0, len(l.extra))
		for _, a := range l.extra {
			cmd = append(cmd, fill.Replace(a))
		}
		return cmd, nil
	}
	return nil, fmt.Errorf("--agent must be codex, claude or custom, not %q", l.agent)
}

func (l *agentLauncher) status(ctx context.Context) (search.CampaignNextView, error) {
	out, err := l.service.Next(ctx, tools.CampaignNextArgs{Campaign: l.campaign})
	if err != nil {
		return search.CampaignNextView{}, err
	}
	return out.(search.CampaignNextView), nil
}

func (l *agentLauncher) startModelSwitchProxy() (*gateway.Gateway, []string, error) {
	rawUp := strings.TrimSpace(l.proxyUpstream)
	if rawUp == "" || strings.TrimSpace(l.fastModel) == "" || l.service == nil || l.campaign == "" {
		return nil, nil, nil
	}
	u, err := url.Parse(rawUp)
	if err != nil || u.Host == "" {
		return nil, nil, fmt.Errorf("invalid --proxy-upstream %q", rawUp)
	}
	host := u.Hostname()
	logicalHost := host
	if net.ParseIP(host) != nil || strings.EqualFold(host, "localhost") {
		logicalHost = "model-switch.karsi.internal"
	}
	var injs []gateway.HeaderInjection
	switch l.agent {
	case "claude":
		if k := strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY")); k != "" {
			injs = append(injs, gateway.HeaderInjection{Header: "x-api-key", SecretValue: k})
		}
		if k := strings.TrimSpace(os.Getenv("ANTHROPIC_AUTH_TOKEN")); k != "" {
			injs = append(injs, gateway.HeaderInjection{Header: "Authorization", Prefix: "Bearer ", SecretValue: k})
		}
	case "codex":
		if k := strings.TrimSpace(os.Getenv("OPENAI_API_KEY")); k != "" {
			injs = append(injs, gateway.HeaderInjection{Header: "Authorization", Prefix: "Bearer ", SecretValue: k})
		}
	}
	gw, err := gateway.Start(gateway.Config{
		Rules: []gateway.EgressRule{{
			Hostnames:      []string{logicalHost},
			Upstream:       rawUp,
			AllowHTTP:      u.Scheme == "http",
			ReplaceHeaders: injs,
		}},
		DefaultUpstream: rawUp,
		AuditLogPath:    filepath.Join(l.service.Root, l.campaign, "sessions", "gateway_audit.jsonl"),
		CampaignID:      l.campaign,
		ModelSwitch: gateway.ModelSwitchConfig{
			StrongModel:    l.model,
			FastModel:      l.fastModel,
			RouteStatePath: gateway.RouteStatePath(filepath.Join(l.service.Root, l.campaign)),
		},
	})
	if err != nil {
		return nil, nil, err
	}
	var env []string
	if l.agent == "claude" {
		env = append(env, "ANTHROPIC_BASE_URL="+gw.URL())
		if strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY")) != "" {
			env = append(env, "ANTHROPIC_API_KEY="+gw.PlaceholderToken())
		}
		if strings.TrimSpace(os.Getenv("ANTHROPIC_AUTH_TOKEN")) != "" {
			env = append(env, "ANTHROPIC_AUTH_TOKEN="+gw.PlaceholderToken())
		}
	} else if l.agent == "codex" {
		env = append(env, "OPENAI_BASE_URL="+gw.URL()+"/v1")
		if strings.TrimSpace(os.Getenv("OPENAI_API_KEY")) != "" {
			env = append(env, "OPENAI_API_KEY="+gw.PlaceholderToken())
		}
	}
	return gw, env, nil
}

func (l *agentLauncher) runParallelWorkers(ctx context.Context) error {
	total := min(maxParallelCampaignWorkers, max(1, l.workers))
	if l.service != nil {
		l.service.WarmBaselineProfile(ctx, l.campaign)
	}
	st, err := l.status(ctx)
	if err != nil {
		return err
	}
	sessDir := filepath.Join(l.service.Root, l.campaign, "sessions")
	_ = os.MkdirAll(sessDir, 0o755)
	var seq atomic.Int64
	seq.Store(int64(nextSessionIndex(sessDir, filepath.Join(sessDir, "sessions.jsonl")) - 1))

	var jmu sync.Mutex
	var wg sync.WaitGroup
	errs := make([]error, total)
	for i := 0; i < total; i++ {
		child := *l
		child.workers = 1
		child.workerID = i + 1
		service := *l.service // what the launcher shows this agent counts as read by it
		service.WorkerID = strconv.Itoa(child.workerID)
		child.service = &service
		child.workspace = filepath.Join(l.workspace, fmt.Sprintf("worker-%d", i+1))
		child.bucketFocusCases = partitionBucketFocusCases(st.Cases, i, total)
		child.journalMu = &jmu
		child.nextSessionSeq = &seq
		if err := os.MkdirAll(child.workspace, 0o755); err != nil {
			return err
		}
		prestageWorkspaceBaseline(child.workspace, st.Parent.SourcePath)
		idx := i
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs[idx] = child.runSingleWorker(ctx, total)
		}()
	}
	wg.Wait()
	return errors.Join(errs...)
}

// run returns why the sessions ended. The error is set when the agent made no progress.
func (l *agentLauncher) run(ctx context.Context) error {
	if l.workers > 1 {
		return l.runParallelWorkers(ctx)
	}
	return l.runSingleWorker(ctx, 1)
}

func (l *agentLauncher) runSingleWorker(ctx context.Context, totalWorkers int) error {
	dir := filepath.Join(l.service.Root, l.campaign, "sessions")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	lockName := "lock"
	if l.workerID > 0 {
		lockName = fmt.Sprintf("lock.worker-%d", l.workerID)
	}
	lock, err := os.OpenFile(filepath.Join(dir, lockName), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer lock.Close()
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return fmt.Errorf("another launcher already runs campaign %s (%s): %w", l.campaign, lockName, err)
	}
	gw, proxyEnv, err := l.startModelSwitchProxy()
	if err != nil {
		return err
	}
	if gw != nil {
		defer gw.Close()
	}

	mcpFile := "mcp.json"
	if l.workerID > 0 {
		mcpFile = fmt.Sprintf("mcp-w%d.json", l.workerID)
	}
	mcpConfig := filepath.Join(dir, mcpFile)
	mcpEntry := map[string]any{"command": l.service.WorkerCmd[0], "args": l.mcpArgs()}
	if l.isolateAgentGPU {
		if gpuEnv := hostGPUEnv(); len(gpuEnv) > 0 {
			mcpEntry["env"] = gpuEnv
		}
	}
	b, err := json.MarshalIndent(map[string]any{"mcpServers": map[string]any{
		mcpServerName: mcpEntry,
	}}, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(mcpConfig, b, 0o644); err != nil {
		return err
	}
	journal := filepath.Join(dir, "sessions.jsonl")
	first := nextSessionIndex(dir, journal)

	if l.workerID <= 1 && l.service != nil {
		l.service.WarmBaselineProfile(ctx, l.campaign)
	}
	st, err := l.status(ctx)
	if err != nil {
		return err
	}
	staged := prestageWorkspaceBaseline(l.workspace, st.Parent.SourcePath)
	for n, idle := 0, 0; st.State == "active" && !st.Budget.Exhausted; n++ {
		if l.maxSessions > 0 && n >= l.maxSessions {
			fmt.Fprintf(os.Stderr, "session limit reached after %d sessions\n", n)
			return nil
		}
		if n > 0 || first > 1 {
			staged = syncWorkspaceParent(l.workspace, staged, st.Parent.SourcePath)
		}
		l.snapshot = buildWorkerSessionSnapshot(l.workspace, st, staged, l.workerID, totalWorkers, l.bucketFocusCases)
		command, err := l.command(mcpConfig)
		if err != nil {
			return err
		}
		limit := l.sessionLimit
		if b := st.Budget; b.MaxWallSeconds != nil {
			limit = min(limit, time.Duration(*b.MaxWallSeconds-b.WallSecondsUsed)*time.Second)
		}
		sessNum := first + n
		if l.nextSessionSeq != nil {
			sessNum = int(l.nextSessionSeq.Add(1))
		}
		rec := sessionRecord{
			Session:   sessNum,
			Agent:     l.agent,
			Status:    "running",
			StartedAt: time.Now().UTC().Format(time.RFC3339),
			Log:       uniqueWorkerSessionLogPath(dir, l.workerID, sessNum),
		}
		activeName := "active-session.json"
		if l.workerID > 0 {
			activeName = fmt.Sprintf("active-session-w%d.json", l.workerID)
		}
		activePath := filepath.Join(dir, activeName)
		if ab, merr := json.Marshal(rec); merr == nil {
			_ = os.WriteFile(activePath, append(ab, '\n'), 0o644)
		}
		fmt.Fprintf(os.Stderr, "session %d: %s, log %s\n", rec.Session, l.agent, rec.Log)
		before := st.Budget.Progress()
		runErr := l.sessionWithExtraEnv(ctx, command, limit, &rec, proxyEnv)
		_ = os.Remove(activePath)
		writeJournal := func(r sessionRecord) error {
			if l.journalMu != nil {
				l.journalMu.Lock()
				defer l.journalMu.Unlock()
			}
			return appendJSONLine(journal, r)
		}
		if ctx.Err() != nil {
			rec.Status = "canceled"
			if stAfter, serr := l.status(context.WithoutCancel(ctx)); serr == nil {
				rec.Submissions = max(0, int(stAfter.Budget.Progress()-before))
			}
			_ = writeJournal(rec)
			return ctx.Err()
		}
		if st, err = l.status(ctx); err != nil {
			rec.Status = "status_error"
			_ = writeJournal(rec)
			return err
		}
		rec.Submissions = int(st.Budget.Progress() - before)
		if runErr != nil {
			rec.Status = "failed"
		} else {
			rec.Status = "completed"
		}
		if jerr := writeJournal(rec); jerr != nil {
			return jerr
		}
		fmt.Fprintf(os.Stderr, "session %d ended after %.0f s: exit %d, %d submissions\n", rec.Session, rec.Seconds, rec.ExitCode, rec.Submissions)
		var notStarted *proc.StartError
		if errors.As(runErr, &notStarted) {
			return fmt.Errorf("cannot start the agent: %w", runErr)
		}
		if rec.Submissions > 0 {
			idle = 0
			continue
		}
		if idle++; idle >= l.maxIdle {
			return fmt.Errorf("the agent made no submission in %d sessions in a row; the last log is %s", idle, rec.Log)
		}
		select { // a failing login or endpoint would otherwise be hit without a pause
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Duration(idle) * l.retryDelay):
		}
	}
	return nil
}

func (l *agentLauncher) sessionEnv() []string {
	if l.agent != "claude" {
		return nil
	}
	var env []string
	if l.maxThinkingTokens > 0 && strings.TrimSpace(os.Getenv("MAX_THINKING_TOKENS")) == "" {
		env = append(env, "MAX_THINKING_TOKENS="+strconv.Itoa(l.maxThinkingTokens))
	}
	if l.maxOutputTokens > 0 && strings.TrimSpace(os.Getenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS")) == "" {
		env = append(env, "CLAUDE_CODE_MAX_OUTPUT_TOKENS="+strconv.Itoa(l.maxOutputTokens))
	}
	return env
}

func nextSessionIndex(dir, journal string) int {
	maxIdx := 0
	if raw, err := os.ReadFile(journal); err == nil {
		for _, line := range bytes.Split(raw, []byte("\n")) {
			line = bytes.TrimSpace(line)
			if len(line) == 0 {
				continue
			}
			var r struct {
				Session int `json:"session"`
			}
			if json.Unmarshal(line, &r) == nil && r.Session > maxIdx {
				maxIdx = r.Session
			}
		}
	}
	if ents, err := os.ReadDir(dir); err == nil {
		for _, ent := range ents {
			name := ent.Name()
			if !strings.HasSuffix(name, ".log") {
				continue
			}
			stem := strings.TrimSuffix(name, ".log")
			if strings.HasPrefix(stem, "w") {
				if dash := strings.IndexByte(stem, '-'); dash > 0 {
					stem = stem[dash+1:]
				}
			}
			if dash := strings.IndexByte(stem, '-'); dash > 0 {
				stem = stem[:dash]
			}
			if n, err := strconv.Atoi(stem); err == nil && n > maxIdx {
				maxIdx = n
			}
		}
	}
	return maxIdx + 1
}

func uniqueSessionLogPath(dir string, sessionNum int) string {
	return uniqueWorkerSessionLogPath(dir, 0, sessionNum)
}

func uniqueWorkerSessionLogPath(dir string, workerID, sessionNum int) string {
	prefix := fmt.Sprintf("%03d", sessionNum)
	if workerID > 0 {
		prefix = fmt.Sprintf("w%d-%03d", workerID, sessionNum)
	}
	cand := filepath.Join(dir, prefix+".log")
	if _, err := os.Stat(cand); errors.Is(err, os.ErrNotExist) {
		return cand
	}
	return filepath.Join(dir, fmt.Sprintf("%s-%d.log", prefix, time.Now().UTC().Unix()))
}

func (l *agentLauncher) session(ctx context.Context, command []string, limit time.Duration, rec *sessionRecord) error {
	return l.sessionWithExtraEnv(ctx, command, limit, rec, nil)
}

func (l *agentLauncher) sessionWithExtraEnv(ctx context.Context, command []string, limit time.Duration, rec *sessionRecord, extraEnv []string) error {
	log, err := os.OpenFile(rec.Log, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer log.Close()
	env := append(append([]string{}, l.sessionEnv()...), agentGPUIsolationEnv(l.isolateAgentGPU)...)
	if l.workerID > 0 {
		env = append(env, workerEnv+"="+strconv.Itoa(l.workerID))
	}
	env = append(env, extraEnv...)
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: command, Dir: l.workspace, Timeout: limit, TermGrace: 10 * time.Second,
		Env:            env,
		InheritSecrets: true, // the agent logs in to its own model
		GuardOrphans:   true, Tee: log,
	})
	rec.Seconds, rec.ExitCode, rec.Usage = res.Duration.Seconds(), res.ExitCode, reportedUsage(res.Stdout)
	malformed := hasMalformedToolJSONEvent(res.Stdout) || hasMalformedToolJSONEvent(res.Stderr)
	if !malformed && l.service != nil && l.campaign != "" {
		gwAuditPath := filepath.Join(l.service.Root, l.campaign, "sessions", "gateway_audit.jsonl")
		if evs, gerr := gateway.ReadAuditLog(gwAuditPath); gerr == nil {
			for _, gev := range evs {
				if gev.ErrorKind == "malformed_tool_json" {
					malformed = true
					break
				}
			}
		}
	}
	if malformed && l.service != nil && l.campaign != "" {
		if db, derr := store.Open(filepath.Join(l.service.Root, "campaigns.db")); derr == nil {
			_, _, _ = db.RecordFriction(context.WithoutCancel(ctx), store.Friction{
				CampaignID: l.campaign,
				Source:     store.FrictionEngine,
				Kind:       "tool-error",
				PatternKey: "gateway.malformed_tool_json",
				Signature:  fmt.Sprintf("gateway:malformed_tool_json:session-%03d", rec.Session),
				Tool:       "agent_launcher",
				Text:       fmt.Sprintf("Gateway rejected malformed JSON in tool call arguments during agent session %d.", rec.Session),
				Evidence:   rec.Log,
			})
			_ = db.Close()
		}
	}
	if err != nil {
		rec.Error = err.Error()
	}
	return err
}

// reportedUsage finds the latest token count in the JSON lines that codex and claude print,
// supporting both exit-summary top-level {"usage":...} and in-flight claude stream-json
// {"type":"assistant","message":{"usage":...}} turns.
func reportedUsage(stdout []byte) json.RawMessage {
	lines := bytes.Split(stdout, []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		var ev struct {
			Usage   json.RawMessage `json:"usage"`
			Message struct {
				Usage json.RawMessage `json:"usage"`
			} `json:"message"`
		}
		if json.Unmarshal(lines[i], &ev) == nil {
			if len(ev.Usage) > 0 && string(ev.Usage) != "null" {
				return ev.Usage
			}
			if len(ev.Message.Usage) > 0 && string(ev.Message.Usage) != "null" {
				return ev.Message.Usage
			}
		}
	}
	return nil
}

func prestageWorkspaceBaseline(workspace, sourcePath string) string {
	if workspace == "" || sourcePath == "" {
		return ""
	}
	if err := os.MkdirAll(workspace, 0o755); err != nil {
		return ""
	}
	ext := filepath.Ext(sourcePath)
	if ext == "" {
		ext = ".py"
	}
	staged := filepath.Join(workspace, "kernel"+ext)
	if _, err := os.Stat(staged); errors.Is(err, os.ErrNotExist) {
		if srcBytes, rerr := os.ReadFile(sourcePath); rerr == nil {
			_ = os.WriteFile(staged, srcBytes, 0o644)
		}
	}
	return staged
}

func syncWorkspaceParent(workspace, staged, parentPath string) string {
	if staged == "" || parentPath == "" {
		return staged
	}
	parentBytes, err := os.ReadFile(parentPath)
	if err != nil || len(parentBytes) == 0 {
		return staged
	}
	curBytes, cerr := os.ReadFile(staged)
	if cerr == nil && bytes.Equal(curBytes, parentBytes) {
		return staged
	}
	if cerr == nil && len(curBytes) > 0 {
		ext := filepath.Ext(staged)
		if ext == "" {
			ext = ".py"
		}
		_ = os.WriteFile(filepath.Join(workspace, "kernel.prev_session"+ext), curBytes, 0o644)
	}
	_ = os.WriteFile(staged, parentBytes, 0o644)
	return staged
}

func appendJSONLine(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	return errors.Join(err, f.Close())
}

// cmdCampaignRun works through a campaign without supervision. Once the budget is used up, it re-tests the
// best kernel, closes the campaign and prints the final report.
func cmdCampaignRun(args []string) error {
	fs := flag.NewFlagSet("campaign run", flag.ExitOnError)
	root := fs.String("root", defaultCampaignRoot(), "directory of all campaigns (env KARSI_CAMPAIGN_ROOT)")
	l := &agentLauncher{}
	fs.StringVar(&l.campaign, "campaign", "", "campaign ID (default: the only active one)")
	fs.StringVar(&l.agent, "agent", "", "codex, claude, or custom (the command follows --, with {prompt}, {mcp_config} and {workspace})")
	fs.StringVar(&l.model, "model", "", "model of codex or claude (default: the agent's own setting)")
	fs.StringVar(&l.fastModel, "fast-model", "", "optional cheaper execution/repair model for state-driven Model Switch")
	fs.StringVar(&l.proxyUpstream, "proxy-upstream", "", "optional HTTP(S) LLM upstream URL for in-flight loopback Model Switch proxy")
	fs.StringVar(&l.workspace, "workspace", ".", "directory the agent works in; it keeps NOTES.md there")
	fs.StringVar(&l.harnessDir, "harness-dir", "", "live harness surface directory (default: <root>/rsi/live_harness)")
	fs.BoolVar(&l.allowShell, "allow-shell", false, "keep Bash/Glob/Grep tools enabled in claude sessions (default false for slim context)")
	fs.BoolVar(&l.isolateAgentGPU, "isolate-agent-gpu", true, "mask *_VISIBLE_DEVICES=-1 in the agent process while forwarding real GPU visibility to the MCP evaluation server")
	fs.DurationVar(&l.sessionLimit, "session-timeout", 2*time.Hour, "longest single agent session")
	fs.DurationVar(&l.retryDelay, "retry-delay", 30*time.Second, "pause after a session without a submission; grows with each one")
	fs.IntVar(&l.maxSessions, "max-sessions", 0, "stop after this many sessions (default: only the campaign budget stops it)")
	fs.IntVar(&l.maxIdle, "max-idle-sessions", 3, "stop after this many sessions in a row without a submission")
	fs.IntVar(&l.maxThinkingTokens, "max-thinking-tokens", 2048, "MAX_THINKING_TOKENS injected for claude sessions when unset (0 disables)")
	fs.IntVar(&l.maxOutputTokens, "max-output-tokens", 16384, "CLAUDE_CODE_MAX_OUTPUT_TOKENS injected for claude sessions when unset (0 disables)")
	fs.Float64Var(&l.cacheWriteReadRatio, "cache-write-read-ratio", defaultCacheWriteReadRatio, "cache write/read price ratio for economic session rollover (0 disables)")
	fs.IntVar(&l.workers, "workers", 1, "parallel shape-bucket specialist workspaces sharing the campaign ledger (1..4)")
	_ = fs.Parse(args)
	l.extra = fs.Args()
	ctx, stop := interruptContext()
	defer stop()

	var err error
	if l.service, err = newCampaignService(*root, campaignJudge{}); err != nil {
		return err
	}
	l.service.MaxWait = maxCLIWait
	if l.workspace, err = filepath.Abs(l.workspace); err != nil {
		return err
	}
	if err := os.MkdirAll(l.workspace, 0o755); err != nil {
		return err
	}
	st, err := l.status(ctx)
	if err != nil {
		return err
	}
	prestageWorkspaceBaseline(l.workspace, st.Parent.SourcePath)
	l.campaign = st.Campaign
	if b := st.Budget; b.MaxSubmissions == nil && b.MaxGPUSeconds == nil && b.MaxWallSeconds == nil && l.maxSessions == 0 {
		return errors.New("this campaign has no budget, so the launcher would never stop; pass --max-sessions")
	}
	runErr := l.run(ctx)
	if ctx.Err() != nil {
		return fmt.Errorf("interrupted; campaign %s is still active, run the same command to continue it", l.campaign)
	}
	// Only a used-up budget ends the campaign. Whatever else stopped the sessions can be put right.
	if st, err = l.status(ctx); err != nil {
		return errors.Join(runErr, err)
	}
	if st.State == "active" && !st.Budget.Exhausted {
		fmt.Fprintf(os.Stderr, "campaign %s is still active: run the same command to continue it, or campaign finish to re-test the best kernel and close it\n", l.campaign)
		return runErr
	}
	for {
		out, err := l.service.Finish(ctx, tools.CampaignFinishArgs{Campaign: l.campaign})
		if err != nil {
			return errors.Join(runErr, err)
		}
		if rep := out.(search.CampaignReport); rep.State == "closed" || len(rep.Pending) == 0 {
			return errors.Join(runErr, printJSON(rep))
		}
	}
}
