package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

const mcpServerName = "kernel-agent-rsi"

// agentLauncher runs a coding agent again and again on one campaign until the budget is used up.
type agentLauncher struct {
	service         *search.CampaignService
	campaign        string
	workspace       string
	harnessDir      string
	agent           string   // codex, claude or custom
	model           string   // optional
	allowShell      bool     // keep Bash/Glob/Grep built-in tools enabled on claude (default false for slim context)
	isolateAgentGPU bool     // mask *_VISIBLE_DEVICES=-1 on agent process while passing real GPU env to MCP
	extra           []string // custom: the whole command. codex and claude: arguments added before the prompt

	sessionLimit      time.Duration
	retryDelay        time.Duration
	maxSessions       int // sessions of this launch; 0 means no limit
	maxIdle           int // stop after this many sessions in a row without a submission
	maxThinkingTokens int // injected as MAX_THINKING_TOKENS for claude when unset (0 disables)
	maxOutputTokens   int // injected as CLAUDE_CODE_MAX_OUTPUT_TOKENS for claude when unset (0 disables)

	snapshot string // optional compact turn-1 snapshot rendered right before launching a session
}

// sessionRecord is one line of sessions/sessions.jsonl in the campaign directory.
type sessionRecord struct {
	Session     int             `json:"session"`
	Agent       string          `json:"agent"`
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
	var sb strings.Builder
	sb.WriteString("## Campaign Snapshot (Ready-to-Edit — Skip Startup campaign_next / workloads.json Reads)\n")
	if stagedPath != "" {
		rel := filepath.Base(stagedPath)
		fmt.Fprintf(&sb, "- Ready-to-edit file ./%s is already synced to parent %s: apply surgical Edit hunks directly (avoid full-file Write and skip startup Read / campaign_next / workloads.json reads; runtime int tensors like seqlens have no static values in workloads.json). Submit this path with parent=%q.\n", rel, st.Parent.ID, st.Parent.ID)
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
	return []string{"mcp", "--campaign-root", l.service.Root, "--no-finish",
		"--root", filepath.Join(l.service.Root, "memory"), "--queue-dir", filepath.Join(l.service.Root, "mcp-queue")}
}

// stopHookState counts how often the agent wanted to stop without a new submission in between.
type stopHookState struct {
	Submissions int64 `json:"submissions"`
	Idle        int   `json:"idle"`
}

// maxIdleStops is how often in a row the stop hook sends an agent back to work that submits nothing.
const maxIdleStops = 2

// cmdCampaignHook answers the Stop hook of an agent: it keeps the session going while the campaign has
// budget. The launcher installs it for Claude Code. Codex runs a hook only after the user trusted it or
// with the trust check off for every hook, so Codex continues in a new session instead.
func cmdCampaignHook(ctx context.Context, s *search.CampaignService, id string) (any, error) {
	out, err := s.Next(ctx, tools.CampaignNextArgs{Campaign: id})
	if err != nil {
		return nil, err
	}
	next := out.(search.CampaignNextView)
	if next.State != "active" || next.Budget.Exhausted {
		return nil, nil // no output lets the agent stop
	}
	path := filepath.Join(s.Root, next.Campaign, "sessions", "stop-hook.json")
	var st stopHookState
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st) // an unreadable count starts again
	}
	if done := next.Budget.Progress(); done > st.Submissions {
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
	reason := "The campaign still has budget. Call campaign_next and submit the next kernel."
	if len(next.Pending) > 0 {
		reason = "Submission " + next.Pending[0] + " is still being evaluated. Wait for it with campaign_result, then go on with campaign_next."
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

// command builds one agent session. mcpConfig is a file in the common mcpServers format.
func (l *agentLauncher) command(mcpConfig string) ([]string, error) {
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
		if l.model != "" {
			cmd = append(cmd, "-m", l.model)
		}
		return append(append(cmd, l.extra...), l.prompt()), nil
	case "claude":
		q := func(s string) string { return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'" }
		hook := q(l.service.WorkerCmd[0]) + " campaign hook --root " + q(l.service.Root) + " --campaign " + q(l.campaign)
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
				"--system-prompt=You are an expert GPU kernel optimization engineer. The pre-staged kernel file in the working directory is already synced to the current best parent; apply surgical Edit hunks (avoid full-file Write) and keep internal reasoning concise (<1500 tokens). Evaluate candidates via campaign_submit(purpose=\"quick\", auto_promote=true, wait_seconds=90) and read inline case_us and next_state. Shell execution is disabled; campaign_submit compiles, checks correctness, and benchmarks on the GPU.",
				"--allowedTools=mcp__"+mcpServerName+",Read,Edit,Write",
			)
		}
		if l.model != "" {
			cmd = append(cmd, "--model", l.model)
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

// run returns why the sessions ended. The error is set when the agent made no progress.
func (l *agentLauncher) run(ctx context.Context) error {
	dir := filepath.Join(l.service.Root, l.campaign, "sessions")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	lock, err := os.OpenFile(filepath.Join(dir, "lock"), os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer lock.Close()
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return fmt.Errorf("another launcher already runs campaign %s: %w", l.campaign, err)
	}
	mcpConfig := filepath.Join(dir, "mcp.json")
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
	old, err := os.ReadFile(journal)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	first := bytes.Count(old, []byte("\n")) + 1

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
		l.snapshot = buildSessionSnapshot(l.workspace, st, staged)
		command, err := l.command(mcpConfig)
		if err != nil {
			return err
		}
		limit := l.sessionLimit
		if b := st.Budget; b.MaxWallSeconds != nil {
			limit = min(limit, time.Duration(*b.MaxWallSeconds-b.WallSecondsUsed)*time.Second)
		}
		rec := sessionRecord{Session: first + n, Agent: l.agent, StartedAt: time.Now().UTC().Format(time.RFC3339)}
		rec.Log = filepath.Join(dir, fmt.Sprintf("%03d.log", rec.Session))
		fmt.Fprintf(os.Stderr, "session %d: %s, log %s\n", rec.Session, l.agent, rec.Log)
		runErr := l.session(ctx, command, limit, &rec)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		before := st.Budget.Progress()
		if st, err = l.status(ctx); err != nil {
			return err
		}
		rec.Submissions = int(st.Budget.Progress() - before)
		if err := appendJSONLine(journal, rec); err != nil {
			return err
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

func (l *agentLauncher) session(ctx context.Context, command []string, limit time.Duration, rec *sessionRecord) error {
	log, err := os.Create(rec.Log)
	if err != nil {
		return err
	}
	defer log.Close()
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: command, Dir: l.workspace, Timeout: limit, TermGrace: 10 * time.Second,
		Env:            append(l.sessionEnv(), agentGPUIsolationEnv(l.isolateAgentGPU)...),
		InheritSecrets: true, // the agent logs in to its own model
		GuardOrphans:   true, Tee: log,
	})
	rec.Seconds, rec.ExitCode, rec.Usage = res.Duration.Seconds(), res.ExitCode, reportedUsage(res.Stdout)
	if hasMalformedToolJSONEvent(res.Stdout) && l.service != nil && l.campaign != "" {
		if db, derr := store.Open(filepath.Join(l.service.Root, "campaigns.db")); derr == nil {
			_, _, _ = db.RecordFriction(ctx, store.Friction{
				CampaignID: l.campaign,
				Source:     store.FrictionEngine,
				Kind:       "tool-error",
				PatternKey: "gateway.malformed_tool_json",
				Signature:  "gateway:malformed_tool_json",
				Tool:       "agent_launcher",
				Text:       "Gateway rejected malformed JSON in tool call arguments during agent session.",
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

// reportedUsage finds the last token count in the JSON lines that codex and claude print.
func reportedUsage(stdout []byte) json.RawMessage {
	lines := bytes.Split(stdout, []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		var ev struct {
			Usage json.RawMessage `json:"usage"`
		}
		if json.Unmarshal(lines[i], &ev) == nil && len(ev.Usage) > 0 {
			return ev.Usage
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
