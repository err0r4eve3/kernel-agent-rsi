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

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

const mcpServerName = "kernel-agent-rsi"

// agentLauncher runs a coding agent again and again on one campaign until the budget is used up.
type agentLauncher struct {
	service   *search.CampaignService
	campaign  string
	workspace string
	agent     string   // codex, claude or custom
	model     string   // optional
	extra     []string // custom: the whole command. codex and claude: arguments added before the prompt

	sessionLimit time.Duration
	retryDelay   time.Duration
	maxSessions  int // sessions of this launch; 0 means no limit
	maxIdle      int // stop after this many sessions in a row without a submission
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

func (l *agentLauncher) prompt() string {
	return fmt.Sprintf(`Optimize the kernel of campaign %[1]q. Earlier sessions may have worked on it, and later sessions will continue.

1. Call the tool campaign_next. It gives the parent source, a suggested direction, real input statistics, earlier results and the budget.
2. Read NOTES.md in the current directory if it exists.
3. Copy the parent source into the current directory and change one thing. Write a complete source file.
4. Call campaign_submit (purpose quick to try, score to count, ablate to time a kernel with a stage removed), then campaign_result until the state is done.
5. Read the diagnostic, fix or improve the file, and submit again. Go back to step 1 after a score.

Rules: only the numbers from campaign_result count. Do not edit the evaluation adapter, the baseline or anything below the campaign directory. Keep NOTES.md below 40 lines: what you tried, the result, and the next idea.
Go on until the budget is exhausted. Do not finish the campaign: the launcher re-tests the best candidate afterwards.

If the workflow itself gets in your way (a misleading error, a slow or broken evaluation step, a check that rejects a legal kernel), report it once with campaign_friction and go on. It costs no submission.
If the campaign_ tools are missing, use the same operations in the shell: %[2]s campaign next|submit|result|friction --root %[3]s --campaign %[1]s
`, l.campaign, l.service.WorkerCmd[0], l.service.Root)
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
	if next.Budget.SubmissionsUsed > st.Submissions {
		st = stopHookState{Submissions: next.Budget.SubmissionsUsed}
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
		if l.model != "" {
			cmd = append(cmd, "-m", l.model)
		}
		return append(append(cmd, l.extra...), l.prompt()), nil
	case "claude":
		q := func(s string) string { return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'" }
		hook := q(l.service.WorkerCmd[0]) + " campaign hook --root " + q(l.service.Root) + " --campaign " + q(l.campaign)
		settings, err := json.Marshal(map[string]any{"hooks": map[string]any{"Stop": []any{
			map[string]any{"hooks": []any{map[string]any{"type": "command", "command": hook, "timeout": 30}}},
		}}})
		if err != nil {
			return nil, err
		}
		cmd := []string{"claude", "-p", "--output-format", "stream-json", "--verbose", "--permission-mode", "acceptEdits",
			"--strict-mcp-config", "--mcp-config=" + mcpConfig, "--settings=" + string(settings),
			"--allowedTools=mcp__" + mcpServerName + ",Read,Edit,Write,Glob,Grep,Bash(cp:*),Bash(diff:*)"}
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
	b, err := json.MarshalIndent(map[string]any{"mcpServers": map[string]any{
		mcpServerName: map[string]any{"command": l.service.WorkerCmd[0], "args": l.mcpArgs()},
	}}, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(mcpConfig, b, 0o644); err != nil {
		return err
	}
	command, err := l.command(mcpConfig)
	if err != nil {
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
	for n, idle := 0, 0; st.State == "active" && !st.Budget.Exhausted; n++ {
		if l.maxSessions > 0 && n >= l.maxSessions {
			fmt.Fprintf(os.Stderr, "session limit reached after %d sessions\n", n)
			return nil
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
		before := st.Budget.SubmissionsUsed
		if st, err = l.status(ctx); err != nil {
			return err
		}
		rec.Submissions = int(st.Budget.SubmissionsUsed - before)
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

func (l *agentLauncher) session(ctx context.Context, command []string, limit time.Duration, rec *sessionRecord) error {
	log, err := os.Create(rec.Log)
	if err != nil {
		return err
	}
	defer log.Close()
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: command, Dir: l.workspace, Timeout: limit, TermGrace: 10 * time.Second,
		InheritSecrets: true, // the agent logs in to its own model
		GuardOrphans:   true, Tee: log,
	})
	rec.Seconds, rec.ExitCode, rec.Usage = res.Duration.Seconds(), res.ExitCode, reportedUsage(res.Stdout)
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
	fs.DurationVar(&l.sessionLimit, "session-timeout", 2*time.Hour, "longest single agent session")
	fs.DurationVar(&l.retryDelay, "retry-delay", 30*time.Second, "pause after a session without a submission; grows with each one")
	fs.IntVar(&l.maxSessions, "max-sessions", 0, "stop after this many sessions (default: only the campaign budget stops it)")
	fs.IntVar(&l.maxIdle, "max-idle-sessions", 3, "stop after this many sessions in a row without a submission")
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
