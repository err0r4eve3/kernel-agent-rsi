package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// cmdCampaignRun works through a campaign without supervision via L3 internal/session.
// Once the budget is used up, it re-tests the best kernel, settles autonomous close, and prints the report.
func cmdCampaignRun(args []string) error {
	fs := flag.NewFlagSet("campaign run", flag.ExitOnError)
	root := fs.String("root", store.DefaultRoot(), "directory of all campaigns (env KARSI_CAMPAIGN_ROOT)")
	retryDelay := 30 * time.Second
	if raw := strings.TrimSpace(os.Getenv("KARSI_RETRY_DELAY")); raw != "" {
		if d, derr := time.ParseDuration(raw); derr == nil && d >= 0 {
			retryDelay = d
		}
	}
	l := session.NewLauncher(retryDelay)
	fs.StringVar(&l.Campaign, "campaign", "", "campaign ID (default: the only active one)")
	fs.StringVar(&l.Agent, "agent", "", "codex, claude, or custom (the command follows --, with {prompt}, {mcp_config} and {workspace})")
	fs.StringVar(&l.Model, "model", "", "model of codex or claude (default: the agent's own setting)")
	fs.StringVar(&l.FastModel, "fast-model", "", "optional cheaper execution/repair model for state-driven Model Switch")
	fs.StringVar(&l.ProxyUpstream, "proxy-upstream", "", "optional HTTP(S) LLM upstream URL for in-flight loopback Model Switch proxy")
	fs.StringVar(&l.Workspace, "workspace", ".", "directory the agent works in; it keeps NOTES.md there")
	fs.StringVar(&l.HarnessDir, "harness-dir", "", "harness surface that writes the agent's prompt (default: <root>/rsi/live_harness)")
	fs.StringVar(&l.ToolPolicy, "tool-policy", "on_demand", "tool/verifier invocation policy: on_demand|forced")
	fs.BoolVar(&l.AllowShell, "allow-shell", false, "keep Bash/Glob/Grep tools enabled in claude sessions (default false for slim context)")
	fs.DurationVar(&l.SessionLimit, "session-timeout", 2*time.Hour, "longest single agent session")
	fs.IntVar(&l.MaxSessions, "max-sessions", 0, "stop after this many sessions (default: only the campaign budget stops it)")
	fs.IntVar(&l.MaxIdle, "max-idle-sessions", 3, "stop after this many sessions in a row without a submission")
	fs.IntVar(&l.Workers, "workers", 1, "parallel shape-bucket specialist workspaces sharing the campaign ledger (1..4)")
	_ = fs.Parse(args)
	switch strings.ToLower(strings.TrimSpace(l.ToolPolicy)) {
	case "", "on_demand":
		l.ToolPolicy = "on_demand"
	case "forced":
		l.ToolPolicy = "forced"
	default:
		return fmt.Errorf("--tool-policy must be on_demand or forced, got %q", l.ToolPolicy)
	}
	if l.MaxSessions < 0 {
		return fmt.Errorf("--max-sessions must be >= 0, got %d", l.MaxSessions)
	}
	if l.MaxIdle <= 0 {
		return fmt.Errorf("--max-idle-sessions must be > 0, got %d", l.MaxIdle)
	}
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "session-timeout" {
			l.SessionLimitExplicit = true
		}
	})
	l.Extra = fs.Args()
	ctx, stop := interruptContext()
	defer stop()

	var err error
	if l.Service, err = newCampaignService(*root, campaignJudge{}); err != nil {
		return err
	}
	l.Service.MaxWait = maxCLIWait
	if l.Workspace, err = filepath.Abs(l.Workspace); err != nil {
		return err
	}
	if err := os.MkdirAll(l.Workspace, 0o755); err != nil {
		return err
	}
	rep, runErr := l.ExecuteUnattended(ctx)
	if rep != nil {
		runErr = errors.Join(runErr, printJSON(*rep))
	}
	return runErr
}
