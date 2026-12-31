package main

import (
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
	"sync"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

const (
	mcpServerName                  = "kernel-agent-rsi"
	estimatedCleanSnapshotToks     = 8000
	defaultSoftRolloverContextToks = 350_000
	defaultCacheWriteReadRatio     = float64(defaultSoftRolloverContextToks) / estimatedCleanSnapshotToks // 43.75 * 8000 = 350,000 tokens
	minClampedRolloverContextToks  = 96_000
	plateauEscapeContextFactor     = 0.85
	maxParallelCampaignWorkers     = 4
	minRolloverRemainingWall       = 120 * time.Second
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
	toolPolicy      string   // on_demand (default) or forced (for controlled A/B verifier & tool studies)
	allowShell      bool     // keep Bash/Glob/Grep built-in tools enabled on claude (default false for slim context)
	isolateAgentGPU bool     // mask *_VISIBLE_DEVICES=-1 on agent process while passing real GPU env to MCP
	extra           []string // custom: the whole command. codex and claude: arguments added before the prompt

	sessionLimit         time.Duration
	sessionLimitExplicit bool
	retryDelay           time.Duration
	maxSessions          int     // sessions of this launch; 0 means no limit
	maxIdle              int     // stop after this many sessions in a row without a submission
	maxThinkingTokens    int     // injected as MAX_THINKING_TOKENS for claude when unset (0 disables)
	maxOutputTokens      int     // injected as CLAUDE_CODE_MAX_OUTPUT_TOKENS for claude when unset (0 disables)
	cacheWriteReadRatio  float64 // SoL-Pi economic compaction/rollover ratio (default 43.75; <=0 disables)
	workers              int     // parallel bucket-specialist workspaces (1..4, default 1)
	workerID             int     // 1-indexed worker slot when workers > 1
	bucketFocusCases     []int   // assigned shape bucket subset when workers > 1
	ownedBucketLabel     string  // human label for owned shard ("small/decode", "large/prefill", ...)
	structureSeed        string  // optional orthogonal parallelization strategy injected in multi-start mode
	earlyWinRooflinePct  float64 // KernelFalcon early-win parallel convergence threshold (0 disables)
	earlyWinCancel       context.CancelFunc
	earlyWinHit          *atomic.Bool
	journalMu            *sync.Mutex
	nextSessionSeq       *atomic.Int64
	prefixLead           bool
	prefixLeadDone       chan struct{}
	prefixLeadOnce       *sync.Once

	gateway           *gateway.Gateway // set while the launcher runs its own model proxy
	activeGatewaysMu  *sync.Mutex
	activeGateways    *[]*gateway.Gateway
	wallDeadlineNano  *atomic.Int64
	rolloverCheck     *atomic.Pointer[func(context.Context) bool]
	snapshot          string // optional compact turn-1 snapshot rendered right before launching a session
	oversizedSnapshot bool   // true when turn-1 snapshot downgraded >6 KiB parent source to a symbol outline
}

func (l *agentLauncher) currentWallDeadline(ctx context.Context) (time.Time, bool) {
	if l.wallDeadlineNano != nil {
		if ns := l.wallDeadlineNano.Load(); ns > 0 {
			return time.Unix(0, ns), true
		}
	}
	if dl, ok := ctx.Deadline(); ok && !dl.IsZero() {
		return dl, true
	}
	return time.Time{}, false
}

func (l *agentLauncher) updateWallDeadline(remMs int64) {
	if l.wallDeadlineNano == nil || remMs <= 0 {
		return
	}
	dl := time.Now().Add(time.Duration(remMs) * time.Millisecond)
	l.wallDeadlineNano.Store(dl.UnixNano())
	if l.activeGatewaysMu != nil && l.activeGateways != nil {
		l.activeGatewaysMu.Lock()
		gws := slices.Clone(*l.activeGateways)
		l.activeGatewaysMu.Unlock()
		for _, gw := range gws {
			gw.SetDeadline(dl)
		}
	}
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
	base := harness.RenderCampaignPrompt(l.liveSurface(), harness.PromptRenderOptions{
		CampaignID:        l.campaign,
		WorkerBin:         workerBin,
		Root:              root,
		ToolPolicy:        l.toolPolicy,
		AllowShell:        l.allowShell,
		OversizedSnapshot: l.oversizedSnapshot,
	})
	return assembleWorkerPrompt(base, l.snapshot)
}

func (l *agentLauncher) mcpArgs() []string {
	args := []string{"mcp", "--campaign-root", l.service.Root, "--no-finish"}
	if l.workerID > 0 {
		args = append(args, "--worker", strconv.Itoa(l.workerID))
	}
	return append(args, l.campaign) // the campaign names its own memory, knowledge and hardware directories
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
		widStr := ""
		if l.workerID > 0 {
			widStr = strconv.Itoa(l.workerID)
		}
		rsPath := search.WorkerRouteStatePath(filepath.Join(l.service.Root, l.campaign), widStr)
		rs, ok := gateway.ReadRouteState(rsPath)
		if !ok && widStr != "" {
			rs, ok = gateway.ReadRouteState(gateway.RouteStatePath(filepath.Join(l.service.Root, l.campaign)))
		}
		if ok && (rs.RecommendedTier == "fast" || rs.Phase == "routine_repair") {
			return strings.TrimSpace(l.fastModel)
		}
	}
	return strings.TrimSpace(l.model)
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
			"-c", prefix + fmt.Sprintf("tool_timeout_sec=%d", managedMCPToolTimeoutSec),
			"-c", prefix + "env." + managedMCPMaxWaitEnv + "=" + q(strconv.Itoa(managedMCPMaxWaitSec)),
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
		q := proc.ShellQuote
		hook := q(l.service.WorkerCmd[0]) + " campaign hook --root " + q(l.service.Root) + " --campaign " + q(l.campaign)
		if l.cacheWriteReadRatio > 0 && l.cacheWriteReadRatio != defaultCacheWriteReadRatio {
			hook += fmt.Sprintf(" --cache-write-read-ratio %.2f", l.cacheWriteReadRatio)
		}
		if l.workerID > 0 {
			hook += fmt.Sprintf(" --worker-id %d", l.workerID)
		}
		settingsObj := harness.LoadSurfaceHooks(l.liveSurface(), hook)
		if l.gateway != nil {
			gwEnv := map[string]string{
				"ANTHROPIC_BASE_URL": l.gateway.URL(),
			}
			if strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY")) != "" {
				gwEnv["ANTHROPIC_API_KEY"] = l.gateway.PlaceholderToken()
			}
			if strings.TrimSpace(os.Getenv("ANTHROPIC_AUTH_TOKEN")) != "" {
				gwEnv["ANTHROPIC_AUTH_TOKEN"] = l.gateway.PlaceholderToken()
			}
			settingsObj["env"] = gwEnv
		}
		settings, err := json.Marshal(settingsObj)
		if err != nil {
			return nil, err
		}
		cmd := []string{"claude", "-p", "--output-format", "stream-json", "--verbose", "--permission-mode", "acceptEdits",
			"--strict-mcp-config", "--mcp-config=" + mcpConfig, "--settings=" + string(settings)}
		sysPrompt := harness.RenderClaudeSystemPrompt(l.toolPolicy, l.allowShell, l.oversizedSnapshot)
		if l.allowShell {
			cmd = append(cmd,
				"--append-system-prompt="+sysPrompt,
				"--allowedTools=mcp__"+mcpServerName+",Read,Edit,Write,Glob,Grep,Bash(cp:*),Bash(diff:*)",
			)
		} else {
			// Physically unload 20+ unused built-in tool schemas (Bash/Task/WebFetch/Cron/etc.) and global skills
			// so Turn-1 prefix shrinks ~9x, MCP tools load eagerly without ToolSearch, and agents never stall on blocked ad-hoc python runs.
			cmd = append(cmd,
				"--disable-slash-commands",
				"--tools=Read,Edit,Write",
				"--system-prompt="+sysPrompt,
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

var errCampaignWallBudget = errors.New("campaign wall-clock budget exhausted")

// Use the ledger's absolute deadline for every worker, including profile warming,
// prefix waits and retry delays. A zero session timeout only disables the per-session timer.
func (l *agentLauncher) run(ctx context.Context) error {
	db, err := store.OpenReadOnly(store.CampaignsDBPath(l.service.Root))
	if err != nil {
		return err
	}
	contract, err := db.GetCampaignContract(ctx, l.campaign)
	_ = db.Close()
	if err != nil {
		return err
	}
	if contract.MaxWallMillis != nil {
		if _, err := time.Parse(time.RFC3339Nano, contract.StartedAt); err != nil {
			return fmt.Errorf("campaign start time: %w", err)
		}
		checkNetWall := func(qctx context.Context) (int64, error) {
			qdb, oerr := store.OpenReadOnly(store.CampaignsDBPath(l.service.Root))
			if oerr != nil {
				return 0, oerr
			}
			defer qdb.Close()
			u, uerr := qdb.GetCampaignUsage(qctx, l.campaign)
			if uerr != nil {
				return 0, uerr
			}
			return *contract.MaxWallMillis - u.WallMillis, nil
		}
		remMs, rerr := checkNetWall(ctx)
		if rerr != nil {
			return rerr
		}
		if remMs <= 0 {
			return nil
		}
		l.wallDeadlineNano = new(atomic.Int64)
		l.activeGatewaysMu = new(sync.Mutex)
		gws := make([]*gateway.Gateway, 0, max(1, l.workers))
		l.activeGateways = &gws
		l.updateWallDeadline(remMs)
		var cancel context.CancelCauseFunc
		ctx, cancel = context.WithCancelCause(ctx)
		doneWatch := make(chan struct{})
		watchExited := make(chan struct{})
		go func() {
			defer close(watchExited)
			wait := time.Duration(remMs) * time.Millisecond
			if wait > 500*time.Millisecond {
				wait = 500 * time.Millisecond
			}
			timer := time.NewTimer(wait)
			defer timer.Stop()
			for {
				select {
				case <-doneWatch:
					return
				case <-ctx.Done():
					return
				case <-timer.C:
					leftMs, qerr := checkNetWall(context.WithoutCancel(ctx))
					if qerr == nil && leftMs <= 0 {
						cancel(errCampaignWallBudget)
						return
					}
					if qerr == nil && leftMs > 0 {
						l.updateWallDeadline(leftMs)
					}
					next := 500 * time.Millisecond
					if qerr == nil && leftMs > 0 && time.Duration(leftMs)*time.Millisecond < next {
						next = time.Duration(leftMs) * time.Millisecond
					}
					timer.Reset(max(10*time.Millisecond, next))
				}
			}
		}()
		defer func() {
			close(doneWatch)
			cancel(nil)
			<-watchExited
		}()
	}
	if l.workers > 1 {
		err = l.runParallelWorkers(ctx)
	} else {
		err = l.runSingleWorker(ctx, 1)
	}
	if errors.Is(context.Cause(ctx), errCampaignWallBudget) && (errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled)) {
		return nil // The outer launcher still has a live context to close the campaign.
	}
	return err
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
	unlock, err := proc.TryLockFile(filepath.Join(dir, lockName))
	if err != nil {
		if errors.Is(err, proc.ErrLockHeld) {
			return fmt.Errorf("another launcher already runs campaign %s (%s): %w", l.campaign, lockName, err)
		}
		return fmt.Errorf("open campaign session lock %s (%s): %w", l.campaign, lockName, err)
	}
	defer unlock()
	gw, proxyEnv, err := l.startModelSwitchProxy(ctx)
	if err != nil {
		return err
	}
	if gw != nil {
		l.gateway = gw
		defer func() { l.gateway = nil; _ = gw.Close() }()
	}

	mcpConfig, err := l.writeWorkerMCPConfig(dir)
	if err != nil {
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
	primaryAgent, primaryModel, primaryFast := l.agent, l.model, l.fastModel
	relayReady := map[string]bool{}
	if (l.agent == "claude" || l.agent == "codex") && len(l.extra) == 0 && canCrossRelayEndpoints(primaryAgent) {
		relayReady = probe.CheckAgentCLIReadiness(ctx, []string{"claude", "codex"})
	}
	bestGainSeen := st.Parent.GainPct
	if st.Champion != nil && st.Champion.GainPct > bestGainSeen {
		bestGainSeen = st.Champion.GainPct
	}
	barrenSessions := 0
	for n, idle := 0, 0; st.State == "active" && !st.Budget.Spent(); n++ {
		if !l.prefixLead && n == 0 && l.prefixLeadDone != nil {
			waitCap := min(20*time.Second, max(time.Second, l.sessionLimit/4))
			select {
			case <-l.prefixLeadDone:
			case <-ctx.Done():
				if l.earlyWinHit != nil && l.earlyWinHit.Load() {
					return nil
				}
				return ctx.Err()
			case <-time.After(waitCap):
			}
		}
		if l.maxSessions > 0 && n >= l.maxSessions {
			fmt.Fprintf(os.Stderr, "session limit reached after %d sessions\n", n)
			return nil
		}
		if n > 0 || first > 1 {
			syncSrc := st.Parent.SourcePath
			if l.workerID > 0 {
				if sh, _, ok := search.ShardForWorker(filepath.Join(l.service.Root, l.campaign), strconv.Itoa(l.workerID)); ok && sh.BestSHA != "" {
					ext := filepath.Ext(st.Parent.SourcePath)
					if ext == "" {
						ext = ".py"
					}
					shardPath := filepath.Join(l.service.Root, l.campaign, "sources", sh.BestSHA+ext)
					if _, serr := os.Stat(shardPath); serr == nil {
						syncSrc = shardPath
						st.Parent.ID = sh.BestID
						st.Parent.SourcePath = shardPath
						st.Parent.Source = ""
					}
				}
			}
			var serr error
			if staged, serr = syncWorkspaceParent(l.workspace, staged, syncSrc); serr != nil {
				return serr
			}
		}
		l.snapshot, l.oversizedSnapshot = buildWorkerSessionSnapshot(l.workspace, st, staged, l.workerID, totalWorkers, l.bucketFocusCases, l.ownedBucketLabel, l.structureSeed)
		command, err := l.command(mcpConfig)
		if err != nil {
			return err
		}
		limit := l.sessionLimit
		if st.Budget.MaxWallSeconds != nil {
			rem := time.Duration(*st.Budget.MaxWallSeconds-st.Budget.WallSecondsUsed) * time.Second
			if rem <= 0 {
				fmt.Fprintf(os.Stderr, "wall-clock budget exhausted before session %d\n", first+n)
				return nil
			}
			if l.sessionLimitExplicit && l.cacheWriteReadRatio > 0 && limit > 0 && limit < rem {
				fmt.Fprintf(os.Stderr, "warning: --session-timeout=%s is shorter than remaining wall budget (%s); fixed timer restarts add cold-start prefix tax (default 2h relies on economic soft rollover)\n", l.sessionLimit, rem)
			}
			if limit <= 0 || limit > rem {
				limit = rem
			}
		}
		sessNum := first + n
		if l.nextSessionSeq != nil {
			sessNum = int(l.nextSessionSeq.Add(1))
		}
		rec := sessionRecord{
			Session:    sessNum,
			Agent:      l.agent,
			ToolPolicy: l.toolPolicy,
			Status:     "running",
			StartedAt:  time.Now().UTC().Format(time.RFC3339),
			Log:        uniqueWorkerSessionLogPath(dir, l.workerID, sessNum),
		}
		activeName := "active-session.json"
		if l.workerID > 0 {
			activeName = fmt.Sprintf("active-session-w%d.json", l.workerID)
		}
		activePath := filepath.Join(dir, activeName)
		if ab, merr := json.Marshal(rec); merr == nil {
			_ = proc.WriteFileAtomic(activePath, append(ab, '\n'), 0o644)
		}
		fmt.Fprintf(os.Stderr, "session %d: %s, log %s\n", rec.Session, l.agent, rec.Log)
		before := st.Budget.Progress()
		runErr, rolledOver := l.sessionWithRollover(ctx, command, limit, &rec, proxyEnv, before)
		_ = os.Remove(activePath)
		writeJournal := func(r sessionRecord) error {
			if l.journalMu != nil {
				l.journalMu.Lock()
				defer l.journalMu.Unlock()
			}
			return appendJSONLine(journal, r)
		}
		if ctx.Err() != nil {
			if l.earlyWinHit != nil && l.earlyWinHit.Load() {
				rec.Status = "early_win_converged"
				_ = writeJournal(rec)
				return nil
			}
			rec.Status = "canceled"
			if errors.Is(context.Cause(ctx), errCampaignWallBudget) {
				rec.Status = "wall_budget_exhausted"
			}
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
		switch {
		case rolledOver:
			rec.Status = "rolled_over"
			rec.Error = ""
			runErr = nil
		case runErr != nil:
			rec.Status = "failed"
		default:
			rec.Status = "completed"
		}
		if jerr := writeJournal(rec); jerr != nil {
			return jerr
		}
		fmt.Fprintf(os.Stderr, "session %d ended after %.0f s: exit %d, %d submissions\n", rec.Session, rec.Seconds, rec.ExitCode, rec.Submissions)
		if totalWorkers > 1 && l.earlyWinRooflinePct > 0 && l.service != nil {
			if ew, ewErr := l.service.CheckEarlyWin(ctx, l.campaign, l.earlyWinRooflinePct); ewErr == nil && ew.Reached {
				fmt.Fprintf(os.Stderr, "early-win reached (%s); converging parallel workers\n", ew.Reason)
				if l.earlyWinHit != nil {
					l.earlyWinHit.Store(true)
				}
				if l.earlyWinCancel != nil {
					l.earlyWinCancel()
				}
				return nil
			}
		}
		var notStarted *proc.StartError
		if errors.As(runErr, &notStarted) {
			return fmt.Errorf("cannot start the agent: %w", runErr)
		}
		curBest := st.Parent.GainPct
		if st.Champion != nil && st.Champion.GainPct > curBest {
			curBest = st.Champion.GainPct
		}
		if curBest > bestGainSeen+1e-6 {
			bestGainSeen = curBest
			barrenSessions = 0
		} else if !rolledOver {
			barrenSessions++
		}
		if l.tryRelay(primaryAgent, primaryModel, primaryFast, barrenSessions, relayReady) {
			barrenSessions = 0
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
			if l.earlyWinHit != nil && l.earlyWinHit.Load() {
				return nil
			}
			return ctx.Err()
		case <-time.After(time.Duration(idle) * l.retryDelay):
		}
	}
	return nil
}

// cmdCampaignRun works through a campaign without supervision. Once the budget is used up, it re-tests the
// best kernel, closes the campaign and prints the final report.
func cmdCampaignRun(args []string) (retErr error) {
	fs := flag.NewFlagSet("campaign run", flag.ExitOnError)
	root := fs.String("root", defaultCampaignRoot(), "directory of all campaigns (env KARSI_CAMPAIGN_ROOT)")
	retryDelay := 30 * time.Second
	if raw := strings.TrimSpace(os.Getenv("KARSI_RETRY_DELAY")); raw != "" {
		if d, derr := time.ParseDuration(raw); derr == nil && d >= 0 {
			retryDelay = d
		}
	}
	l := &agentLauncher{
		isolateAgentGPU:     true,
		retryDelay:          retryDelay,
		maxThinkingTokens:   32000,
		maxOutputTokens:     65536,
		cacheWriteReadRatio: defaultCacheWriteReadRatio,
		earlyWinRooflinePct: 88.0,
	}
	fs.StringVar(&l.campaign, "campaign", "", "campaign ID (default: the only active one)")
	fs.StringVar(&l.agent, "agent", "", "codex, claude, or custom (the command follows --, with {prompt}, {mcp_config} and {workspace})")
	fs.StringVar(&l.model, "model", "", "model of codex or claude (default: the agent's own setting)")
	fs.StringVar(&l.fastModel, "fast-model", "", "optional cheaper execution/repair model for state-driven Model Switch")
	fs.StringVar(&l.proxyUpstream, "proxy-upstream", "", "optional HTTP(S) LLM upstream URL for in-flight loopback Model Switch proxy")
	fs.StringVar(&l.workspace, "workspace", ".", "directory the agent works in; it keeps NOTES.md there")
	fs.StringVar(&l.harnessDir, "harness-dir", "", "harness surface that writes the agent's prompt (default: <root>/rsi/live_harness)")
	fs.StringVar(&l.toolPolicy, "tool-policy", "on_demand", "tool/verifier invocation policy: on_demand|forced")
	fs.BoolVar(&l.allowShell, "allow-shell", false, "keep Bash/Glob/Grep tools enabled in claude sessions (default false for slim context)")
	fs.DurationVar(&l.sessionLimit, "session-timeout", 2*time.Hour, "longest single agent session")
	fs.IntVar(&l.maxSessions, "max-sessions", 0, "stop after this many sessions (default: only the campaign budget stops it)")
	fs.IntVar(&l.maxIdle, "max-idle-sessions", 3, "stop after this many sessions in a row without a submission")
	fs.IntVar(&l.workers, "workers", 1, "parallel shape-bucket specialist workspaces sharing the campaign ledger (1..4)")
	_ = fs.Parse(args)
	switch strings.ToLower(strings.TrimSpace(l.toolPolicy)) {
	case "", "on_demand":
		l.toolPolicy = "on_demand"
	case "forced":
		l.toolPolicy = "forced"
	default:
		return fmt.Errorf("--tool-policy must be on_demand or forced, got %q", l.toolPolicy)
	}
	if l.maxSessions < 0 {
		return fmt.Errorf("--max-sessions must be >= 0, got %d", l.maxSessions)
	}
	if l.maxIdle <= 0 {
		return fmt.Errorf("--max-idle-sessions must be > 0, got %d", l.maxIdle)
	}
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "session-timeout" {
			l.sessionLimitExplicit = true
		}
	})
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
	if plan, isMulti, perr := l.service.PrepareMultiStart(ctx, l.campaign); isMulti {
		if perr != nil {
			return perr
		}
		return l.runMultiStart(ctx, plan)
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
	release, _, prepErr := l.service.PrepareAutonomousRun(ctx, l.campaign, l.proxyUpstream, l.model)
	if prepErr != nil {
		return prepErr
	}
	defer func() { retErr = errors.Join(retErr, release()) }()
	runErr := l.run(ctx)
	if ctx.Err() != nil {
		return fmt.Errorf("interrupted; campaign %s is still active, run the same command to continue it", l.campaign)
	}
	// Only a spent budget ends the campaign. Whatever else stopped the sessions can be put right.
	if st, err = l.status(ctx); err != nil {
		return errors.Join(runErr, err)
	}
	if st.State == "active" && !st.Budget.Spent() {
		if (runErr == nil || errors.Is(runErr, context.Canceled)) && l.workers > 1 && l.earlyWinRooflinePct > 0 && l.service != nil {
			if ew, ewErr := l.service.CheckEarlyWin(ctx, l.campaign, l.earlyWinRooflinePct); ewErr == nil && ew.Reached {
				fmt.Fprintf(os.Stderr, "campaign %s converged via early-win (%s); running finish confirmation\n", l.campaign, ew.Reason)
				return l.finishUnattended(ctx, l.campaign, nil, release)
			}
		}
		fmt.Fprintf(os.Stderr, "campaign %s is still active: run the same command to continue it, or campaign finish to re-test the best kernel and close it\n", l.campaign)
		return runErr
	}
	return l.finishUnattended(ctx, l.campaign, runErr, release)
}

// finishUnattended closes the campaign, checks the close, gives the GPU back, and prints the report. The GPU goes
// back before the report is printed, so that the receipt shows a failure of the exit command.
func (l *agentLauncher) finishUnattended(ctx context.Context, campaignID string, runErr error, release func() error) error {
	for {
		out, err := l.service.Finish(ctx, tools.CampaignFinishArgs{Campaign: campaignID})
		if err != nil {
			return errors.Join(runErr, err)
		}
		rep := out.(search.CampaignReport)
		if rep.State != "closed" && len(rep.Pending) > 0 {
			continue
		}
		// Finish settles a close by itself, except for an abandoned or an empty campaign.
		if rep.Autonomy == nil {
			var receipt search.AutonomousCloseReceipt
			receipt, err = l.service.SettleAutonomousClose(ctx, campaignID)
			rep.Autonomy = &receipt
		}
		if xerr := release(); xerr != nil {
			rep.Autonomy.Warnings = append(rep.Autonomy.Warnings, xerr.Error())
		}
		return errors.Join(runErr, err, rep.Autonomy.Err(), printJSON(rep))
	}
}
