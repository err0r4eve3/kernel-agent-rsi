// Package session implements the L3 live coding-agent session runtime:
// unattended multi-session orchestration, parallel bucket-specialist worker sharding,
// multi-start tournament execution, loopback Model Switch gateway lifecycle,
// economic context-compaction rollover, workspace sandboxing hooks, and KV-cache-aligned
// Turn-1 snapshot assembly.
package session

import (
	"context"
	"encoding/json"
	"errors"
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
	// MCPServerName is the canonical MCP server key written to agent MCP configurations.
	MCPServerName = "kernel-agent-rsi"
	// WorkerEnv names the 1-indexed parallel worker slot for child processes.
	WorkerEnv = "KARSI_WORKER"

	estimatedCleanSnapshotToks     = 8000
	defaultSoftRolloverContextToks = 350_000
	// DefaultCacheWriteReadRatio is the default SoL-Pi economic compaction/rollover ratio (43.75 * 8000 = 350k tokens).
	DefaultCacheWriteReadRatio    = float64(defaultSoftRolloverContextToks) / estimatedCleanSnapshotToks
	minClampedRolloverContextToks = 96_000
	plateauEscapeContextFactor    = 0.85
	maxParallelCampaignWorkers    = 4
	minRolloverRemainingWall      = 120 * time.Second
)

// Launcher runs a coding agent across one or more sessions on an active campaign until budget convergence.
type Launcher struct {
	Service         *search.CampaignService
	Campaign        string
	Workspace       string
	HarnessDir      string
	Agent           string   // codex, claude or custom
	Model           string   // optional strong/primary model
	FastModel       string   // optional cheaper execution/repair model (SoL-Pi v2 Model Switch)
	ProxyUpstream   string   // optional HTTP(S) upstream URL for in-flight loopback Model Switch proxy
	ToolPolicy      string   // on_demand (default) or forced (for controlled A/B verifier & tool studies)
	AllowShell      bool     // keep Bash/Glob/Grep built-in tools enabled on claude (default false for slim context)
	IsolateAgentGPU bool     // mask *_VISIBLE_DEVICES=-1 on agent process while passing real GPU env to MCP
	Extra           []string // custom: the whole command. codex and claude: arguments added before the prompt

	SessionLimit         time.Duration
	SessionLimitExplicit bool
	RetryDelay           time.Duration
	MaxSessions          int     // sessions of this launch; 0 means no limit
	MaxIdle              int     // stop after this many sessions in a row without a submission
	MaxThinkingTokens    int     // injected as MAX_THINKING_TOKENS for claude when unset (0 disables)
	MaxOutputTokens      int     // injected as CLAUDE_CODE_MAX_OUTPUT_TOKENS for claude when unset (0 disables)
	CacheWriteReadRatio  float64 // SoL-Pi economic compaction/rollover ratio (default 43.75; <=0 disables)
	Workers              int     // parallel bucket-specialist workspaces (1..4, default 1)
	WorkerID             int     // 1-indexed worker slot when Workers > 1
	BucketFocusCases     []int   // assigned shape bucket subset when Workers > 1
	OwnedBucketLabel     string  // human label for owned shard ("small/decode", "large/prefill", ...)
	StructureSeed        string  // optional orthogonal parallelization strategy injected in multi-start mode
	EarlyWinRooflinePct  float64 // KernelFalcon early-win parallel convergence threshold (0 disables)
	Snapshot             string  // compact turn-1 snapshot rendered right before launching a session
	OversizedSnapshot    bool    // true when turn-1 snapshot downgraded >6 KiB parent source to a symbol outline

	earlyWinCancel   context.CancelFunc
	earlyWinHit      *atomic.Bool
	journalMu        *sync.Mutex
	nextSessionSeq   *atomic.Int64
	prefixLead       bool
	prefixLeadDone   chan struct{}
	prefixLeadOnce   *sync.Once
	Gateway          *gateway.Gateway
	activeGatewaysMu *sync.Mutex
	activeGateways   *[]*gateway.Gateway
	wallDeadlineNano *atomic.Int64
	rolloverCheck    *atomic.Pointer[func(context.Context) bool]
}

// NewLauncher returns a Launcher initialized with production isolation, thinking/output cap,
// economic rollover, and early-win defaults.
func NewLauncher(retryDelay time.Duration) *Launcher {
	return &Launcher{
		IsolateAgentGPU:     true,
		RetryDelay:          retryDelay,
		MaxThinkingTokens:   32000,
		MaxOutputTokens:     65536,
		CacheWriteReadRatio: DefaultCacheWriteReadRatio,
		EarlyWinRooflinePct: 88.0,
	}
}

func (l *Launcher) currentWallDeadline(ctx context.Context) (time.Time, bool) {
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

func (l *Launcher) updateWallDeadline(remMs int64) {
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

func (l *Launcher) liveSurface() harness.Tree {
	dir := strings.TrimSpace(l.HarnessDir)
	if dir == "" && l.Service != nil {
		dir = harness.LiveHarnessDir(l.Service.Root)
	}
	tree, _ := harness.LoadLiveSurface(dir)
	return tree
}

// Prompt renders the live campaign prompt merged with any Turn-1 session snapshot.
func (l *Launcher) Prompt() string {
	workerBin := ""
	root := ""
	if l.Service != nil {
		if len(l.Service.WorkerCmd) > 0 {
			workerBin = l.Service.WorkerCmd[0]
		}
		root = l.Service.Root
	}
	base := harness.RenderCampaignPrompt(l.liveSurface(), harness.PromptRenderOptions{
		CampaignID:        l.Campaign,
		WorkerBin:         workerBin,
		Root:              root,
		ToolPolicy:        l.ToolPolicy,
		AllowShell:        l.AllowShell,
		OversizedSnapshot: l.OversizedSnapshot,
	})
	return AssembleWorkerPrompt(base, l.Snapshot)
}

// MCPArgs builds the CLI argv passed when spawning the managed per-worker MCP server.
func (l *Launcher) MCPArgs() []string {
	args := []string{"mcp", "--campaign-root", l.Service.Root, "--no-finish"}
	if l.WorkerID > 0 {
		args = append(args, "--worker", strconv.Itoa(l.WorkerID))
	}
	return append(args, l.Campaign)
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

// AgentGPUIsolationEnv masks explicitly exported host GPU visibility variables to -1 on the agent process
// while forwarding real GPU visibility exclusively into the MCP server environment.
func AgentGPUIsolationEnv(isolate bool) []string {
	if !isolate {
		return nil
	}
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

// HasMalformedToolJSONEvent reports whether an agent output stream contains malformed tool JSON errors.
func HasMalformedToolJSONEvent(stdout []byte) bool {
	low := strings.ToLower(string(stdout))
	return strings.Contains(low, "invalid_function_arguments") ||
		(strings.Contains(low, "function.arguments") && strings.Contains(low, "json")) ||
		(strings.Contains(low, "tool arguments") && strings.Contains(low, "json"))
}

// ActiveModel resolves the model tier (strong vs fast) for non-proxied session startup.
func (l *Launcher) ActiveModel() string {
	if strings.TrimSpace(l.FastModel) != "" && strings.TrimSpace(l.ProxyUpstream) == "" && l.Service != nil && l.Campaign != "" {
		widStr := ""
		if l.WorkerID > 0 {
			widStr = strconv.Itoa(l.WorkerID)
		}
		rsPath := search.WorkerRouteStatePath(filepath.Join(l.Service.Root, l.Campaign), widStr)
		rs, ok := gateway.ReadRouteState(rsPath)
		if !ok && widStr != "" {
			rs, ok = gateway.ReadRouteState(gateway.RouteStatePath(filepath.Join(l.Service.Root, l.Campaign)))
		}
		if ok && (rs.RecommendedTier == "fast" || rs.Phase == "routine_repair") {
			return strings.TrimSpace(l.FastModel)
		}
	}
	return strings.TrimSpace(l.Model)
}

// Command builds the command argv for one coding-agent session.
func (l *Launcher) Command(mcpConfig string) ([]string, error) {
	selectedModel := l.ActiveModel()
	switch l.Agent {
	case "codex":
		q := strconv.Quote
		args := make([]string, 0, len(l.MCPArgs()))
		for _, a := range l.MCPArgs() {
			args = append(args, q(a))
		}
		var names []string
		for _, kv := range proc.ChildEnv(false, nil) {
			if name, _, _ := strings.Cut(kv, "="); name != "" {
				names = append(names, q(name))
			}
		}
		slices.Sort(names)
		prefix := "mcp_servers." + MCPServerName + "."
		cmd := []string{"codex", "exec", "--skip-git-repo-check", "--json", "-s", "workspace-write",
			"-c", prefix + "command=" + q(l.Service.WorkerCmd[0]),
			"-c", prefix + "args=[" + strings.Join(args, ",") + "]",
			"-c", prefix + "env_vars=[" + strings.Join(names, ",") + "]",
			"-c", prefix + fmt.Sprintf("tool_timeout_sec=%d", managedMCPToolTimeoutSec),
			"-c", prefix + "env." + managedMCPMaxWaitEnv + "=" + q(strconv.Itoa(managedMCPMaxWaitSec)),
			"-c", prefix + `default_tools_approval_mode="approve"`}
		if l.IsolateAgentGPU {
			for _, k := range gpuVisibleEnvKeys {
				if v, ok := os.LookupEnv(k); ok && strings.TrimSpace(v) != "" {
					cmd = append(cmd, "-c", prefix+"env."+k+"="+q(v))
				}
			}
		}
		if selectedModel != "" {
			cmd = append(cmd, "-m", selectedModel)
		}
		return append(append(cmd, l.Extra...), l.Prompt()), nil
	case "claude":
		q := proc.ShellQuote
		hook := q(l.Service.WorkerCmd[0]) + " campaign hook --root " + q(l.Service.Root) + " --campaign " + q(l.Campaign)
		if l.CacheWriteReadRatio > 0 && l.CacheWriteReadRatio != DefaultCacheWriteReadRatio {
			hook += fmt.Sprintf(" --cache-write-read-ratio %.2f", l.CacheWriteReadRatio)
		}
		if l.WorkerID > 0 {
			hook += fmt.Sprintf(" --worker-id %d", l.WorkerID)
		}
		settingsObj := harness.LoadSurfaceHooks(l.liveSurface(), hook)
		if l.Gateway != nil {
			gwEnv := map[string]string{
				"ANTHROPIC_BASE_URL": l.Gateway.URL(),
			}
			if strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY")) != "" {
				gwEnv["ANTHROPIC_API_KEY"] = l.Gateway.PlaceholderToken()
			}
			if strings.TrimSpace(os.Getenv("ANTHROPIC_AUTH_TOKEN")) != "" {
				gwEnv["ANTHROPIC_AUTH_TOKEN"] = l.Gateway.PlaceholderToken()
			}
			settingsObj["env"] = gwEnv
		}
		settings, err := json.Marshal(settingsObj)
		if err != nil {
			return nil, err
		}
		cmd := []string{"claude", "-p", "--output-format", "stream-json", "--verbose", "--permission-mode", "acceptEdits",
			"--strict-mcp-config", "--mcp-config=" + mcpConfig, "--settings=" + string(settings)}
		sysPrompt := harness.RenderClaudeSystemPrompt(l.ToolPolicy, l.AllowShell, l.OversizedSnapshot)
		if l.AllowShell {
			cmd = append(cmd,
				"--append-system-prompt="+sysPrompt,
				"--allowedTools=mcp__"+MCPServerName+",Read,Edit,Write,Glob,Grep,Bash(cp:*),Bash(diff:*)",
			)
		} else {
			cmd = append(cmd,
				"--disable-slash-commands",
				"--tools=Read,Edit,Write",
				"--system-prompt="+sysPrompt,
				"--allowedTools=mcp__"+MCPServerName+",Read,Edit,Write",
			)
		}
		if selectedModel != "" {
			cmd = append(cmd, "--model", selectedModel)
		}
		return append(append(cmd, l.Extra...), "--", l.Prompt()), nil
	case "custom":
		if len(l.Extra) == 0 {
			return nil, errors.New("--agent custom needs a command after --, for example: -- my-agent --mcp {mcp_config} {prompt}")
		}
		fill := strings.NewReplacer("{prompt}", l.Prompt(), "{mcp_config}", mcpConfig, "{workspace}", l.Workspace)
		cmd := make([]string, 0, len(l.Extra))
		for _, a := range l.Extra {
			cmd = append(cmd, fill.Replace(a))
		}
		return cmd, nil
	}
	return nil, fmt.Errorf("--agent must be codex, claude or custom, not %q", l.Agent)
}

func (l *Launcher) status(ctx context.Context) (search.CampaignNextView, error) {
	out, err := l.Service.Next(ctx, tools.CampaignNextArgs{Campaign: l.Campaign})
	if err != nil {
		return search.CampaignNextView{}, err
	}
	return out.(search.CampaignNextView), nil
}

var errCampaignWallBudget = errors.New("campaign wall-clock budget exhausted")

// Run executes the active campaign worker loop (single or parallel bucket shards) under the campaign wall deadline.
func (l *Launcher) Run(ctx context.Context) error {
	db, err := store.OpenReadOnly(store.CampaignsDBPath(l.Service.Root))
	if err != nil {
		return err
	}
	contract, err := db.GetCampaignContract(ctx, l.Campaign)
	_ = db.Close()
	if err != nil {
		return err
	}
	if contract.MaxWallMillis != nil {
		if _, err := time.Parse(time.RFC3339Nano, contract.StartedAt); err != nil {
			return fmt.Errorf("campaign start time: %w", err)
		}
		checkNetWall := func(qctx context.Context) (int64, error) {
			qdb, oerr := store.OpenReadOnly(store.CampaignsDBPath(l.Service.Root))
			if oerr != nil {
				return 0, oerr
			}
			defer qdb.Close()
			u, uerr := qdb.GetCampaignUsage(qctx, l.Campaign)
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
		gws := make([]*gateway.Gateway, 0, max(1, l.Workers))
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
	if l.Workers > 1 {
		err = l.runParallelWorkers(ctx)
	} else {
		err = l.RunSingleWorker(ctx, 1)
	}
	if errors.Is(context.Cause(ctx), errCampaignWallBudget) && (errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled)) {
		return nil
	}
	return err
}

// RunSingleWorker runs sequential sessions for one worker slot, recording session logs and journals.
func (l *Launcher) RunSingleWorker(ctx context.Context, totalWorkers int) error {
	dir := filepath.Join(l.Service.Root, l.Campaign, "sessions")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	lockName := "lock"
	if l.WorkerID > 0 {
		lockName = fmt.Sprintf("lock.worker-%d", l.WorkerID)
	}
	unlock, err := proc.TryLockFile(filepath.Join(dir, lockName))
	if err != nil {
		if errors.Is(err, proc.ErrLockHeld) {
			return fmt.Errorf("another launcher already runs campaign %s (%s): %w", l.Campaign, lockName, err)
		}
		return fmt.Errorf("open campaign session lock %s (%s): %w", l.Campaign, lockName, err)
	}
	defer unlock()
	gw, proxyEnv, err := l.StartModelSwitchProxy(ctx)
	if err != nil {
		return err
	}
	if gw != nil {
		l.Gateway = gw
		defer func() { l.Gateway = nil; _ = gw.Close() }()
	}

	mcpConfig, err := l.writeWorkerMCPConfig(dir)
	if err != nil {
		return err
	}
	journal := filepath.Join(dir, "sessions.jsonl")
	first := NextSessionIndex(dir, journal)

	if l.WorkerID <= 1 && l.Service != nil {
		l.Service.WarmBaselineProfile(ctx, l.Campaign)
	}
	st, err := l.status(ctx)
	if err != nil {
		return err
	}
	staged := PrestageWorkspaceBaseline(l.Workspace, st.Parent.SourcePath)
	primaryAgent, primaryModel, primaryFast := l.Agent, l.Model, l.FastModel
	relayReady := map[string]bool{}
	if (l.Agent == "claude" || l.Agent == "codex") && len(l.Extra) == 0 && CanCrossRelayEndpoints(primaryAgent) {
		relayReady = probe.CheckAgentCLIReadiness(ctx, []string{"claude", "codex"})
	}
	bestGainSeen := st.Parent.GainPct
	if st.Champion != nil && st.Champion.GainPct > bestGainSeen {
		bestGainSeen = st.Champion.GainPct
	}
	barrenSessions := 0
	for n, idle := 0, 0; st.State == "active" && !st.Budget.Spent(); n++ {
		if !l.prefixLead && n == 0 && l.prefixLeadDone != nil {
			waitCap := min(20*time.Second, max(time.Second, l.SessionLimit/4))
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
		if l.MaxSessions > 0 && n >= l.MaxSessions {
			fmt.Fprintf(os.Stderr, "session limit reached after %d sessions\n", n)
			return nil
		}
		if n > 0 || first > 1 {
			syncSrc := st.Parent.SourcePath
			if l.WorkerID > 0 {
				if sh, _, ok := search.ShardForWorker(filepath.Join(l.Service.Root, l.Campaign), strconv.Itoa(l.WorkerID)); ok && sh.BestSHA != "" {
					ext := filepath.Ext(st.Parent.SourcePath)
					if ext == "" {
						ext = ".py"
					}
					shardPath := filepath.Join(l.Service.Root, l.Campaign, "sources", sh.BestSHA+ext)
					if _, serr := os.Stat(shardPath); serr == nil {
						syncSrc = shardPath
						st.Parent.ID = sh.BestID
						st.Parent.SourcePath = shardPath
						st.Parent.Source = ""
					}
				}
			}
			var serr error
			if staged, serr = SyncWorkspaceParent(l.Workspace, staged, syncSrc); serr != nil {
				return serr
			}
		}
		l.Snapshot, l.OversizedSnapshot = BuildWorkerSessionSnapshot(l.Workspace, st, staged, l.WorkerID, totalWorkers, l.BucketFocusCases, l.OwnedBucketLabel, l.StructureSeed)
		command, err := l.Command(mcpConfig)
		if err != nil {
			return err
		}
		limit := l.SessionLimit
		if st.Budget.MaxWallSeconds != nil {
			rem := time.Duration(*st.Budget.MaxWallSeconds-st.Budget.WallSecondsUsed) * time.Second
			if rem <= 0 {
				fmt.Fprintf(os.Stderr, "wall-clock budget exhausted before session %d\n", first+n)
				return nil
			}
			if l.SessionLimitExplicit && l.CacheWriteReadRatio > 0 && limit > 0 && limit < rem {
				fmt.Fprintf(os.Stderr, "warning: --session-timeout=%s is shorter than remaining wall budget (%s); fixed timer restarts add cold-start prefix tax (default 2h relies on economic soft rollover)\n", l.SessionLimit, rem)
			}
			if limit <= 0 || limit > rem {
				limit = rem
			}
		}
		sessNum := first + n
		if l.nextSessionSeq != nil {
			sessNum = int(l.nextSessionSeq.Add(1))
		}
		rec := Record{
			Session:    sessNum,
			Agent:      l.Agent,
			ToolPolicy: l.ToolPolicy,
			Status:     "running",
			StartedAt:  time.Now().UTC().Format(time.RFC3339),
			Log:        UniqueWorkerSessionLogPath(dir, l.WorkerID, sessNum),
		}
		activeName := "active-session.json"
		if l.WorkerID > 0 {
			activeName = fmt.Sprintf("active-session-w%d.json", l.WorkerID)
		}
		activePath := filepath.Join(dir, activeName)
		if ab, merr := json.Marshal(rec); merr == nil {
			// best-effort: live TUI session status file is advisory
			_ = proc.WriteFileAtomic(activePath, append(ab, '\n'), 0o644)
		}
		fmt.Fprintf(os.Stderr, "session %d: %s, log %s\n", rec.Session, l.Agent, rec.Log)
		before := st.Budget.Progress()
		runErr, rolledOver := l.sessionWithRollover(ctx, command, limit, &rec, proxyEnv, before)
		_ = os.Remove(activePath)
		writeJournal := func(r Record) error {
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
			// best-effort: read final submission progress after cancellation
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
		if totalWorkers > 1 && l.EarlyWinRooflinePct > 0 && l.Service != nil {
			if ew, ewErr := l.Service.CheckEarlyWin(ctx, l.Campaign, l.EarlyWinRooflinePct); ewErr == nil && ew.Reached {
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
		if l.TryRelay(primaryAgent, primaryModel, primaryFast, barrenSessions, relayReady) {
			barrenSessions = 0
		}
		if rec.Submissions > 0 {
			idle = 0
			continue
		}
		if idle++; idle >= l.MaxIdle {
			return fmt.Errorf("the agent made no submission in %d sessions in a row; the last log is %s", idle, rec.Log)
		}
		select {
		case <-ctx.Done():
			if l.earlyWinHit != nil && l.earlyWinHit.Load() {
				return nil
			}
			return ctx.Err()
		case <-time.After(time.Duration(idle) * l.RetryDelay):
		}
	}
	return nil
}

// ExecuteUnattended runs the complete unattended campaign lifecycle (including multi-start or
// sharded workers, hardware preparation/release, champion re-test, and autonomous close settlement).
// It returns a non-nil CampaignReport whenever the campaign closed and should be printed.
func (l *Launcher) ExecuteUnattended(ctx context.Context) (rep *search.CampaignReport, retErr error) {
	if plan, isMulti, perr := l.Service.PrepareMultiStart(ctx, l.Campaign); isMulti {
		if perr != nil {
			return nil, perr
		}
		return l.runMultiStart(ctx, plan)
	}
	st, err := l.status(ctx)
	if err != nil {
		return nil, err
	}
	PrestageWorkspaceBaseline(l.Workspace, st.Parent.SourcePath)
	l.Campaign = st.Campaign
	if b := st.Budget; b.MaxSubmissions == nil && b.MaxGPUSeconds == nil && b.MaxWallSeconds == nil && l.MaxSessions == 0 {
		return nil, errors.New("this campaign has no budget, so the launcher would never stop; pass --max-sessions")
	}
	var released bool
	rawRelease, _, prepErr := l.Service.PrepareAutonomousRun(ctx, l.Campaign, l.ProxyUpstream, l.Model)
	if prepErr != nil {
		return nil, prepErr
	}
	releaseOnce := func() error {
		if released {
			return nil
		}
		released = true
		return rawRelease()
	}
	defer func() { retErr = errors.Join(retErr, releaseOnce()) }()

	runErr := l.Run(ctx)
	if ctx.Err() != nil {
		return nil, fmt.Errorf("interrupted; campaign %s is still active, run the same command to continue it", l.Campaign)
	}
	if st, err = l.status(ctx); err != nil {
		return nil, errors.Join(runErr, err)
	}
	if st.State == "active" && !st.Budget.Spent() {
		if (runErr == nil || errors.Is(runErr, context.Canceled)) && l.Workers > 1 && l.EarlyWinRooflinePct > 0 && l.Service != nil {
			if ew, ewErr := l.Service.CheckEarlyWin(ctx, l.Campaign, l.EarlyWinRooflinePct); ewErr == nil && ew.Reached {
				fmt.Fprintf(os.Stderr, "campaign %s converged via early-win (%s); running finish confirmation\n", l.Campaign, ew.Reason)
				return l.finishUnattended(ctx, l.Campaign, nil, releaseOnce)
			}
		}
		fmt.Fprintf(os.Stderr, "campaign %s is still active: run the same command to continue it, or campaign finish to re-test the best kernel and close it\n", l.Campaign)
		return nil, runErr
	}
	return l.finishUnattended(ctx, l.Campaign, runErr, releaseOnce)
}

func (l *Launcher) finishUnattended(ctx context.Context, campaignID string, runErr error, release func() error) (*search.CampaignReport, error) {
	for {
		out, err := l.Service.Finish(ctx, tools.CampaignFinishArgs{Campaign: campaignID})
		if err != nil {
			return nil, errors.Join(runErr, err)
		}
		rep := out.(search.CampaignReport)
		if rep.State != "closed" && len(rep.Pending) > 0 {
			continue
		}
		if rep.Autonomy == nil {
			var receipt search.AutonomousCloseReceipt
			receipt, err = l.Service.SettleAutonomousClose(ctx, campaignID)
			rep.Autonomy = &receipt
		}
		if xerr := release(); xerr != nil {
			rep.Autonomy.Warnings = append(rep.Autonomy.Warnings, xerr.Error())
		}
		return &rep, errors.Join(runErr, err, rep.Autonomy.Err())
	}
}
