package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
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
	cacheWriteReadRatio  float64 // SoL-Pi economic compaction/rollover ratio (default 12.5; <=0 disables)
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
	prefixLeadDone       chan struct{}
	prefixLeadOnce       *sync.Once

	gateway       *gateway.Gateway // set while the launcher runs its own model proxy
	rolloverCheck *atomic.Pointer[func(context.Context) bool]
	snapshot      string // optional compact turn-1 snapshot rendered right before launching a session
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
	Usage       json.RawMessage `json:"usage,omitempty"` // tokens, from the agent or from the gateway
	UsageSource string          `json:"usage_source,omitempty"`
	Requests    int             `json:"requests,omitempty"`             // model requests with known usage, seen by the gateway
	Unmetered   int             `json:"unmetered_requests,omitempty"`   // complete replies without usage
	Interrupted int             `json:"interrupted_requests,omitempty"` // replies cut off before their usage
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

func buildWorkerSessionSnapshot(workspace string, st search.CampaignNextView, stagedPath string, workerID, totalWorkers int, focusCases []int, bucketLabel string, structureSeed ...string) string {
	var sb strings.Builder
	sb.WriteString("## Campaign Snapshot (Ready-to-Edit — Skip Startup campaign_next / workloads.json Reads)\n")
	if len(structureSeed) > 0 && strings.TrimSpace(structureSeed[0]) != "" {
		fmt.Fprintf(&sb, "- Assigned Parallel Structure (explore this architecture first rather than defaulting to the baseline layout): %s\n", strings.TrimSpace(structureSeed[0]))
	}
	if stagedPath != "" {
		rel := filepath.Base(stagedPath)
		fmt.Fprintf(&sb, "- PRIMARY 1-turn Action Fusion: ./%s is synced to parent %s. Prefer campaign_submit(path=%q, parent=%q, purpose=\"quick\", auto_promote=true, wait_seconds=90, edits=[{search, replace}]) (or compact SEARCH/REPLACE patch) in a single turn — do NOT split Read+Edit+submit or emit full-file Write echoes on non-root parents (0-quota rejected; mismatches return nearest_snippet; runtime int tensors have no static values in workloads.json).\n", rel, st.Parent.ID, "./"+rel, st.Parent.ID)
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
	if len(st.GroundedSpans) > 0 {
		sb.WriteString("- Grounded Edit Targets (line-anchored):\n")
		for _, sp := range st.GroundedSpans {
			fmt.Fprintf(&sb, "  [%s:%d-%d] %s (%s) -> %s\n", sp.File, sp.StartLine, sp.EndLine, sp.Symbol, sp.Target, sp.Action)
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
	if len(st.MemoryRoutes) > 0 {
		sb.WriteString("- Memory routes (call recall(id) ONLY if needed):\n")
		for _, mr := range st.MemoryRoutes {
			fmt.Fprintf(&sb, "  %s\n", mr)
		}
	}
	if strings.TrimSpace(st.PriorExperience) != "" {
		fmt.Fprintf(&sb, "- Prior experience: %s\n", st.PriorExperience)
	}
	if totalWorkers > 1 && workerID > 0 {
		labelTxt := ""
		if strings.TrimSpace(bucketLabel) != "" {
			labelTxt = " [" + bucketLabel + "]"
		}
		fmt.Fprintf(&sb, "- Parallel bucket specialist (worker %d/%d%s): you physically own bucket cases %v (quick auto-scopes to your shard; peer-only quick calls are rejected at 0 quota). Keep all cases numerically valid, read next_state.team_delta / next_state.owned_bucket_best_id, stay on your own shard best parent, and complementary shard winners auto-synthesize mid-flight and at finish.\n",
			workerID, totalWorkers, labelTxt, focusCases)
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
	args := []string{"mcp", "--campaign-root", l.service.Root, "--no-finish"}
	if l.workerID > 0 {
		args = append(args, "--worker", strconv.Itoa(l.workerID))
	}
	return append(args, l.campaign) // the campaign names its own memory, knowledge and hardware directories
}

// stopHookState counts how often the agent wanted to stop without a new submission in between.
type stopHookState struct {
	Submissions int64 `json:"submissions"`
	Idle        int   `json:"idle"`
	Rollover    bool  `json:"rollover,omitempty"`
}

func stopHookStatePath(campaignDir string, workerID int) string {
	sessDir := filepath.Join(campaignDir, "sessions")
	name := "stop-hook.json"
	if workerID > 0 {
		name = fmt.Sprintf("stop-hook-w%d.json", workerID)
	}
	return filepath.Join(sessDir, name)
}

func setStopHookRollover(ctx context.Context, campaignDir string, workerID int, rollover bool) {
	if strings.TrimSpace(campaignDir) == "" {
		return
	}
	path := stopHookStatePath(campaignDir, workerID)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return
	}
	unlock, lerr := proc.LockFile(ctx, path+".lock")
	if lerr == nil {
		defer unlock()
	}
	var st stopHookState
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st)
	}
	if st.Rollover == rollover {
		return
	}
	st.Rollover = rollover
	if b, err := json.Marshal(st); err == nil {
		_ = os.WriteFile(path, b, 0o644)
	}
}

func remainingWallAllowsRollover(ctx context.Context, b search.CampaignBudget) bool {
	if deadline, ok := ctx.Deadline(); ok && time.Until(deadline) < minRolloverRemainingWall {
		return false
	}
	if b.MaxWallSeconds != nil && (*b.MaxWallSeconds-b.WallSecondsUsed) < int64(minRolloverRemainingWall/time.Second) {
		return false
	}
	return true
}

func gatewayPromptTokens(gw *gateway.Gateway) int {
	if gw == nil {
		return 0
	}
	u := gw.LastReplyUsage()
	if len(u) == 0 {
		return 0
	}
	raw, err := json.Marshal(u)
	if err != nil {
		return 0
	}
	led := datarsi.ParseUsageJSON(raw)
	return led.UncachedInputTokens + led.CacheCreationTokens + led.CacheReadTokens
}

// maxIdleStops is how often in a row the stop hook sends an agent back to work that submits nothing.
const maxIdleStops = 2

// shouldEconomicallyRolloverWorkerSession implements SoL-Pi Online Context Compact's economic gate
// using the unified datarsi.ParseLatestTurnUsage parser shared across Claude and Codex session logs:
// once the active session has banked >=1 submission, allow a clean turn-end rollover into a fresh
// dehydrated Campaign Snapshot session when prompt replay reaches the context ceiling
// (default 350k tokens = 43.75 * 8000, clamped to 75% of the detected model context window and
// scaled by plateauEscapeContextFactor during plateau_escape — never killing hot <300k sessions
// on plateau_escape or fixed turn count alone).
func shouldEconomicallyRolloverWorkerSession(campaignDir string, workerID int, madeProgress bool, cacheWriteReadRatio float64) (bool, string) {
	return shouldEconomicallyRolloverWorkerSessionForSnapshot(campaignDir, workerID, madeProgress, cacheWriteReadRatio, 0)
}

func shouldEconomicallyRolloverWorkerSessionForSnapshot(campaignDir string, workerID int, madeProgress bool, cacheWriteReadRatio float64, snapshotBytes int) (bool, string) {
	return shouldEconomicallyRolloverWorkerSessionWithFallback(campaignDir, workerID, madeProgress, cacheWriteReadRatio, snapshotBytes, 0)
}

func shouldEconomicallyRolloverWorkerSessionWithFallback(campaignDir string, workerID int, madeProgress bool, cacheWriteReadRatio float64, snapshotBytes int, fallbackReplayToks int) (bool, string) {
	if !madeProgress || cacheWriteReadRatio <= 0 || campaignDir == "" {
		return false, ""
	}
	widStr := ""
	if workerID > 0 {
		widStr = strconv.Itoa(workerID)
	}
	rs, rsOK := gateway.ReadRouteState(search.WorkerRouteStatePath(campaignDir, widStr))
	inPlateau := rsOK && rs.Phase == "plateau_escape"
	latestLog := latestWorkerSessionLog(campaignDir, workerID)
	if latestLog == "" && fallbackReplayToks <= 0 {
		return false, ""
	}
	replayToks := 0
	if latestLog != "" {
		if turn, ok := datarsi.ParseLatestTurnUsage(latestLog); ok {
			replayToks = turn.UncachedInputTokens + turn.CacheCreationTokens + turn.CacheReadTokens
		}
	}
	if replayToks == 0 && fallbackReplayToks > 0 {
		replayToks = fallbackReplayToks
	}
	snapToks := estimatedCleanSnapshotToks
	if snapshotBytes > 0 {
		snapToks = max(estimatedCleanSnapshotToks, snapshotBytes/4)
	}
	threshold := int(cacheWriteReadRatio * float64(snapToks))
	if raw := strings.TrimSpace(os.Getenv("KARSI_MAX_CONTEXT_TOKENS")); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil && v > 0 {
			threshold = v
		}
	}
	if latestLog != "" {
		if win := detectSessionModelContextWindow(latestLog); win > 0 {
			clamped := max(minClampedRolloverContextToks, int(0.75*float64(win)))
			if threshold > clamped {
				threshold = clamped
			}
		}
	}
	effectiveThreshold := threshold
	if inPlateau {
		effectiveThreshold = int(plateauEscapeContextFactor * float64(threshold))
	}
	if replayToks > 0 && effectiveThreshold > 0 && replayToks >= effectiveThreshold {
		if inPlateau {
			return true, fmt.Sprintf("plateau_escape context replay %d tokens >= %.2fx*threshold (%d)", replayToks, plateauEscapeContextFactor, effectiveThreshold)
		}
		return true, fmt.Sprintf("context replay %d tokens >= %.1fx snapshot ceiling (%d)", replayToks, cacheWriteReadRatio, effectiveThreshold)
	}
	if replayToks == 0 && latestLog != "" {
		if estToks, toolTurns := estimateClaudeLiveReplayTokens(latestLog, snapToks); toolTurns >= 8 && effectiveThreshold > 0 && estToks >= effectiveThreshold {
			if inPlateau {
				return true, fmt.Sprintf("plateau_escape estimated context replay %d tokens (%d tool turns) >= %.2fx*threshold (%d)", estToks, toolTurns, plateauEscapeContextFactor, effectiveThreshold)
			}
			return true, fmt.Sprintf("estimated context replay %d tokens (%d tool turns) >= %.1fx snapshot ceiling (%d)", estToks, toolTurns, cacheWriteReadRatio, effectiveThreshold)
		}
	}
	return false, ""
}

func detectSessionModelContextWindow(logPath string) int {
	raw, err := os.ReadFile(logPath)
	if err != nil || len(raw) == 0 {
		return 0
	}
	detectedModel := ""
	for _, line := range bytes.Split(raw, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		if bytes.Contains(line, []byte(`"contextWindow"`)) {
			var doc struct {
				ModelUsage map[string]struct {
					ContextWindow int `json:"contextWindow"`
				} `json:"modelUsage"`
				ContextWindow int `json:"contextWindow"`
			}
			if json.Unmarshal(line, &doc) == nil {
				if doc.ContextWindow > 0 {
					return doc.ContextWindow
				}
				for _, mu := range doc.ModelUsage {
					if mu.ContextWindow > 0 {
						return mu.ContextWindow
					}
				}
			}
		}
		if detectedModel == "" && bytes.Contains(line, []byte(`"model"`)) {
			var ev struct {
				Type    string `json:"type"`
				Subtype string `json:"subtype"`
				Model   string `json:"model"`
			}
			if json.Unmarshal(line, &ev) == nil && ev.Model != "" && (ev.Subtype == "init" || ev.Type == "system") {
				detectedModel = strings.ToLower(ev.Model)
			}
		}
	}
	switch {
	case strings.Contains(detectedModel, "deepseek"):
		return 128_000
	case strings.Contains(detectedModel, "glm-5.2"), strings.Contains(detectedModel, "glm-5.3"), strings.Contains(detectedModel, "claude"):
		return 1_000_000
	default:
		return 0
	}
}

func estimateClaudeLiveReplayTokens(logPath string, snapToks int) (estReplayToks int, toolTurns int) {
	raw, err := os.ReadFile(logPath)
	if err != nil || len(raw) == 0 {
		return 0, 0
	}
	contentBytes := 0
	for _, line := range bytes.Split(raw, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 || line[0] != '{' {
			continue
		}
		var ev struct {
			Type    string `json:"type"`
			Message struct {
				Content json.RawMessage `json:"content"`
			} `json:"message"`
		}
		if json.Unmarshal(line, &ev) != nil {
			continue
		}
		if ev.Type == "assistant" || ev.Type == "user" {
			contentBytes += len(ev.Message.Content)
			if ev.Type == "user" && bytes.Contains(ev.Message.Content, []byte(`"tool_result"`)) {
				toolTurns++
			}
		}
	}
	if toolTurns == 0 {
		return 0, 0
	}
	return snapToks + contentBytes/4, toolTurns
}

func latestWorkerSessionLog(campaignDir string, workerID int) string {
	sessDir := filepath.Join(campaignDir, "sessions")
	entries, err := os.ReadDir(sessDir)
	if err != nil {
		return ""
	}
	wantPrefix := ""
	if workerID > 0 {
		wantPrefix = fmt.Sprintf("w%d-", workerID)
	}
	var latestLog, latestName string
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
		if info, ierr := e.Info(); ierr == nil && (latestLog == "" || info.ModTime().After(latestMod) || (info.ModTime().Equal(latestMod) && name > latestName)) {
			latestMod = info.ModTime()
			latestName = name
			latestLog = filepath.Join(sessDir, name)
		}
	}
	return latestLog
}

func isPathWithin(target, base string) bool {
	rel, err := filepath.Rel(base, target)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(os.PathSeparator)))
}

func resolveCanonicalPath(p string) string {
	abs, err := filepath.Abs(p)
	if err != nil {
		return filepath.Clean(p)
	}
	if real, err := filepath.EvalSymlinks(abs); err == nil {
		return real
	}
	// Walk upward to the deepest existing ancestor so symlinks in parent dirs are still resolved.
	cur := abs
	var tail []string
	for {
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		tail = append([]string{filepath.Base(cur)}, tail...)
		cur = parent
		if real, err := filepath.EvalSymlinks(cur); err == nil {
			parts := append([]string{real}, tail...)
			return filepath.Join(parts...)
		}
	}
	return filepath.Clean(abs)
}

func evaluateCampaignHookInput(rawStdin []byte, defaultCwd, campRoot string) (map[string]any, bool) {
	trimmed := bytes.TrimSpace(rawStdin)
	if len(trimmed) == 0 {
		return nil, false
	}
	var payload struct {
		HookEventName string         `json:"hook_event_name"`
		ToolName      string         `json:"tool_name"`
		Cwd           string         `json:"cwd"`
		ToolInput     map[string]any `json:"tool_input"`
	}
	if json.Unmarshal(trimmed, &payload) != nil || payload.HookEventName != "PreToolUse" {
		return nil, false
	}
	switch payload.ToolName {
	case "Read", "Edit", "Write", "MultiEdit", "Glob", "Grep":
	default:
		return nil, true
	}
	cwd := strings.TrimSpace(payload.Cwd)
	if cwd == "" {
		cwd = defaultCwd
	}
	if cwd == "" {
		if wd, err := os.Getwd(); err == nil {
			cwd = wd
		}
	}
	if cwd == "" {
		return nil, true
	}
	canonCwd := resolveCanonicalPath(cwd)
	canonRoot := ""
	if strings.TrimSpace(campRoot) != "" {
		canonRoot = resolveCanonicalPath(campRoot)
	}
	for _, field := range []string{"file_path", "path", "notebook_path"} {
		val, ok := payload.ToolInput[field].(string)
		if !ok || strings.TrimSpace(val) == "" {
			continue
		}
		target := val
		if !filepath.IsAbs(target) {
			target = filepath.Join(cwd, target)
		}
		canonTarget := resolveCanonicalPath(target)
		inWorkspace := isPathWithin(canonTarget, canonCwd)
		inCampRoot := canonRoot != "" && canonRoot != canonCwd && isPathWithin(canonTarget, canonRoot)
		if !inWorkspace || inCampRoot {
			return map[string]any{
				"hookSpecificOutput": map[string]any{
					"hookEventName":            "PreToolUse",
					"permissionDecision":       "deny",
					"permissionDecisionReason": "Built-in file tools are restricted to the campaign workspace. Do not read evaluation harnesses, workloads.json, or .karsi files; use campaign_submit diagnostics and KB tools.",
				},
			}, true
		}
	}
	return nil, true
}

func cmdCampaignHookWithOpts(ctx context.Context, s *search.CampaignService, id string, cacheWriteReadRatio float64, workerID int) (any, error) {
	if fi, err := os.Stdin.Stat(); err == nil && (fi.Mode()&os.ModeCharDevice) == 0 {
		if rawStdin, rerr := io.ReadAll(io.LimitReader(os.Stdin, 256*1024)); rerr == nil && len(rawStdin) > 0 {
			wd, _ := os.Getwd()
			if decision, handled := evaluateCampaignHookInput(rawStdin, wd, s.Root); handled {
				if decision == nil {
					return nil, nil
				}
				return decision, nil
			}
		}
	}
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
	if next.State != "active" || next.Budget.Spent() {
		return nil, nil // no output lets the agent stop
	}
	campDir := filepath.Join(s.Root, next.Campaign)
	path := stopHookStatePath(campDir, workerID)
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	unlock, lerr := proc.LockFile(ctx, path+".lock")
	if lerr == nil {
		defer unlock()
	}
	var st stopHookState
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st) // an unreadable count starts again
	}
	if st.Rollover {
		st.Rollover = false
		if b, err := json.Marshal(st); err == nil {
			_ = os.WriteFile(path, b, 0o644)
		}
		return nil, nil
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
	if remainingWallAllowsRollover(ctx, next.Budget) {
		if rollover, _ := shouldEconomicallyRolloverWorkerSession(campDir, workerID, madeProgress, cacheWriteReadRatio); rollover {
			return nil, nil
		}
	}
	reason := "The campaign still has budget. Submit the next minimal hunk in 1 turn via campaign_submit(edits=[{search, replace}] or patch, purpose=\"quick\", auto_promote=true)."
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
		if l.allowShell {
			cmd = append(cmd, "--allowedTools=mcp__"+mcpServerName+",Read,Edit,Write,Glob,Grep,Bash(cp:*),Bash(diff:*)")
		} else {
			// Physically unload 20+ unused built-in tool schemas (Bash/Task/WebFetch/Cron/etc.) and global skills
			// so Turn-1 prefix shrinks ~9x, MCP tools load eagerly without ToolSearch, and agents never stall on blocked ad-hoc python runs.
			cmd = append(cmd,
				"--disable-slash-commands",
				"--tools=Read,Edit,Write",
				"--system-prompt=You are an expert GPU kernel optimization engineer. The pre-staged kernel file in the working directory is already synced to the current parent and shown verbatim in the prompt snapshot — call campaign_submit directly on Turn 1 without calling Read first. PRIMARY 1-turn Action Fusion path: call campaign_submit(path=<kernel>, parent=<id>, edits=[{search, replace}], purpose=\"quick\", auto_promote=true, wait_seconds=90) (or compact SEARCH/REPLACE patch) directly — send only changed lines + <=2 context lines. Avoid separate Read+Edit turns and prefer surgical SEARCH/REPLACE hunks over echoing unchanged lines (mismatches return nearest_snippet). Use Edit only if inline edits cannot apply. Avoid drafting full verbatim kernel files inside thinking so output tokens stay available for tool calls — reason through bottlenecks and tile/index math as needed, then emit code directly in the tool call. Read inline case_us and next_state (including team_delta). Shell execution is disabled; campaign_submit compiles, checks correctness, and benchmarks on the GPU.",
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

func (l *agentLauncher) gatewayAuditPath() string {
	return store.GatewayAuditPath(filepath.Join(l.service.Root, l.campaign), l.workerID)
}

func (l *agentLauncher) gatewayRouteStatePath() string {
	widStr := ""
	if l.workerID > 0 {
		widStr = strconv.Itoa(l.workerID)
	}
	return search.WorkerRouteStatePath(filepath.Join(l.service.Root, l.campaign), widStr)
}

func (l *agentLauncher) startModelSwitchProxy(ctx context.Context) (*gateway.Gateway, []string, error) {
	rawUp := strings.TrimSpace(l.proxyUpstream)
	if rawUp == "" || l.service == nil || l.campaign == "" {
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
	rolloverCheck := new(atomic.Pointer[func(context.Context) bool])
	l.rolloverCheck = rolloverCheck
	deadline, _ := ctx.Deadline()
	gw, err := gateway.Start(gateway.Config{
		Deadline: deadline,
		ShouldHandoverOnGeneration: func(hctx context.Context) bool {
			if fn := rolloverCheck.Load(); fn != nil {
				return (*fn)(hctx)
			}
			return false
		},
		Rules: []gateway.EgressRule{{
			Hostnames:      []string{logicalHost},
			Upstream:       rawUp,
			AllowHTTP:      u.Scheme == "http",
			ReplaceHeaders: injs,
		}},
		DefaultUpstream: rawUp,
		AuditLogPath:    l.gatewayAuditPath(),
		CampaignID:      l.campaign,
		ModelSwitch: gateway.ModelSwitchConfig{
			StrongModel:    l.model,
			FastModel:      l.fastModel,
			RouteStatePath: l.gatewayRouteStatePath(),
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
	requested := min(maxParallelCampaignWorkers, max(1, l.workers))
	if l.service != nil {
		l.service.WarmBaselineProfile(ctx, l.campaign)
	}
	st, err := l.status(ctx)
	if err != nil {
		return err
	}
	campDir := filepath.Join(l.service.Root, l.campaign)
	var wlRep adapter.WorkloadReport
	if wb, werr := os.ReadFile(filepath.Join(campDir, "workloads.json")); werr == nil {
		_ = json.Unmarshal(wb, &wlRep)
	}
	manifest := search.BuildBucketShards(st.Cases, wlRep.Cases, requested)
	if err := search.SaveBucketShards(campDir, manifest); err != nil {
		return err
	}
	if manifest.SingleChainCapped && requested > 1 {
		fmt.Fprintf(os.Stderr, "capping --workers %d -> %d (single-chain/few-shape operator; parallel workers on one shape chain waste tokens)\n", requested, manifest.TotalWorkers)
	}
	total := manifest.TotalWorkers
	if total <= 1 {
		l.workers = 1
		single := *l
		single.workers = 1
		single.workerID = 0
		return single.runSingleWorker(ctx, 1)
	}
	sessDir := filepath.Join(campDir, "sessions")
	_ = os.MkdirAll(sessDir, 0o755)
	var seq atomic.Int64
	seq.Store(int64(nextSessionIndex(sessDir, filepath.Join(sessDir, "sessions.jsonl")) - 1))

	var jmu sync.Mutex
	var wg sync.WaitGroup
	var earlyWinHit atomic.Bool
	leadDone := make(chan struct{})
	var leadOnce sync.Once
	pCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	errs := make([]error, total)
	for i := 0; i < total; i++ {
		shard := manifest.Shards[i]
		child := *l
		child.workers = 1
		child.workerID = i + 1
		child.earlyWinCancel = cancel
		child.earlyWinHit = &earlyWinHit
		child.prefixLeadDone = leadDone
		child.prefixLeadOnce = &leadOnce
		service := *l.service // what the launcher shows this agent counts as read by it
		service.WorkerID = strconv.Itoa(child.workerID)
		child.service = &service
		child.workspace = filepath.Join(l.workspace, fmt.Sprintf("worker-%d", i+1))
		child.bucketFocusCases = shard.Cases
		child.ownedBucketLabel = shard.Label
		child.journalMu = &jmu
		child.nextSessionSeq = &seq
		if err := os.MkdirAll(child.workspace, 0o755); err != nil {
			return err
		}
		prestageSrc := st.Parent.SourcePath
		if shard.BestSHA != "" {
			ext := filepath.Ext(st.Parent.SourcePath)
			if ext == "" {
				ext = ".py"
			}
			candShardPath := filepath.Join(campDir, "sources", shard.BestSHA+ext)
			if _, serr := os.Stat(candShardPath); serr == nil {
				prestageSrc = candShardPath
			}
		}
		prestageWorkspaceBaseline(child.workspace, prestageSrc)
		idx := i
		wg.Add(1)
		go func() {
			defer wg.Done()
			if child.workerID == 1 {
				defer leadOnce.Do(func() { close(leadDone) })
			}
			errs[idx] = child.runSingleWorker(pCtx, total)
		}()
	}
	wg.Wait()
	return errors.Join(errs...)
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
		if l.workerID > 1 && n == 0 && l.prefixLeadDone != nil {
			waitCap := min(20*time.Second, max(time.Second, l.sessionLimit/4))
			select {
			case <-l.prefixLeadDone:
			case <-ctx.Done():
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
			staged = syncWorkspaceParent(l.workspace, staged, syncSrc)
		}
		l.snapshot = buildWorkerSessionSnapshot(l.workspace, st, staged, l.workerID, totalWorkers, l.bucketFocusCases, l.ownedBucketLabel, l.structureSeed)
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

func (l *agentLauncher) sessionWithRollover(ctx context.Context, command []string, limit time.Duration, rec *sessionRecord, extraEnv []string, beforeSubs int64) (error, bool) {
	sessCtx, cancelSess := context.WithCancel(ctx)
	defer cancelSess()
	var rolledOver atomic.Bool
	var wg sync.WaitGroup
	done := make(chan struct{})
	campDir := ""
	if l.service != nil && l.campaign != "" {
		campDir = filepath.Join(l.service.Root, l.campaign)
		setStopHookRollover(ctx, campDir, l.workerID, false)
		defer setStopHookRollover(context.WithoutCancel(ctx), campDir, l.workerID, false)
	}
	if l.gateway != nil {
		l.gateway.ResetRolloverDrain()
		defer func() {
			if l.rolloverCheck != nil {
				l.rolloverCheck.Store(nil)
			}
			l.gateway.ResetRolloverDrain()
		}()
	}
	// Monitor completed turns in both Codex and Claude JSONL streams so long tool_use chains
	// (where Claude's Stop hook never fires mid-chain) roll over cleanly at turn boundaries.
	// When running through our local Gateway, hand over synchronously on the next generation POST
	// so no in-flight upstream stream is killed mid-request.
	if (l.agent == "codex" || l.agent == "claude") && l.cacheWriteReadRatio > 0 && campDir != "" {
		snapBytes := len(l.snapshot)
		var evalMu sync.Mutex
		lastTurns := 0
		evaluateRollover := func(rctx context.Context, requireTurnBoundary bool) (bool, string) {
			evalMu.Lock()
			defer evalMu.Unlock()
			if rolledOver.Load() {
				return true, ""
			}
			if requireTurnBoundary {
				curTurns := countCompletedAgentTurns(l.agent, rec.Log)
				if curTurns <= lastTurns {
					return false, ""
				}
				lastTurns = curTurns
			}
			stNow, serr := l.status(rctx)
			if serr != nil || stNow.Budget.Progress() <= beforeSubs || len(stNow.Pending) > 0 {
				return false, ""
			}
			if !remainingWallAllowsRollover(rctx, stNow.Budget) {
				return false, ""
			}
			ok, why := shouldEconomicallyRolloverWorkerSessionWithFallback(
				campDir, l.workerID, true, l.cacheWriteReadRatio, snapBytes, gatewayPromptTokens(l.gateway),
			)
			if !ok {
				return false, ""
			}
			fmt.Fprintf(os.Stderr, "session %d: economic soft rollover (%s)\n", rec.Session, why)
			rolledOver.Store(true)
			setStopHookRollover(rctx, campDir, l.workerID, true)
			if l.gateway != nil {
				l.gateway.ArmRolloverDrain()
			}
			return true, why
		}
		if l.gateway != nil {
			fn := func(hctx context.Context) bool {
				ok, _ := evaluateRollover(hctx, false)
				return ok
			}
			if l.rolloverCheck != nil {
				l.rolloverCheck.Store(&fn)
			}
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			ticker := time.NewTicker(500 * time.Millisecond)
			defer ticker.Stop()
			var drainedAt time.Time
			var idleSince time.Time
			for {
				select {
				case <-done:
					return
				case <-sessCtx.Done():
					return
				case <-ticker.C:
					if !rolledOver.Load() {
						ok, _ := evaluateRollover(sessCtx, l.gateway == nil)
						if ok && l.gateway == nil {
							cancelSess()
							return
						}
						continue
					}
					// Gateway-backed rollover: never kill an in-flight upstream stream.
					// Wait for the handover reply to drain and give the CLI a grace period to exit cleanly.
					if l.gateway.RolloverDrained() {
						if drainedAt.IsZero() {
							drainedAt = time.Now()
						}
						if time.Since(drainedAt) >= 10*time.Second {
							cancelSess()
							return
						}
					} else if l.gateway.InFlight() == 0 {
						if idleSince.IsZero() {
							idleSince = time.Now()
						}
						if time.Since(idleSince) >= 15*time.Second {
							cancelSess()
							return
						}
					} else {
						idleSince = time.Time{}
					}
				}
			}
		}()
	}
	err := l.sessionWithExtraEnv(sessCtx, command, limit, rec, extraEnv)
	close(done)
	wg.Wait()
	return err, rolledOver.Load() && ctx.Err() == nil
}

func countCompletedAgentTurns(agent, logPath string) int {
	if agent == "claude" {
		return countClaudeCompletedToolResultBoundary(logPath)
	}
	return countCodexCompletedTurns(logPath)
}

func countClaudeCompletedToolResultBoundary(logPath string) int {
	raw, err := os.ReadFile(logPath)
	if err != nil || len(raw) == 0 {
		return 0
	}
	var lastLine []byte
	turns := 0
	for _, line := range bytes.Split(raw, []byte("\n")) {
		trimmed := bytes.TrimSpace(line)
		if len(trimmed) == 0 {
			continue
		}
		lastLine = trimmed
		if bytes.Contains(trimmed, []byte(`"type":"user"`)) && bytes.Contains(trimmed, []byte(`"tool_result"`)) {
			turns++
		}
	}
	if turns == 0 || len(lastLine) == 0 {
		return 0
	}
	if !bytes.Contains(lastLine, []byte(`"type":"user"`)) || !bytes.Contains(lastLine, []byte(`"tool_result"`)) {
		return 0
	}
	return turns
}

func countCodexCompletedTurns(logPath string) int {
	raw, err := os.ReadFile(logPath)
	if err != nil || len(raw) == 0 {
		return 0
	}
	return bytes.Count(raw, []byte(`"turn.completed"`)) + bytes.Count(raw, []byte(`"turn_completed"`))
}

func (l *agentLauncher) sessionWithExtraEnv(ctx context.Context, command []string, limit time.Duration, rec *sessionRecord, extraEnv []string) error {
	log, err := os.OpenFile(rec.Log, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer log.Close()
	if l.workerID == 1 && l.prefixLeadOnce != nil {
		defer l.prefixLeadOnce.Do(func() { close(l.prefixLeadDone) })
	}
	var teeWriter interface{ Write([]byte) (int, error) } = log
	if l.workerID == 1 && l.prefixLeadOnce != nil {
		teeWriter = &prefixLeadWriter{dst: log, once: l.prefixLeadOnce, done: l.prefixLeadDone, threshold: 128}
	}
	env := append(append([]string{}, l.sessionEnv()...), agentGPUIsolationEnv(l.isolateAgentGPU)...)
	if l.workerID > 0 {
		env = append(env, workerEnv+"="+strconv.Itoa(l.workerID))
	}
	env = append(env, extraEnv...)
	var gwAuditPath string
	prevAuditEvents := 0
	if l.service != nil && l.campaign != "" {
		gwAuditPath = l.gatewayAuditPath()
		if evs, gerr := gateway.ReadAuditLog(gwAuditPath); gerr == nil {
			prevAuditEvents = len(evs)
		}
	}
	grace := 10 * time.Second
	if deadline, ok := ctx.Deadline(); ok {
		// A process ignoring SIGTERM must not keep running past the campaign deadline.
		if limit <= 0 || limit+grace >= time.Until(deadline) {
			grace = 0
		}
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: command, Dir: l.workspace, Timeout: limit, TermGrace: grace,
		Env:            env,
		InheritSecrets: true, // the agent logs in to its own model
		GuardOrphans:   true, Tee: teeWriter,
	})
	rec.Seconds, rec.ExitCode, rec.Usage = res.Duration.Seconds(), res.ExitCode, normalizedSessionUsageJSON(rec.Log, res.Stdout)
	malformed := hasMalformedToolJSONEvent(res.Stdout) || hasMalformedToolJSONEvent(res.Stderr)
	if gwAuditPath != "" {
		if l.gateway != nil && !l.gateway.WaitIdle(5*time.Second) {
			fmt.Fprintf(os.Stderr, "session %d: a model request is still open; its tokens are not counted\n", rec.Session)
		}
		if evs, gerr := gateway.ReadAuditLog(gwAuditPath); gerr == nil && len(evs) > prevAuditEvents {
			rec.useGatewayUsage(search.MeterGatewayEvents(evs[prevAuditEvents:]))
			malformed = malformed || slices.ContainsFunc(evs[prevAuditEvents:], func(e gateway.AuditEvent) bool {
				return e.ErrorKind == "malformed_tool_json"
			})
		}
	}
	if malformed && l.service != nil && l.campaign != "" {
		if db, derr := store.Open(store.CampaignsDBPath(l.service.Root)); derr == nil {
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

// useGatewayUsage takes the gateway's token count unless the agent reported more. A killed agent
// reports nothing, and some upstreams send zeros until the last event of a reply.
func (r *sessionRecord) useGatewayUsage(m search.GatewayMeter) {
	r.Requests, r.Unmetered, r.Interrupted = m.Tokens.APICalls, m.Unmetered, m.Interrupted
	own := datarsi.ParseUsageJSON(r.Usage)
	ownBilled := datarsi.BilledEquivalentTokens(own.UncachedInputTokens, own.CacheCreationTokens, own.CacheReadTokens, own.OutputTokens)
	if m.Tokens.APICalls == 0 || (m.Unmetered > 0 && ownBilled > m.Billed()) {
		return
	}
	r.Usage, r.UsageSource = usageJSON(m.Tokens), datarsi.UsageSourceGateway
}

func usageJSON(led datarsi.SessionTokenLedger) json.RawMessage {
	b, _ := json.Marshal(map[string]int{
		"input_tokens":                led.UncachedInputTokens,
		"cache_creation_input_tokens": led.CacheCreationTokens,
		"cache_read_input_tokens":     led.CacheReadTokens,
		"output_tokens":               led.OutputTokens,
	})
	return b
}

type prefixLeadWriter struct {
	dst       *os.File
	once      *sync.Once
	done      chan struct{}
	threshold int
	written   int
}

func (w *prefixLeadWriter) Write(p []byte) (int, error) {
	n, err := w.dst.Write(p)
	w.written += n
	if w.written >= w.threshold {
		w.once.Do(func() { close(w.done) })
	}
	return n, err
}

// canCrossRelayEndpoints prevents private/custom endpoint runs (e.g. LiteLLM via
// ANTHROPIC_BASE_URL) from jumping across providers to an external OAuth CLI.
func canCrossRelayEndpoints(primaryAgent string) bool {
	hasAnthBase := strings.TrimSpace(os.Getenv("ANTHROPIC_BASE_URL")) != ""
	hasOAIBase := strings.TrimSpace(os.Getenv("OPENAI_BASE_URL")) != ""
	if primaryAgent == "claude" && hasAnthBase && !hasOAIBase {
		return false
	}
	if primaryAgent == "codex" && hasOAIBase && !hasAnthBase {
		return false
	}
	return true
}

func modelMatchesAgent(model, agent string) bool {
	low := strings.ToLower(strings.TrimSpace(model))
	if low == "" {
		return false
	}
	switch agent {
	case "claude":
		return strings.Contains(low, "claude")
	case "codex":
		return strings.Contains(low, "gpt") || strings.Contains(low, "codex") ||
			strings.HasPrefix(low, "o1") || strings.HasPrefix(low, "o3") || strings.HasPrefix(low, "o4")
	default:
		return false
	}
}

func (l *agentLauncher) tryRelay(primaryAgent, primaryModel, primaryFast string, barrenSessions int, ready map[string]bool) bool {
	if strings.TrimSpace(l.proxyUpstream) != "" {
		return false
	}
	next, model, switched := maybeRelayAgentHarness(primaryAgent, primaryModel, l.agent, l.model, l.extra, barrenSessions, ready)
	if switched {
		fmt.Fprintf(os.Stderr, "agent relay: switching %s -> %s after %d barren session(s)\n", l.agent, next, barrenSessions)
		l.agent, l.model, l.fastModel = next, model, relayModel(primaryAgent, primaryFast, next)
	}
	return switched
}

func relayModel(primaryAgent, primaryModel, target string) string {
	if target == primaryAgent || modelMatchesAgent(primaryModel, target) {
		return primaryModel
	}
	return ""
}

func maybeRelayAgentHarness(primaryAgent, primaryModel, curAgent, curModel string, extra []string, barrenSessions int, ready map[string]bool) (nextAgent, nextModel string, switched bool) {
	if barrenSessions < 2 || len(extra) > 0 || (curAgent != "claude" && curAgent != "codex") {
		return curAgent, curModel, false
	}
	alt := "codex"
	if curAgent == "codex" {
		alt = "claude"
	}
	if !ready[alt] {
		return curAgent, curModel, false
	}
	return alt, relayModel(primaryAgent, primaryModel, alt), true
}

// normalizedSessionUsageJSON reads the agent's own token count from its log, or else from its output.
func normalizedSessionUsageJSON(logPath string, stdout []byte) json.RawMessage {
	if logPath != "" {
		if led, ok := datarsi.ParseSessionLogUsage(logPath); ok {
			return usageJSON(led)
		}
	}
	return reportedUsage(stdout)
}

// reportedUsage finds the latest normalized token count in JSON lines printed by codex/claude
// as a fallback when no session log file was captured.
func reportedUsage(stdout []byte) json.RawMessage {
	lines := bytes.Split(stdout, []byte("\n"))
	for i := len(lines) - 1; i >= 0; i-- {
		var ev struct {
			Usage   json.RawMessage `json:"usage"`
			Message struct {
				Usage json.RawMessage `json:"usage"`
			} `json:"message"`
		}
		if json.Unmarshal(lines[i], &ev) != nil {
			continue
		}
		raw := ev.Usage
		if len(raw) == 0 || string(raw) == "null" {
			raw = ev.Message.Usage
		}
		if len(raw) == 0 || string(raw) == "null" {
			continue
		}
		led := datarsi.ParseUsageJSON(raw)
		if led.APICalls == 0 {
			continue
		}
		b, err := json.Marshal(map[string]int{
			"input_tokens":                led.UncachedInputTokens,
			"cache_creation_input_tokens": led.CacheCreationTokens,
			"cache_read_input_tokens":     led.CacheReadTokens,
			"output_tokens":               led.OutputTokens,
		})
		if err == nil {
			return b
		}
		return raw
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
	retryDelay := 30 * time.Second
	if raw := strings.TrimSpace(os.Getenv("KARSI_RETRY_DELAY")); raw != "" {
		if d, derr := time.ParseDuration(raw); derr == nil && d >= 0 {
			retryDelay = d
		}
	}
	l := &agentLauncher{
		isolateAgentGPU:     true,
		retryDelay:          retryDelay,
		maxThinkingTokens:   0,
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
	fs.BoolVar(&l.allowShell, "allow-shell", false, "keep Bash/Glob/Grep tools enabled in claude sessions (default false for slim context)")
	fs.DurationVar(&l.sessionLimit, "session-timeout", 2*time.Hour, "longest single agent session")
	fs.IntVar(&l.maxSessions, "max-sessions", 0, "stop after this many sessions (default: only the campaign budget stops it)")
	fs.IntVar(&l.maxIdle, "max-idle-sessions", 3, "stop after this many sessions in a row without a submission")
	fs.IntVar(&l.workers, "workers", 1, "parallel shape-bucket specialist workspaces sharing the campaign ledger (1..4)")
	_ = fs.Parse(args)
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
	runErr := l.run(ctx)
	if ctx.Err() != nil {
		return fmt.Errorf("interrupted; campaign %s is still active, run the same command to continue it", l.campaign)
	}
	// Only a spent budget ends the campaign. Whatever else stopped the sessions can be put right.
	if st, err = l.status(ctx); err != nil {
		return errors.Join(runErr, err)
	}
	if st.State == "active" && !st.Budget.Spent() {
		if runErr == nil && l.workers > 1 && l.earlyWinRooflinePct > 0 && l.service != nil {
			if ew, ewErr := l.service.CheckEarlyWin(ctx, l.campaign, l.earlyWinRooflinePct); ewErr == nil && ew.Reached {
				fmt.Fprintf(os.Stderr, "campaign %s converged via early-win (%s); running finish confirmation\n", l.campaign, ew.Reason)
				goto finishLoop
			}
		}
		fmt.Fprintf(os.Stderr, "campaign %s is still active: run the same command to continue it, or campaign finish to re-test the best kernel and close it\n", l.campaign)
		return runErr
	}
finishLoop:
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

func (l *agentLauncher) runMultiStart(ctx context.Context, plan search.MultiStartPlan) error {
	if len(plan.Campaigns) < 2 {
		return errors.New("multi-start plan needs at least 2 campaigns")
	}
	if l.maxSessions == 0 && plan.Stage1WallSeconds == 0 && plan.Stage1MaxSubmissions == nil && plan.Stage1MaxGPUSeconds == nil {
		return errors.New("this campaign has no budget, so the launcher would never stop; pass --max-sessions")
	}
	children := make([]*agentLauncher, len(plan.Campaigns))
	for i, cid := range plan.Campaigns {
		child := *l
		child.campaign = cid
		child.workers = 1
		child.workerID = 0
		child.workspace = filepath.Join(l.workspace, fmt.Sprintf("start-%d", i+1))
		if i < len(plan.Structures) {
			child.structureSeed = plan.Structures[i]
		}
		if err := os.MkdirAll(child.workspace, 0o755); err != nil {
			return err
		}
		if st, serr := child.status(ctx); serr == nil {
			prestageWorkspaceBaseline(child.workspace, st.Parent.SourcePath)
		}
		children[i] = &child
	}

	var runErr error
	if plan.WinnerCampaign == "" {
		fmt.Fprintf(os.Stderr, "multi-start stage 1: launching %d parallel structure starts (stage1_wall=%ds, stage2_wall=%ds)\n",
			len(children), plan.Stage1WallSeconds, plan.Stage2WallSeconds)
		var wg sync.WaitGroup
		errs := make([]error, len(children))
		for i, ch := range children {
			idx := i
			c := ch
			wg.Add(1)
			go func() {
				defer wg.Done()
				errs[idx] = c.run(ctx)
			}()
		}
		wg.Wait()
		if ctx.Err() != nil {
			return fmt.Errorf("interrupted during multi-start stage 1; campaigns %v remain active", plan.Campaigns)
		}
		stage1Err := errors.Join(errs...)
		allFailed := true
		for _, e := range errs {
			if e == nil {
				allFailed = false
				break
			}
		}
		if allFailed {
			var totalProgress int64
			for _, ch := range children {
				if st, serr := ch.status(ctx); serr == nil {
					totalProgress += st.Budget.Progress()
				}
			}
			if totalProgress == 0 {
				return fmt.Errorf("multi-start stage 1 aborted: all starts failed with zero evaluations: %w", stage1Err)
			}
		}
		var serr error
		plan, serr = l.service.SettleStage1AndExtendWinner(ctx, plan)
		if serr != nil {
			return errors.Join(stage1Err, serr)
		}
		for _, st := range plan.Standings {
			tag := "ABANDONED"
			if st.Winner {
				tag = "WINNER->STAGE2"
			}
			fmt.Fprintf(os.Stderr, "multi-start stage 1 [%s] %s: eff=%.3fx score=%.3fx quick=%.3fx spills=%d evals=%d\n",
				tag, st.Campaign, st.EffectiveSpeedup, st.BestScoreSpeedup, st.BestQuickSpeedup, st.BestSpills, st.Evaluations)
		}
		runErr = stage1Err
	}

	var winner *agentLauncher
	for _, ch := range children {
		if ch.campaign == plan.WinnerCampaign {
			winner = ch
			break
		}
	}
	if winner == nil {
		return fmt.Errorf("multi-start winner %q not found in plan %v", plan.WinnerCampaign, plan.Campaigns)
	}
	winner.structureSeed = strings.TrimSpace(winner.structureSeed + " [Stage 2 Concentrate] Keep the winning parallel layout, eliminate any remaining register spills (n_spills -> 0 via dynamic K/reduction tiling; never tl.static_range), optimize lagging shapes, and synthesize complementary specialists.")
	fmt.Fprintf(os.Stderr, "multi-start stage 2: continuing winner %s in %s (+%ds wall)\n", winner.campaign, winner.workspace, plan.Stage2WallSeconds)
	stage2Err := winner.run(ctx)
	runErr = errors.Join(runErr, stage2Err)
	if ctx.Err() != nil {
		return fmt.Errorf("interrupted during multi-start stage 2; winner %s is still active", winner.campaign)
	}
	st, err := winner.status(ctx)
	if err != nil {
		return errors.Join(runErr, err)
	}
	if st.State == "active" && !st.Budget.Spent() {
		fmt.Fprintf(os.Stderr, "multi-start winner %s is still active: run again to continue or campaign finish to close\n", winner.campaign)
		return runErr
	}
	for {
		out, err := l.service.Finish(ctx, tools.CampaignFinishArgs{Campaign: winner.campaign})
		if err != nil {
			return errors.Join(runErr, err)
		}
		if rep := out.(search.CampaignReport); rep.State == "closed" || len(rep.Pending) == 0 {
			return errors.Join(runErr, printJSON(rep))
		}
	}
}
