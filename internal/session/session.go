package session

import (
	"bytes"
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

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Record captures one session row in sessions/sessions.jsonl.
type Record struct {
	Session     int             `json:"session"`
	Agent       string          `json:"agent"`
	ToolPolicy  string          `json:"tool_policy,omitempty"`
	Status      string          `json:"status,omitempty"`
	StartedAt   string          `json:"started_at"`
	Seconds     float64         `json:"seconds"`
	ExitCode    int             `json:"exit_code"`
	Error       string          `json:"error,omitempty"`
	Submissions int             `json:"submissions"`
	Usage       json.RawMessage `json:"usage,omitempty"`
	UsageSource string          `json:"usage_source,omitempty"`
	Requests    int             `json:"requests,omitempty"`
	Unmetered   int             `json:"unmetered_requests,omitempty"`
	Interrupted int             `json:"interrupted_requests,omitempty"`
	Log         string          `json:"log"`
}

// SessionEnv returns extra environment variables injected into the coding-agent process.
func (l *Launcher) SessionEnv() []string {
	if l.Agent != "claude" {
		return nil
	}
	return l.claudeSessionEnv()
}

// NextSessionIndex returns 1 + the highest session index seen in journal or orphan *.log files.
func NextSessionIndex(dir, journal string) int {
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

// UniqueWorkerSessionLogPath allocates a non-clobbering session log path under dir.
func UniqueWorkerSessionLogPath(dir string, workerID, sessionNum int) string {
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

func (l *Launcher) sessionWithRollover(ctx context.Context, command []string, limit time.Duration, rec *Record, extraEnv []string, beforeSubs int64) (error, bool) {
	sessCtx, cancelSess := context.WithCancel(ctx)
	defer cancelSess()
	var rolledOver atomic.Bool
	var wg sync.WaitGroup
	done := make(chan struct{})
	campDir := ""
	if l.Service != nil && l.Campaign != "" {
		campDir = filepath.Join(l.Service.Root, l.Campaign)
		setStopHookRollover(ctx, campDir, l.WorkerID, false)
		defer setStopHookRollover(context.WithoutCancel(ctx), campDir, l.WorkerID, false)
	}
	if l.Gateway != nil {
		l.Gateway.ResetRolloverDrain()
		defer func() {
			if l.rolloverCheck != nil {
				l.rolloverCheck.Store(nil)
			}
			l.Gateway.ResetRolloverDrain()
		}()
	}
	if (l.Agent == "codex" || l.Agent == "claude") && l.CacheWriteReadRatio > 0 && campDir != "" {
		snapBytes := len(l.Snapshot)
		var evalMu sync.Mutex
		lastTurns := 0
		evaluateRollover := func(rctx context.Context, requireTurnBoundary bool) (bool, string) {
			evalMu.Lock()
			defer evalMu.Unlock()
			if rolledOver.Load() {
				return true, ""
			}
			if requireTurnBoundary {
				curTurns := countCompletedAgentTurns(l.Agent, rec.Log)
				if curTurns <= lastTurns {
					return false, ""
				}
				lastTurns = curTurns
			}
			stNow, serr := l.status(rctx)
			if serr != nil || stNow.Budget.Progress() <= beforeSubs || len(stNow.Pending) > 0 {
				return false, ""
			}
			if !RemainingWallAllowsRollover(rctx, stNow.Budget) {
				return false, ""
			}
			ok, why := shouldEconomicallyRolloverWorkerSessionWithFallback(
				campDir, l.WorkerID, true, l.CacheWriteReadRatio, snapBytes, gatewayPromptTokens(l.Gateway),
			)
			if !ok {
				return false, ""
			}
			fmt.Fprintf(os.Stderr, "session %d: economic soft rollover (%s)\n", rec.Session, why)
			rolledOver.Store(true)
			setStopHookRollover(rctx, campDir, l.WorkerID, true)
			if l.Gateway != nil {
				l.Gateway.ArmRolloverDrain()
			}
			return true, why
		}
		if l.Gateway != nil {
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
						ok, _ := evaluateRollover(sessCtx, l.Gateway == nil)
						if ok && l.Gateway == nil {
							cancelSess()
							return
						}
						continue
					}
					if l.Gateway.RolloverDrained() {
						if drainedAt.IsZero() {
							drainedAt = time.Now()
						}
						if time.Since(drainedAt) >= 10*time.Second {
							cancelSess()
							return
						}
					} else if l.Gateway.InFlight() == 0 {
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
	err := l.SessionWithExtraEnv(sessCtx, command, limit, rec, extraEnv)
	close(done)
	wg.Wait()
	return err, rolledOver.Load() && ctx.Err() == nil
}

func countCompletedAgentTurns(agent, logPath string) int {
	if agent == "claude" {
		return CountClaudeCompletedToolResultBoundary(logPath)
	}
	return countCodexCompletedTurns(logPath)
}

// CountClaudeCompletedToolResultBoundary counts completed tool_result turn boundaries in a Claude stream-json log,
// returning 0 when an assistant tool_use is still in flight at EOF.
func CountClaudeCompletedToolResultBoundary(logPath string) int {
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

// SessionWithExtraEnv executes one isolated agent subprocess and meters both agent and gateway token usage.
func (l *Launcher) SessionWithExtraEnv(ctx context.Context, command []string, limit time.Duration, rec *Record, extraEnv []string) error {
	log, err := os.OpenFile(rec.Log, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer log.Close()
	isLead := (l.prefixLead || l.WorkerID == 1) && l.prefixLeadOnce != nil
	if isLead {
		defer l.prefixLeadOnce.Do(func() { close(l.prefixLeadDone) })
	}
	var teeWriter interface{ Write([]byte) (int, error) } = log
	if isLead {
		teeWriter = &PrefixLeadWriter{Dst: log, Once: l.prefixLeadOnce, Done: l.prefixLeadDone, Threshold: 128, AwaitModelEvent: true}
	}
	env := append(append([]string{}, l.SessionEnv()...), AgentGPUIsolationEnv(l.IsolateAgentGPU)...)
	if l.WorkerID > 0 {
		env = append(env, WorkerEnv+"="+strconv.Itoa(l.WorkerID))
	}
	env = append(env, extraEnv...)
	var gwAuditPath string
	prevAuditEvents := 0
	if l.Service != nil && l.Campaign != "" {
		gwAuditPath = l.GatewayAuditPath()
		evs, _ := gateway.ReadAuditLog(gwAuditPath) // best-effort: the read after the session reports damage
		prevAuditEvents = len(evs)
	}
	grace := 10 * time.Second
	if deadline, ok := l.currentWallDeadline(ctx); ok {
		if limit <= 0 || limit+grace >= time.Until(deadline) {
			grace = 0
		}
	}
	res, err := proc.RunIsolated(ctx, proc.RunOptions{
		Command: command, Dir: l.Workspace, Timeout: limit, TermGrace: grace,
		Env:            env,
		InheritSecrets: true,
		GuardOrphans:   true, Tee: teeWriter,
	})
	rec.Seconds, rec.ExitCode, rec.Usage = res.Duration.Seconds(), res.ExitCode, NormalizedSessionUsageJSON(rec.Log, res.Stdout)
	malformed := HasMalformedToolJSONEvent(res.Stdout) || HasMalformedToolJSONEvent(res.Stderr)
	if gwAuditPath != "" {
		if l.Gateway != nil && !l.Gateway.WaitIdle(5*time.Second) {
			fmt.Fprintf(os.Stderr, "session %d: a model request is still open; its tokens are not counted\n", rec.Session)
		}
		evs, gerr := gateway.ReadAuditLog(gwAuditPath)
		if gerr != nil && !errors.Is(gerr, os.ErrNotExist) {
			fmt.Fprintf(os.Stderr, "session %d: gateway log %s: %v\n", rec.Session, gwAuditPath, gerr)
		}
		if len(evs) > prevAuditEvents {
			rec.useGatewayUsage(search.MeterGatewayEvents(evs[prevAuditEvents:]))
			malformed = malformed || slices.ContainsFunc(evs[prevAuditEvents:], func(e gateway.AuditEvent) bool {
				return e.ErrorKind == "malformed_tool_json"
			})
		}
	}
	if malformed && l.Service != nil && l.Campaign != "" {
		// best-effort: open campaign DB to record malformed tool JSON friction
		if db, derr := store.Open(store.CampaignsDBPath(l.Service.Root)); derr == nil {
			// best-effort: friction logging does not alter session exit status
			_, _, _ = db.RecordFriction(context.WithoutCancel(ctx), store.Friction{
				CampaignID: l.Campaign,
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

func (r *Record) useGatewayUsage(m search.GatewayMeter) {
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

// CanCrossRelayEndpoints reports whether cross-CLI relay is safe without leaking across private base URLs.
func CanCrossRelayEndpoints(primaryAgent string) bool {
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

// TryRelay switches between claude and codex after barren sessions when no proxy upstream or extra args bind the CLI.
func (l *Launcher) TryRelay(primaryAgent, primaryModel, primaryFast string, barrenSessions int, ready map[string]bool) bool {
	if strings.TrimSpace(l.ProxyUpstream) != "" {
		return false
	}
	next, model, switched := MaybeRelayAgentHarness(primaryAgent, primaryModel, l.Agent, l.Model, l.Extra, barrenSessions, ready)
	if switched {
		fmt.Fprintf(os.Stderr, "agent relay: switching %s -> %s after %d barren session(s)\n", l.Agent, next, barrenSessions)
		l.Agent, l.Model, l.FastModel = next, model, relayModel(primaryAgent, primaryFast, next)
	}
	return switched
}

func relayModel(primaryAgent, primaryModel, target string) string {
	if target == primaryAgent || modelMatchesAgent(primaryModel, target) {
		return primaryModel
	}
	return ""
}

// MaybeRelayAgentHarness decides whether to relay across claude and codex harnesses after barren sessions.
func MaybeRelayAgentHarness(primaryAgent, primaryModel, curAgent, curModel string, extra []string, barrenSessions int, ready map[string]bool) (nextAgent, nextModel string, switched bool) {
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

// NormalizedSessionUsageJSON reads the agent's normalized token count from its log or stdout fallback.
func NormalizedSessionUsageJSON(logPath string, stdout []byte) json.RawMessage {
	if logPath != "" {
		if led, ok := datarsi.ParseSessionLogUsage(logPath); ok {
			return usageJSON(led)
		}
	}
	return reportedUsage(stdout)
}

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
		return usageJSON(led)
	}
	return nil
}

// PrestageWorkspaceBaseline copies sourcePath to workspace/kernel.<ext> if not yet created.
func PrestageWorkspaceBaseline(workspace, sourcePath string) string {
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
			if werr := proc.WriteFileAtomic(staged, srcBytes, 0o644); werr != nil {
				fmt.Fprintf(os.Stderr, "warning: prestage workspace baseline %s: %v\n", staged, werr)
			}
		}
	}
	return staged
}

// SyncWorkspaceParent syncs staged to parentPath while backing up any modified draft to kernel.prev_session.<ext>.
func SyncWorkspaceParent(workspace, staged, parentPath string) (string, error) {
	if staged == "" || parentPath == "" {
		return staged, nil
	}
	parentBytes, err := os.ReadFile(parentPath)
	if err != nil {
		return staged, fmt.Errorf("read parent source %s: %w", parentPath, err)
	}
	if len(parentBytes) == 0 {
		return staged, fmt.Errorf("parent source %s is empty", parentPath)
	}
	curBytes, cerr := os.ReadFile(staged)
	if cerr == nil && bytes.Equal(curBytes, parentBytes) {
		return staged, nil
	}
	if cerr != nil && !errors.Is(cerr, os.ErrNotExist) {
		return staged, fmt.Errorf("read staged workspace source %s: %w", staged, cerr)
	}
	if cerr == nil && len(curBytes) > 0 {
		ext := filepath.Ext(staged)
		if ext == "" {
			ext = ".py"
		}
		if berr := proc.WriteFileAtomic(filepath.Join(workspace, "kernel.prev_session"+ext), curBytes, 0o644); berr != nil {
			return staged, fmt.Errorf("backup previous workspace source: %w", berr)
		}
	}
	if werr := proc.WriteFileAtomic(staged, parentBytes, 0o644); werr != nil {
		return staged, fmt.Errorf("sync workspace parent %s: %w", staged, werr)
	}
	return staged, nil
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
