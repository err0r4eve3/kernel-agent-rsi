package main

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
			if werr := proc.WriteFileAtomic(staged, srcBytes, 0o644); werr != nil {
				fmt.Fprintf(os.Stderr, "warning: prestage workspace baseline %s: %v\n", staged, werr)
			}
		}
	}
	return staged
}

func syncWorkspaceParent(workspace, staged, parentPath string) (string, error) {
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
