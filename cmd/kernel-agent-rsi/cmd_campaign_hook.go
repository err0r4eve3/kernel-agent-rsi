package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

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
	if lerr != nil {
		return
	}
	defer unlock()
	var st stopHookState
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st)
	}
	if st.Rollover == rollover {
		return
	}
	st.Rollover = rollover
	if b, err := json.Marshal(st); err == nil {
		_ = proc.WriteFileAtomic(path, b, 0o644)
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
	if lerr != nil {
		return nil, fmt.Errorf("lock stop-hook state: %w", lerr)
	}
	defer unlock()
	var st stopHookState
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st) // an unreadable count starts again
	}
	if st.Rollover {
		st.Rollover = false
		if b, err := json.Marshal(st); err == nil {
			_ = proc.WriteFileAtomic(path, b, 0o644)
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
	if err := proc.WriteFileAtomic(path, b, 0o644); err != nil {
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
