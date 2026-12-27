package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

const (
	routeStateFilename    = "route_state.json"
	maxModelSwitchBodyLen = 32 * 1024 * 1024
)

// RouteState captures the deterministic campaign search phase written by CampaignService
// so Gateway and launcher sessions can perform zero-Judge SoL-Pi v2 Model Switch routing
// without introducing upward L2->L3 dependencies.
type RouteState struct {
	Schema                 string `json:"schema"`
	Campaign               string `json:"campaign,omitempty"`
	Phase                  string `json:"phase"`            // "explore" | "routine_repair" | "plateau_escape"
	RecommendedTier        string `json:"recommended_tier"` // "strong" | "fast"
	TrailingBarren         int    `json:"trailing_barren"`
	ConsecutiveRepairFails int    `json:"consecutive_repair_fails"`
	LastVerdict            string `json:"last_verdict,omitempty"`
	DisableThinking        bool   `json:"disable_thinking,omitempty"`
	UpdatedAt              string `json:"updated_at"`
}

// ModelSwitchConfig configures deterministic strong/fast model routing on outbound LLM POSTs.
type ModelSwitchConfig struct {
	StrongModel    string `json:"strong_model,omitempty"`
	FastModel      string `json:"fast_model,omitempty"`
	RouteStatePath string `json:"route_state_path,omitempty"`
}

// RouteStatePath returns the canonical route_state.json path inside one campaign directory.
func RouteStatePath(campaignDir string) string {
	if strings.TrimSpace(campaignDir) == "" {
		return ""
	}
	return filepath.Join(campaignDir, routeStateFilename)
}

// WriteRouteState atomically persists RouteState inside campaignDir using a unique temp file
// so concurrent MCP processes never race on a shared .tmp path.
func WriteRouteState(campaignDir string, st RouteState) error {
	return WriteRouteStateFile(RouteStatePath(campaignDir), st)
}

// WriteRouteStateFile is WriteRouteState for the route state of one worker; an empty path does nothing.
func WriteRouteStateFile(path string, st RouteState) error {
	if strings.TrimSpace(path) == "" {
		return nil
	}
	if !st.DisableThinking {
		if prev, ok := ReadRouteState(path); ok && prev.DisableThinking {
			st.DisableThinking = true
		}
	}
	if st.Schema == "" {
		st.Schema = "karsi-route-state/v1"
	}
	if st.UpdatedAt == "" {
		st.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(path, append(b, '\n'), 0o644)
}

// ReadRouteState reads RouteState from path, returning false if absent or unreadable.
func ReadRouteState(path string) (RouteState, bool) {
	if strings.TrimSpace(path) == "" {
		return RouteState{}, false
	}
	b, err := os.ReadFile(path)
	if err != nil || len(b) == 0 {
		return RouteState{}, false
	}
	var st RouteState
	if json.Unmarshal(b, &st) != nil || st.Phase == "" {
		return RouteState{}, false
	}
	return st, true
}

func isLLMGenerationPath(urlPath string) bool {
	p := strings.ToLower(strings.TrimRight(urlPath, "/"))
	return strings.HasSuffix(p, "/messages") ||
		strings.HasSuffix(p, "/chat/completions") ||
		strings.HasSuffix(p, "/responses")
}

func (g *Gateway) resolveSwitchedModel(origModel string) string {
	ms := g.cfg.ModelSwitch
	strong := strings.TrimSpace(ms.StrongModel)
	fast := strings.TrimSpace(ms.FastModel)
	if strong == "" && fast == "" {
		return ""
	}
	st, ok := ReadRouteState(ms.RouteStatePath)
	if ok && (st.RecommendedTier == "fast" || st.Phase == "routine_repair") && fast != "" {
		return fast
	}
	if strong != "" {
		return strong
	}
	return origModel
}

func (g *Gateway) tripDisableThinking() {
	g.disableThinking.Store(true)
	rp := strings.TrimSpace(g.cfg.ModelSwitch.RouteStatePath)
	if rp == "" {
		return
	}
	st, ok := ReadRouteState(rp)
	if !ok || st.Phase == "" {
		st = RouteState{
			Campaign: g.cfg.CampaignID,
			Phase:    "explore",
		}
	}
	if st.DisableThinking {
		return
	}
	st.DisableThinking = true
	st.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	_ = WriteRouteStateFile(rp, st)
}

func (g *Gateway) shouldDisableThinking(doc map[string]any) bool {
	if g.disableThinking.Load() {
		return true
	}
	if st, ok := ReadRouteState(g.cfg.ModelSwitch.RouteStatePath); ok && st.DisableThinking {
		g.disableThinking.Store(true)
		return true
	}
	if trailingAssistantTruncatedInPureThinking(doc) {
		g.tripDisableThinking()
		return true
	}
	return false
}

func (g *Gateway) applyModelSwitch(r *http.Request) (body io.Reader, contentLen int64, routedModel string, reqThinkingBudget int, isMessagesPath bool, err error) {
	if r.Method != http.MethodPost || r.Body == nil || !isLLMGenerationPath(r.URL.Path) {
		return r.Body, -1, "", 0, false, nil
	}
	ms := g.cfg.ModelSwitch
	hasSwitch := strings.TrimSpace(ms.StrongModel) != "" || strings.TrimSpace(ms.FastModel) != ""
	isMessagesPath = strings.HasSuffix(strings.ToLower(strings.TrimRight(r.URL.Path, "/")), "/messages")
	if !hasSwitch && !isMessagesPath {
		return r.Body, -1, "", 0, false, nil
	}
	raw, rerr := io.ReadAll(io.LimitReader(r.Body, maxModelSwitchBodyLen+1))
	_ = r.Body.Close()
	if rerr != nil {
		return bytes.NewReader(raw), int64(len(raw)), "", 0, isMessagesPath, nil
	}
	if len(raw) > maxModelSwitchBodyLen {
		return nil, -1, "", 0, isMessagesPath, fmt.Errorf("request body exceeds %d byte model-switch limit", maxModelSwitchBodyLen)
	}
	var doc map[string]any
	if json.Unmarshal(raw, &doc) != nil {
		return bytes.NewReader(raw), int64(len(raw)), "", 0, isMessagesPath, nil
	}
	origModel, _ := doc["model"].(string)
	if strings.TrimSpace(origModel) == "" {
		return bytes.NewReader(raw), int64(len(raw)), "", 0, isMessagesPath, nil
	}
	if th, ok := doc["thinking"].(map[string]any); ok {
		if tt, _ := th["type"].(string); tt == "enabled" {
			if bt, ok := th["budget_tokens"].(float64); ok && bt > 0 {
				reqThinkingBudget = int(bt)
			}
		}
	}
	disableThinking := isMessagesPath && g.shouldDisableThinking(doc)
	changed := false
	targetModel := origModel
	if hasSwitch {
		if switched := g.resolveSwitchedModel(origModel); switched != "" && switched != origModel {
			targetModel = switched
			doc["model"] = targetModel
			sanitizeCrossModelHistory(doc)
			changed = true
		}
	}
	// Runaway thinking truncation & overrun breaker (Anthropic /v1/messages):
	// once triggered (either from a truncated pure-thinking turn, Claude Code's stripped
	// "Output token limit hit" retry, or a prior response ignoring thinking.budget_tokens),
	// force thinking={"type":"disabled"} and scrub prior thinking blocks so the model
	// immediately emits edits/tool calls instead of burning max_tokens in reasoning.
	if disableThinking {
		doc["thinking"] = map[string]any{"type": "disabled"}
		sanitizeCrossModelHistory(doc)
		changed = true
	}
	if !changed {
		return bytes.NewReader(raw), int64(len(raw)), origModel, reqThinkingBudget, isMessagesPath, nil
	}
	rewritten, merr := json.Marshal(doc)
	if merr != nil {
		return bytes.NewReader(raw), int64(len(raw)), origModel, reqThinkingBudget, isMessagesPath, nil
	}
	return bytes.NewReader(rewritten), int64(len(rewritten)), targetModel, reqThinkingBudget, isMessagesPath, nil
}

func messageText(m map[string]any) string {
	switch c := m["content"].(type) {
	case string:
		return c
	case []any:
		var sb strings.Builder
		for _, item := range c {
			bm, ok := item.(map[string]any)
			if !ok {
				continue
			}
			if bt, _ := bm["type"].(string); bt == "text" {
				if txt, _ := bm["text"].(string); txt != "" {
					sb.WriteString(txt)
					sb.WriteByte(' ')
				}
			}
		}
		return sb.String()
	default:
		return ""
	}
}

func assistantHasToolUse(m map[string]any) bool {
	blocks, ok := m["content"].([]any)
	if !ok {
		return false
	}
	for _, b := range blocks {
		bm, ok := b.(map[string]any)
		if !ok {
			continue
		}
		if bt, _ := bm["type"].(string); bt == "tool_use" {
			return true
		}
	}
	return false
}

func trailingAssistantTruncatedInPureThinking(doc map[string]any) bool {
	msgs, ok := doc["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return false
	}
	// Detect Claude Code's retry prompt after stripping unsigned thinking blocks.
	if last, ok := msgs[len(msgs)-1].(map[string]any); ok {
		if role, _ := last["role"].(string); role == "user" {
			if strings.Contains(strings.ToLower(messageText(last)), "output token limit hit") {
				for i := len(msgs) - 2; i >= 0; i-- {
					prev, ok := msgs[i].(map[string]any)
					if !ok {
						continue
					}
					if pr, _ := prev["role"].(string); pr == "assistant" {
						return !assistantHasToolUse(prev)
					}
				}
				return true
			}
		}
	}
	for i := len(msgs) - 1; i >= 0; i-- {
		m, ok := msgs[i].(map[string]any)
		if !ok {
			continue
		}
		role, _ := m["role"].(string)
		if role != "assistant" {
			continue
		}
		blocks, ok := m["content"].([]any)
		if !ok || len(blocks) == 0 {
			return false
		}
		hasThinking := false
		for _, b := range blocks {
			bm, ok := b.(map[string]any)
			if !ok {
				continue
			}
			bt, _ := bm["type"].(string)
			switch bt {
			case "thinking", "redacted_thinking":
				hasThinking = true
			case "tool_use":
				return false
			case "text":
				if txt, _ := bm["text"].(string); strings.TrimSpace(txt) != "" {
					return false
				}
			}
		}
		return hasThinking
	}
	return false
}

const maxThinkingObsLineBytes = 64 * 1024

// messagesThinkingObserver scans Anthropic /v1/messages SSE or JSON responses within bounded memory
// to detect pure-thinking max_tokens truncation and severe thinking.budget_tokens overruns.
type messagesThinkingObserver struct {
	mu              sync.Mutex
	buf             []byte
	lineOversized   bool
	sawToolUse      bool
	thinkingChars   int
	stopReason      string
	reasoningTokens int
	reqBudget       int
}

func newMessagesThinkingObserver(reqBudget int) *messagesThinkingObserver {
	return &messagesThinkingObserver{reqBudget: reqBudget}
}

func (o *messagesThinkingObserver) Write(p []byte) (int, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	total := len(p)
	for len(p) > 0 {
		nl := bytes.IndexByte(p, '\n')
		if nl < 0 {
			if !o.lineOversized {
				if len(o.buf)+len(p) <= maxThinkingObsLineBytes {
					o.buf = append(o.buf, p...)
				} else {
					o.lineOversized = true
					o.buf = o.buf[:0]
				}
			}
			break
		}
		chunk := p[:nl]
		if !o.lineOversized {
			if len(o.buf)+len(chunk) <= maxThinkingObsLineBytes {
				o.buf = append(o.buf, chunk...)
				o.processLineLocked(o.buf)
			}
		}
		o.buf = o.buf[:0]
		o.lineOversized = false
		p = p[nl+1:]
	}
	return total, nil
}

func (o *messagesThinkingObserver) processLineLocked(raw []byte) {
	line := bytes.TrimSpace(raw)
	if len(line) == 0 {
		return
	}
	if bytes.HasPrefix(line, []byte("data:")) {
		line = bytes.TrimSpace(line[5:])
		if len(line) == 0 || bytes.Equal(line, []byte("[DONE]")) {
			return
		}
	}
	if line[0] != '{' {
		return
	}
	var doc map[string]any
	if json.Unmarshal(line, &doc) != nil {
		return
	}
	o.inspectDocLocked(doc)
}

func (o *messagesThinkingObserver) inspectDocLocked(doc map[string]any) {
	if sr, _ := doc["stop_reason"].(string); sr != "" {
		o.stopReason = sr
	}
	if dl, ok := doc["delta"].(map[string]any); ok {
		if sr, _ := dl["stop_reason"].(string); sr != "" {
			o.stopReason = sr
		}
		if dt, _ := dl["type"].(string); dt == "thinking_delta" {
			if txt, _ := dl["thinking"].(string); txt != "" {
				o.thinkingChars += len(txt)
			}
		}
	}
	if cb, ok := doc["content_block"].(map[string]any); ok {
		if bt, _ := cb["type"].(string); bt == "tool_use" {
			o.sawToolUse = true
		}
	}
	if content, ok := doc["content"].([]any); ok {
		for _, item := range content {
			bm, ok := item.(map[string]any)
			if !ok {
				continue
			}
			bt, _ := bm["type"].(string)
			switch bt {
			case "tool_use":
				o.sawToolUse = true
			case "thinking":
				if txt, _ := bm["thinking"].(string); txt != "" {
					o.thinkingChars += len(txt)
				}
			}
		}
	}
	o.extractReasoningUsageLocked(doc)
	if msg, ok := doc["message"].(map[string]any); ok {
		o.extractReasoningUsageLocked(msg)
	}
}

func (o *messagesThinkingObserver) extractReasoningUsageLocked(doc map[string]any) {
	u, ok := doc["usage"].(map[string]any)
	if !ok {
		return
	}
	if oc, ok := u["opencode"].(map[string]any); ok {
		if toks, ok := oc["tokens"].(map[string]any); ok {
			if rv, ok := toks["reasoning"].(float64); ok && int(rv) > o.reasoningTokens {
				o.reasoningTokens = int(rv)
			}
		}
	}
	if rv, ok := u["reasoning_tokens"].(float64); ok && int(rv) > o.reasoningTokens {
		o.reasoningTokens = int(rv)
	}
}

func (o *messagesThinkingObserver) shouldTrip() (bool, string) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if !o.lineOversized && len(o.buf) > 0 {
		o.processLineLocked(o.buf)
		o.buf = o.buf[:0]
	}
	if o.stopReason == "max_tokens" && !o.sawToolUse {
		return true, "thinking_breaker=tripped (max_tokens without tool_use)"
	}
	if o.reqBudget > 0 {
		reasLim := max(8192, o.reqBudget*4)
		charLim := max(28000, o.reqBudget*16)
		if o.reasoningTokens >= reasLim || o.thinkingChars >= charLim {
			return true, fmt.Sprintf("thinking_breaker=tripped (budget=%d overrun reas=%d chars=%d)", o.reqBudget, o.reasoningTokens, o.thinkingChars)
		}
	} else if o.reasoningTokens >= 12000 || o.thinkingChars >= 40000 {
		return true, fmt.Sprintf("thinking_breaker=tripped (default overrun reas=%d chars=%d)", o.reasoningTokens, o.thinkingChars)
	}
	return false, ""
}

// sanitizeCrossModelHistory strips model-specific cryptographic reasoning/thinking signature
// blocks when switching models mid-session so heterogeneous endpoints never fail HTTP 400.
func sanitizeCrossModelHistory(doc map[string]any) {
	// 1. Anthropic /v1/messages & OpenAI /v1/chat/completions "messages" array.
	if msgs, ok := doc["messages"].([]any); ok {
		for _, item := range msgs {
			m, ok := item.(map[string]any)
			if !ok {
				continue
			}
			delete(m, "reasoning_content")
			blocks, ok := m["content"].([]any)
			if !ok {
				continue
			}
			var kept []any
			strippedThinking := false
			for _, b := range blocks {
				bm, ok := b.(map[string]any)
				if !ok {
					kept = append(kept, b)
					continue
				}
				bt, _ := bm["type"].(string)
				if bt == "thinking" || bt == "redacted_thinking" {
					strippedThinking = true
					continue
				}
				kept = append(kept, b)
			}
			if strippedThinking || len(blocks) == 0 {
				if len(kept) == 0 {
					kept = []any{map[string]any{"type": "text", "text": "(prior reasoning omitted)"}}
				}
				m["content"] = kept
			}
		}
	}
	// 2. OpenAI /v1/responses "input" array (drop encrypted reasoning items from another model).
	if inp, ok := doc["input"].([]any); ok {
		var kept []any
		changed := false
		for _, item := range inp {
			im, ok := item.(map[string]any)
			if !ok {
				kept = append(kept, item)
				continue
			}
			it, _ := im["type"].(string)
			if it == "reasoning" {
				changed = true
				continue
			}
			kept = append(kept, item)
		}
		if changed {
			doc["input"] = kept
		}
	}
}
