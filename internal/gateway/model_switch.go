package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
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

// thinkingOffReason says why this request must run without thinking, or returns "".
func (g *Gateway) thinkingOffReason(doc map[string]any) string {
	if g.recoverNextThinkingTurn.CompareAndSwap(true, false) || trailingAssistantTruncatedInPureThinking(doc) {
		return "thinking_off=recovery"
	}
	if g.tail.reached(time.Now()) {
		return "thinking_off=wall_tail"
	}
	return ""
}

// thinkingOff says that a request was changed to run without thinking.
type thinkingOff struct {
	reason   string // empty when the request was not changed for this
	original []byte // the request with its own thinking settings, for an upstream that rejects the change
}

func (g *Gateway) applyModelSwitch(r *http.Request) (bodyBytes []byte, body io.Reader, contentLen int64, routedModel string, isMessagesPath bool, thinkingOff thinkingOff, err error) {
	if r.Method != http.MethodPost || r.Body == nil || !isLLMGenerationPath(r.URL.Path) {
		return nil, r.Body, -1, "", false, thinkingOff, nil
	}
	ms := g.cfg.ModelSwitch
	hasSwitch := strings.TrimSpace(ms.StrongModel) != "" || strings.TrimSpace(ms.FastModel) != ""
	isMessagesPath = strings.HasSuffix(strings.ToLower(strings.TrimRight(r.URL.Path, "/")), "/messages")
	if !hasSwitch && !isMessagesPath {
		return nil, r.Body, -1, "", false, thinkingOff, nil
	}
	raw, rerr := io.ReadAll(io.LimitReader(r.Body, maxModelSwitchBodyLen+1))
	_ = r.Body.Close()
	if rerr != nil {
		return raw, bytes.NewReader(raw), int64(len(raw)), "", isMessagesPath, thinkingOff, nil
	}
	if len(raw) > maxModelSwitchBodyLen {
		return nil, nil, -1, "", isMessagesPath, thinkingOff, fmt.Errorf("request body exceeds %d byte model-switch limit", maxModelSwitchBodyLen)
	}
	var doc map[string]any
	if json.Unmarshal(raw, &doc) != nil {
		return raw, bytes.NewReader(raw), int64(len(raw)), "", isMessagesPath, thinkingOff, nil
	}
	origModel, _ := doc["model"].(string)
	if strings.TrimSpace(origModel) == "" {
		return raw, bytes.NewReader(raw), int64(len(raw)), "", isMessagesPath, thinkingOff, nil
	}
	off := ""
	if isMessagesPath {
		off = g.thinkingOffReason(doc)
	}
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
	// Single-turn pure-thinking truncation recovery (Anthropic /v1/messages):
	// when the immediately preceding turn hit max_tokens without emitting tool_use
	// (or Claude Code sent its stripped "Output token limit hit" continuation prompt),
	// force thinking={"type":"disabled"} for THIS recovery request only and scrub prior
	// thinking blocks so the model flushes the tool call immediately; subsequent turns
	// keep reasoning enabled. Requests close to the campaign deadline take the same path.
	if off != "" {
		thinkingOff.reason, thinkingOff.original = off, raw
		if changed {
			if switched, merr := json.Marshal(doc); merr == nil {
				thinkingOff.original = switched
			}
		}
		doc["thinking"] = map[string]any{"type": "disabled"}
		dropClearThinkingEdits(doc)
		sanitizeCrossModelHistory(doc)
		changed = true
	}
	if !changed {
		return raw, bytes.NewReader(raw), int64(len(raw)), origModel, isMessagesPath, thinkingOff, nil
	}
	rewritten, merr := json.Marshal(doc)
	if merr != nil {
		return raw, bytes.NewReader(raw), int64(len(raw)), origModel, isMessagesPath, thinkingOff, nil
	}
	return rewritten, bytes.NewReader(rewritten), int64(len(rewritten)), targetModel, isMessagesPath, thinkingOff, nil
}

// dropClearThinkingEdits removes the context edits that the Messages API accepts only while thinking is on.
func dropClearThinkingEdits(doc map[string]any) {
	cm, _ := doc["context_management"].(map[string]any)
	edits, ok := cm["edits"].([]any)
	if !ok {
		return
	}
	edits = slices.DeleteFunc(edits, func(e any) bool {
		m, _ := e.(map[string]any)
		kind, _ := m["type"].(string)
		return strings.HasPrefix(kind, "clear_thinking")
	})
	if cm["edits"] = edits; len(edits) == 0 {
		delete(doc, "context_management")
	}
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
