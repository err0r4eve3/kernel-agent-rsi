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
	"time"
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
	p := RouteStatePath(campaignDir)
	if p == "" {
		return nil
	}
	if st.Schema == "" {
		st.Schema = "karsi-route-state/v1"
	}
	if st.UpdatedAt == "" {
		st.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	}
	if err := os.MkdirAll(campaignDir, 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	tmpFile, err := os.CreateTemp(campaignDir, ".route-state-*.tmp")
	if err != nil {
		return err
	}
	tmp := tmpFile.Name()
	if _, err := tmpFile.Write(append(b, '\n')); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	_ = os.Chmod(tmp, 0o644)
	if err := os.Rename(tmp, p); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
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

func (g *Gateway) applyModelSwitch(r *http.Request) (body io.Reader, contentLen int64, routedModel string, err error) {
	if r.Method != http.MethodPost || r.Body == nil || !isLLMGenerationPath(r.URL.Path) {
		return r.Body, -1, "", nil
	}
	ms := g.cfg.ModelSwitch
	hasSwitch := strings.TrimSpace(ms.StrongModel) != "" || strings.TrimSpace(ms.FastModel) != ""
	isMessagesPath := strings.HasSuffix(strings.ToLower(strings.TrimRight(r.URL.Path, "/")), "/messages")
	if !hasSwitch && !isMessagesPath {
		return r.Body, -1, "", nil
	}
	raw, rerr := io.ReadAll(io.LimitReader(r.Body, maxModelSwitchBodyLen+1))
	_ = r.Body.Close()
	if rerr != nil {
		return bytes.NewReader(raw), int64(len(raw)), "", nil
	}
	if len(raw) > maxModelSwitchBodyLen {
		return nil, -1, "", fmt.Errorf("request body exceeds %d byte model-switch limit", maxModelSwitchBodyLen)
	}
	var doc map[string]any
	if json.Unmarshal(raw, &doc) != nil {
		return bytes.NewReader(raw), int64(len(raw)), "", nil
	}
	origModel, _ := doc["model"].(string)
	if strings.TrimSpace(origModel) == "" {
		return bytes.NewReader(raw), int64(len(raw)), "", nil
	}
	wasTruncatedPureThinking := isMessagesPath && trailingAssistantTruncatedInPureThinking(doc)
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
	// Runaway thinking truncation breaker (Anthropic /v1/messages): if the immediately preceding
	// assistant message exhausted max_tokens purely inside a thinking block without emitting any
	// text or tool_use block (common on DeepSeek Anthropic endpoints that ignore thinking.budget_tokens),
	// force thinking={"type":"disabled"} for this follow-up turn so the model immediately emits its edit/tool call.
	if wasTruncatedPureThinking {
		doc["thinking"] = map[string]any{"type": "disabled"}
		changed = true
	}
	if !changed {
		return bytes.NewReader(raw), int64(len(raw)), origModel, nil
	}
	rewritten, merr := json.Marshal(doc)
	if merr != nil {
		return bytes.NewReader(raw), int64(len(raw)), origModel, nil
	}
	return bytes.NewReader(rewritten), int64(len(rewritten)), targetModel, nil
}

func trailingAssistantTruncatedInPureThinking(doc map[string]any) bool {
	msgs, ok := doc["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return false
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
			if strippedThinking {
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
