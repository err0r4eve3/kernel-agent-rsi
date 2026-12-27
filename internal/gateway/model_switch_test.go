package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestGatewayStateDrivenModelSwitchAndThinkingHygiene(t *testing.T) {
	var mu sync.Mutex
	var lastDoc map[string]any
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		lastDoc = nil
		_ = json.Unmarshal(raw, &lastDoc)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_1","content":[{"type":"text","text":"ok"}]}`))
	}))
	defer up.Close()

	campDir := t.TempDir()
	stateFile := RouteStatePath(campDir)

	auditPath := filepath.Join(t.TempDir(), "audit.jsonl")
	gw, err := Start(Config{
		AuditLogPath: auditPath,
		Rules: []EgressRule{{
			Hostnames: []string{"llm.internal.example"},
			Upstream:  up.URL,
			AllowHTTP: true,
			ReplaceHeaders: []HeaderInjection{{
				Header:      "x-api-key",
				SecretValue: "real-test-secret",
			}},
		}},
		DefaultUpstream: up.URL,
		ModelSwitch: ModelSwitchConfig{
			StrongModel:    "glm-5.3-strong",
			FastModel:      "deepseek-v4.1-flash",
			RouteStatePath: stateFile,
		},
	})
	if err != nil {
		t.Fatalf("gateway.Start: %v", err)
	}
	defer gw.Close()

	send := func(path string, payload map[string]any) map[string]any {
		t.Helper()
		b, _ := json.Marshal(payload)
		req, err := http.NewRequest(http.MethodPost, gw.URL()+path, bytes.NewReader(b))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Karsi-Logical-Host", "llm.internal.example")
		req.Header.Set("x-api-key", gw.PlaceholderToken())
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST %s: %v", path, err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			raw, _ := io.ReadAll(resp.Body)
			t.Fatalf("status=%d body=%s", resp.StatusCode, raw)
		}
		mu.Lock()
		defer mu.Unlock()
		return lastDoc
	}

	// 1. Default / explore phase keeps StrongModel.
	if err := WriteRouteState(campDir, RouteState{
		Campaign:        "c1",
		Phase:           "explore",
		RecommendedTier: "strong",
	}); err != nil {
		t.Fatal(err)
	}
	got1 := send("/v1/messages", map[string]any{
		"model": "glm-5.3-strong",
		"messages": []any{
			map[string]any{"role": "user", "content": "plan kernel"},
		},
	})
	if got1["model"] != "glm-5.3-strong" {
		t.Fatalf("expected strong model in explore phase, got %v", got1["model"])
	}

	// 2. routine_repair switches to FastModel AND strips foreign thinking signature blocks.
	if err := WriteRouteState(campDir, RouteState{
		Campaign:               "c1",
		Phase:                  "routine_repair",
		RecommendedTier:        "fast",
		ConsecutiveRepairFails: 1,
	}); err != nil {
		t.Fatal(err)
	}
	got2 := send("/v1/messages", map[string]any{
		"model": "glm-5.3-strong",
		"messages": []any{
			map[string]any{"role": "user", "content": "fix syntax"},
			map[string]any{
				"role":              "assistant",
				"reasoning_content": "internal chain",
				"content": []any{
					map[string]any{"type": "thinking", "thinking": "secret", "signature": "sig_opus_123"},
					map[string]any{"type": "tool_use", "id": "tu_1", "name": "campaign_submit", "input": map[string]any{}},
				},
			},
		},
	})
	if got2["model"] != "deepseek-v4.1-flash" {
		t.Fatalf("expected fast model in routine_repair, got %v", got2["model"])
	}
	msgs := got2["messages"].([]any)
	asst := msgs[1].(map[string]any)
	if _, hasRC := asst["reasoning_content"]; hasRC {
		t.Fatalf("expected reasoning_content stripped on cross-model switch")
	}
	content := asst["content"].([]any)
	if len(content) != 1 || content[0].(map[string]any)["type"] != "tool_use" {
		t.Fatalf("expected foreign thinking block stripped while keeping tool_use, got %+v", content)
	}

	// 3. Responses API reasoning items stripped on switch, and plateau_escape returns to StrongModel.
	gotResp := send("/v1/responses", map[string]any{
		"model": "glm-5.3-strong",
		"input": []any{
			map[string]any{"type": "reasoning", "encrypted_content": "enc_blob"},
			map[string]any{"type": "message", "role": "user", "content": "continue"},
		},
	})
	if gotResp["model"] != "deepseek-v4.1-flash" || len(gotResp["input"].([]any)) != 1 {
		t.Fatalf("expected /v1/responses switched and reasoning stripped, got %+v", gotResp)
	}

	if err := WriteRouteState(campDir, RouteState{
		Campaign:        "c1",
		Phase:           "plateau_escape",
		RecommendedTier: "strong",
		TrailingBarren:  3,
	}); err != nil {
		t.Fatal(err)
	}
	got3 := send("/v1/chat/completions", map[string]any{
		"model": "deepseek-v4.1-flash",
		"messages": []any{
			map[string]any{"role": "user", "content": "redesign residency"},
		},
	})
	if got3["model"] != "glm-5.3-strong" {
		t.Fatalf("expected return to strong model on plateau_escape, got %v", got3["model"])
	}

	// 4. Runaway pure-thinking truncation breaker disables thinking on the immediate recovery turn,
	// then restores normal thinking once an assistant message emits a tool_use or non-empty text.
	gotBreaker := send("/v1/messages", map[string]any{
		"model":    "deepseek-v4.1-flash",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{
			map[string]any{"role": "user", "content": "optimize dsa"},
			map[string]any{
				"role": "assistant",
				"content": []any{
					map[string]any{"type": "thinking", "thinking": "16384 tokens of endless math..."},
				},
			},
			map[string]any{"role": "user", "content": "continue"},
		},
	})
	thMap, _ := gotBreaker["thinking"].(map[string]any)
	if thMap["type"] != "disabled" {
		t.Fatalf("expected runaway pure-thinking assistant turn to trip thinking=disabled breaker, got %+v", gotBreaker["thinking"])
	}

	// 5. Standard SDK requests without X-Karsi-Logical-Host succeed against a single-rule local IP DefaultUpstream.
	reqNoHdr, err := http.NewRequest(http.MethodPost, gw.URL()+"/v1/messages", strings.NewReader(`{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	reqNoHdr.Header.Set("Content-Type", "application/json")
	reqNoHdr.Header.Set("x-api-key", gw.PlaceholderToken())
	respNoHdr, err := http.DefaultClient.Do(reqNoHdr)
	if err != nil {
		t.Fatal(err)
	}
	defer respNoHdr.Body.Close()
	if respNoHdr.StatusCode != http.StatusOK {
		t.Fatalf("no-header SDK request against local IP upstream returned %d (want 200)", respNoHdr.StatusCode)
	}

	// The gateway writes an event after it has passed the answer on; Close waits for that.
	if err := gw.Close(); err != nil {
		t.Fatal(err)
	}
	evs, err := ReadAuditLog(auditPath)
	if err != nil {
		t.Fatal(err)
	}
	foundFastAudit := false
	for _, ev := range evs {
		if strings.Contains(ev.RoutedModel, "deepseek-v4.1-flash") {
			foundFastAudit = true
		}
	}
	if !foundFastAudit {
		t.Fatalf("expected audit events to record routed_model, got %+v", evs)
	}
}

func TestGatewayThinkingBreakerStrippedResumeSSEAndStickyRouteState(t *testing.T) {
	var mu sync.Mutex
	var lastDoc map[string]any
	var nextSSE string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		lastDoc = nil
		_ = json.Unmarshal(raw, &lastDoc)
		body := nextSSE
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(body))
	}))
	defer up.Close()

	newGW := func(stateFile, auditPath string) *Gateway {
		t.Helper()
		gw, err := Start(Config{
			AuditLogPath: auditPath,
			Rules: []EgressRule{{
				Hostnames: []string{"llm.internal.example"},
				Upstream:  up.URL,
				AllowHTTP: true,
			}},
			DefaultUpstream: up.URL,
			CampaignID:      "c-breaker",
			ModelSwitch: ModelSwitchConfig{
				RouteStatePath: stateFile,
			},
		})
		if err != nil {
			t.Fatalf("gateway.Start: %v", err)
		}
		return gw
	}
	post := func(gw *Gateway, payload map[string]any, sse string) map[string]any {
		t.Helper()
		mu.Lock()
		nextSSE = sse
		mu.Unlock()
		b, _ := json.Marshal(payload)
		req, err := http.NewRequest(http.MethodPost, gw.URL()+"/v1/messages", bytes.NewReader(b))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status=%d", resp.StatusCode)
		}
		mu.Lock()
		defer mu.Unlock()
		return lastDoc
	}

	okSSE := "data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"tool_use\",\"name\":\"campaign_submit\"}}\n\n" +
		"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n"

	// 1. Claude Code unsigned-thinking stripped retry ("Output token limit hit") trips disabled + repairs empty assistant content.
	dir1 := t.TempDir()
	sf1 := RouteStatePath(dir1)
	gw1 := newGW(sf1, filepath.Join(dir1, "audit.jsonl"))
	got1 := post(gw1, map[string]any{
		"model":    "glm-5.3",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{
			map[string]any{"role": "user", "content": "optimize dsa"},
			map[string]any{"role": "assistant", "content": []any{}},
			map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "text", "text": "Output token limit hit. Resume directly — no apology."},
			}},
		},
	}, okSSE)
	if th, _ := got1["thinking"].(map[string]any); th["type"] != "disabled" {
		t.Fatalf("case1: expected thinking=disabled on stripped resume retry, got %+v", got1["thinking"])
	}
	asst := got1["messages"].([]any)[1].(map[string]any)
	if len(asst["content"].([]any)) == 0 {
		t.Fatalf("case1: expected empty assistant content repaired, got %+v", asst)
	}
	// Sticky flag must NOT be persisted into route_state.json; subsequent turns keep reasoning enabled.
	if err := WriteRouteStateFile(sf1, RouteState{Campaign: "c-breaker", Phase: "routine_repair"}); err != nil {
		t.Fatal(err)
	}
	if rs, ok := ReadRouteState(sf1); !ok || rs.DisableThinking {
		t.Fatalf("case1: expected DisableThinking to remain false (non-sticky), got %+v (ok=%v)", rs, ok)
	}
	got1Follow := post(gw1, map[string]any{
		"model":    "glm-5.3",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{
			map[string]any{"role": "user", "content": "continue normally"},
		},
	}, okSSE)
	_ = gw1.Close()
	if th, _ := got1Follow["thinking"].(map[string]any); th["type"] != "enabled" {
		t.Fatalf("case1b: expected thinking=enabled restored on follow-up turn, got %+v", got1Follow["thinking"])
	}

	// 2. SSE stop_reason=max_tokens without tool_use disables thinking for ONE immediate recovery turn,
	// then restores reasoning on the very next turn (and does not poison new Gateway sessions).
	dir2 := t.TempDir()
	sf2 := RouteStatePath(dir2)
	audit2 := filepath.Join(dir2, "audit.jsonl")
	gw2a := newGW(sf2, audit2)
	truncSSE := "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"looping\"}}\n\n" +
		"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}\n\n"
	_ = post(gw2a, map[string]any{
		"model":    "glm-5.3",
		"messages": []any{map[string]any{"role": "user", "content": "start"}},
	}, truncSSE)
	// Immediate recovery turn on same gateway disables thinking once.
	got2Next := post(gw2a, map[string]any{
		"model":    "glm-5.3",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{map[string]any{"role": "user", "content": "next"}},
	}, okSSE)
	if th, _ := got2Next["thinking"].(map[string]any); th["type"] != "disabled" {
		t.Fatalf("case2a: expected thinking=disabled on single recovery turn, got %+v", got2Next["thinking"])
	}
	// Follow-up turn on same gateway automatically restores reasoning.
	got2Restored := post(gw2a, map[string]any{
		"model":    "glm-5.3",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{map[string]any{"role": "user", "content": "after recovery"}},
	}, okSSE)
	_ = gw2a.Close()
	if th, _ := got2Restored["thinking"].(map[string]any); th["type"] != "enabled" {
		t.Fatalf("case2b: expected thinking=enabled restored after recovery turn, got %+v", got2Restored["thinking"])
	}
	// New gateway instance sharing route_state.json must start with reasoning enabled.
	gw2b := newGW(sf2, audit2)
	got2Reload := post(gw2b, map[string]any{
		"model":    "glm-5.3",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{map[string]any{"role": "user", "content": "session 2"}},
	}, okSSE)
	_ = gw2b.Close()
	if th, _ := got2Reload["thinking"].(map[string]any); th["type"] != "enabled" {
		t.Fatalf("case2c: expected thinking=enabled in new session, got %+v", got2Reload["thinking"])
	}
	evs2, err := ReadAuditLog(audit2)
	if err != nil {
		t.Fatal(err)
	}
	if len(evs2) == 0 || !strings.Contains(evs2[0].Reason, "thinking_recovery=next_turn_only") {
		t.Fatalf("case2: expected audit event reason to record thinking_recovery=next_turn_only, got %+v", evs2)
	}

	// 3. Large reasoning response (>28KB) that DOES emit tool_use is healthy synthesis and MUST NOT disable thinking.
	dir3 := t.TempDir()
	sf3 := RouteStatePath(dir3)
	gw3 := newGW(sf3, filepath.Join(dir3, "audit.jsonl"))
	bigThink := strings.Repeat("a", 30000)
	overrunSSE := "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"" + bigThink + "\"}}\n\n" + okSSE
	_ = post(gw3, map[string]any{
		"model":    "glm-5.3",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{map[string]any{"role": "user", "content": "turn 1"}},
	}, overrunSSE)
	got3Next := post(gw3, map[string]any{
		"model":    "glm-5.3",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{map[string]any{"role": "user", "content": "turn 2"}},
	}, okSSE)
	_ = gw3.Close()
	if th, _ := got3Next["thinking"].(map[string]any); th["type"] != "enabled" {
		t.Fatalf("case3: expected thinking=enabled after healthy tool_use response with >28KB reasoning, got %+v", got3Next["thinking"])
	}

	// 4. Default (no explicit thinking field) large reasoning (14k tokens) that emits tool_use MUST NOT disable thinking.
	dir4 := t.TempDir()
	sf4 := RouteStatePath(dir4)
	gw4 := newGW(sf4, filepath.Join(dir4, "audit.jsonl"))
	defaultOverrunSSE := "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"opencode\":{\"tokens\":{\"reasoning\":14000}}}}\n\n" + okSSE
	_ = post(gw4, map[string]any{
		"model":    "glm-5.3",
		"messages": []any{map[string]any{"role": "user", "content": "turn 1"}},
	}, defaultOverrunSSE)
	got4Next := post(gw4, map[string]any{
		"model":    "glm-5.3",
		"thinking": map[string]any{"type": "enabled", "budget_tokens": 1536},
		"messages": []any{map[string]any{"role": "user", "content": "turn 2"}},
	}, okSSE)
	_ = gw4.Close()
	if th, _ := got4Next["thinking"].(map[string]any); th["type"] != "enabled" {
		t.Fatalf("case4: expected thinking=enabled after healthy tool_use with 14k reasoning tokens, got %+v", got4Next["thinking"])
	}
}
