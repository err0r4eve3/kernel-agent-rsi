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
