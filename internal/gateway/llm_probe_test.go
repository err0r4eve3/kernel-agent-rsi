package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestLLMClientTransientRetryAndUsageAccumulation(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		if n == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":"busy"}`))
			return
		}
		if n == 2 {
			// Simulate length starvation with thinking enabled.
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{{"finish_reason": "length", "message": map[string]any{"content": "", "reasoning_content": "thinking..."}}},
				"usage":   map[string]any{"prompt_tokens": 100, "cached_tokens": 40, "completion_tokens": 50},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"finish_reason": "stop", "message": map[string]any{"content": "ok"}}},
			"usage":   map[string]any{"prompt_tokens": 100, "cached_tokens": 80, "completion_tokens": 10},
		})
	}))
	defer srv.Close()

	client := NewLLMClient(map[string]RoleProfile{
		"strong": {
			Name:            "strong",
			BaseURL:         srv.URL,
			Model:           "glm-5.3",
			AllowNoAPIKey:   true,
			ThinkingDialect: DialectVLLMKwargs,
			ThinkingMode:    ThinkingHigh,
			MaxRetries:      2,
		},
	})
	resp, err := client.Chat(context.Background(), ChatRequest{
		Role:              "strong",
		Messages:          []Message{{Role: "user", Content: "hi"}},
		FallbackMaxTokens: 2048,
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if !resp.RetriedMediumThinking || strings.TrimSpace(resp.Content) != "ok" {
		t.Fatalf("unexpected response: %+v", resp)
	}
	if resp.Usage.PromptTokens != 200 || resp.Usage.CachedTokens != 120 || resp.Usage.CompletionTokens != 60 {
		t.Fatalf("expected accumulated usage 200/120/60, got %+v", resp.Usage)
	}

}
