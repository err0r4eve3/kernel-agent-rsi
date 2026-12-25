package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestHardQuota429FailsFastWithoutRetry(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.Header().Set("Retry-After", "60")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"insufficient_quota: billing_hard_limit_reached"}}`))
	}))
	defer srv.Close()

	cl := NewLLMClient(map[string]RoleProfile{
		"worker": {
			Name:          "worker",
			BaseURL:       srv.URL,
			Model:         "test-model",
			AllowNoAPIKey: true,
			MaxRetries:    3,
			Stream:        false,
		},
	})
	cl.sleep = func(_ context.Context, _ time.Duration) error {
		t.Fatalf("hard quota 429 must never sleep/retry")
		return nil
	}
	_, err := cl.Chat(context.Background(), ChatRequest{
		Role:     "worker",
		Messages: []Message{{Role: "user", Content: "hi"}},
	})
	if err == nil || !strings.Contains(err.Error(), "hard_quota_exhausted") {
		t.Fatalf("expected hard_quota_exhausted error, got %v", err)
	}
	if hits.Load() != 1 {
		t.Fatalf("expected exactly 1 HTTP attempt on hard quota 429, got %d", hits.Load())
	}
}

func TestMalformedToolJSONTriggersSingleToolFreeRepair(t *testing.T) {
	var hits atomic.Int32
	var sawToolFree atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := hits.Add(1)
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if n == 1 {
			if body["tools"] == nil {
				t.Errorf("first request expected tools present")
			}
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"invalid_function_arguments: function.arguments is not valid JSON"}}`))
			return
		}
		if body["tools"] != nil || body["tool_choice"] != nil {
			t.Errorf("repair request must be tool-free, got tools=%v tool_choice=%v", body["tools"], body["tool_choice"])
		}
		sawToolFree.Store(true)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{
					"finish_reason": "stop",
					"message": map[string]any{
						"role":    "assistant",
						"content": "METHOD tile-k64\nHYPOTHESIS increase K tile from 32 to 64\n<<<<<<< SEARCH\nconstexpr int TILE_K = 32;\n=======\nconstexpr int TILE_K = 64;\n>>>>>>> REPLACE\n",
					},
				},
			},
			"usage": map[string]any{"prompt_tokens": 50, "completion_tokens": 30},
		})
	}))
	defer srv.Close()

	cl := NewLLMClient(map[string]RoleProfile{
		"worker": {
			Name:          "worker",
			BaseURL:       srv.URL,
			Model:         "test-model",
			AllowNoAPIKey: true,
			Stream:        false,
		},
	})
	parentSrc := "__global__ void k() {\n  constexpr int TILE_K = 32;\n}\n"
	resp, err := cl.Chat(context.Background(), ChatRequest{
		Role:     "worker",
		Messages: []Message{{Role: "user", Content: "optimize tile"}},
		Tools: []map[string]any{
			{"type": "function", "function": map[string]any{"name": "submit_candidate"}},
		},
		ResponseSchema:         map[string]any{"type": "object"},
		ToolFreeFallbackSource: parentSrc,
	})
	if err != nil {
		t.Fatalf("Chat repair failed: %v", err)
	}
	if cl.Caps.IsUnsupported(srv.URL, "test-model", "response_format_schema") {
		t.Fatalf("malformed tool JSON must not poison CapabilityCache with response_format_schema")
	}
	if !sawToolFree.Load() || hits.Load() != 2 {
		t.Fatalf("expected 2 requests with tool-free retry, got hits=%d sawToolFree=%v", hits.Load(), sawToolFree.Load())
	}
	if !resp.ToolJSONRepaired || resp.RepairedMethod != "tile-k64" || !strings.Contains(resp.RepairedSource, "TILE_K = 64;") {
		t.Fatalf("unexpected repaired response: %+v", resp)
	}
}
