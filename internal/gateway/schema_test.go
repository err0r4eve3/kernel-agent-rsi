package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestConstrainedDecodingCascade(t *testing.T) {
	proposalSchema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"hypothesis": map[string]any{"type": "string"}},
	}
	// 1. Server accepts json_schema directly.
	srv1 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		rf, ok := body["response_format"].(map[string]any)
		if !ok || rf["type"] != "json_schema" {
			http.Error(w, "expected json_schema", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{\"hypothesis\":\"ok\"}"}}]}`))
	}))
	defer srv1.Close()

	c1 := NewLLMClient(map[string]RoleProfile{
		"p": {BaseURL: srv1.URL, Model: "m1", AllowNoAPIKey: true, ResponseSchema: proposalSchema, GuidedJSON: true},
	})
	resp1, err := c1.Chat(context.Background(), ChatRequest{Role: "p", Messages: []Message{{Role: "user", Content: "hi"}}})
	if err != nil {
		t.Fatalf("case 1 failed: %v", err)
	}
	if resp1.ConstrainedMode != "json_schema" {
		t.Fatalf("case 1 mode=%q want=json_schema", resp1.ConstrainedMode)
	}

	// 2. Server rejects json_schema with 400 -> strips to guided_json -> second call skips json_schema directly.
	var calls2 atomic.Int32
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls2.Add(1)
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if rf, ok := body["response_format"].(map[string]any); ok && rf["type"] == "json_schema" {
			http.Error(w, `{"error":"json_schema unsupported"}`, http.StatusBadRequest)
			return
		}
		if _, ok := body["guided_json"]; !ok {
			http.Error(w, `{"error":"expected guided_json"}`, http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{\"hypothesis\":\"guided\"}"}}]}`))
	}))
	defer srv2.Close()

	c2 := NewLLMClient(map[string]RoleProfile{
		"p": {BaseURL: srv2.URL, Model: "m2", AllowNoAPIKey: true, ResponseSchema: proposalSchema, GuidedJSON: true},
	})
	resp2a, err := c2.Chat(context.Background(), ChatRequest{Role: "p", Messages: []Message{{Role: "user", Content: "hi"}}})
	if err != nil {
		t.Fatalf("case 2a failed: %v", err)
	}
	if resp2a.ConstrainedMode != "guided_json" {
		t.Fatalf("case 2a mode=%q want=guided_json", resp2a.ConstrainedMode)
	}
	if calls2.Load() != 2 {
		t.Fatalf("case 2a expected 2 HTTP calls (1x 400 + 1x retry), got %d", calls2.Load())
	}
	resp2b, err := c2.Chat(context.Background(), ChatRequest{Role: "p", Messages: []Message{{Role: "user", Content: "hi2"}}})
	if err != nil {
		t.Fatalf("case 2b failed: %v", err)
	}
	if resp2b.ConstrainedMode != "guided_json" || calls2.Load() != 3 {
		t.Fatalf("case 2b expected cached skip (total 3 calls), got mode=%q calls=%d", resp2b.ConstrainedMode, calls2.Load())
	}

	// 3. Server rejects json_schema and guided_json -> falls back to json_object.
	srv3 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if rf, ok := body["response_format"].(map[string]any); ok && rf["type"] == "json_schema" {
			http.Error(w, `{"error":"json_schema unsupported"}`, http.StatusBadRequest)
			return
		}
		if _, ok := body["guided_json"]; ok {
			http.Error(w, `{"error":"unknown field guided_json"}`, http.StatusBadRequest)
			return
		}
		if rf, ok := body["response_format"].(map[string]any); !ok || rf["type"] != "json_object" {
			http.Error(w, `{"error":"expected json_object"}`, http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"{\"hypothesis\":\"obj\"}"}}]}`))
	}))
	defer srv3.Close()

	c3 := NewLLMClient(map[string]RoleProfile{
		"p": {BaseURL: srv3.URL, Model: "m3", AllowNoAPIKey: true, ResponseSchema: proposalSchema, GuidedJSON: true, ResponseFormatJSON: true},
	})
	resp3, err := c3.Chat(context.Background(), ChatRequest{Role: "p", Messages: []Message{{Role: "user", Content: "hi"}}})
	if err != nil {
		t.Fatalf("case 3 failed: %v", err)
	}
	if resp3.ConstrainedMode != "json_object" {
		t.Fatalf("case 3 mode=%q want=json_object", resp3.ConstrainedMode)
	}
}
