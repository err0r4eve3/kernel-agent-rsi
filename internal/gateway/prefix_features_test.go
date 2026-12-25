package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

func TestCacheSaltStructuralTagStripAndWarmPrefix(t *testing.T) {
	var mu sync.Mutex
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()
		if _, ok := body["cache_salt"]; ok {
			http.Error(w, `{"error":"unknown parameter cache_salt"}`, http.StatusBadRequest)
			return
		}
		if _, ok := body["structured_outputs"]; ok {
			http.Error(w, `{"error":"unsupported parameter structured_outputs"}`, http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":1}}`))
	}))
	defer srv.Close()

	cl := NewLLMClient(map[string]RoleProfile{
		"worker": {
			Name:          "worker",
			BaseURL:       srv.URL,
			Model:         "m",
			AllowNoAPIKey: true,
			CacheSalt:     "op-salt-1",
			Stream:        true,
		},
	})
	resp, err := cl.Chat(context.Background(), ChatRequest{
		Role:          "worker",
		Messages:      []Message{{Role: "user", Content: "hi"}},
		StructuralTag: map[string]any{"type": "structural_tag"},
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if resp.Content != "ok" {
		t.Fatalf("unexpected content: %q", resp.Content)
	}
	if !cl.Caps.IsUnsupported(srv.URL, "m", "cache_salt") || !cl.Caps.IsUnsupported(srv.URL, "m", "structured_outputs") {
		t.Fatalf("expected cache_salt and structured_outputs cached as unsupported")
	}

	mu.Lock()
	bodies = nil
	mu.Unlock()
	if err := cl.warmPrefix(context.Background(), "worker", []Message{{Role: "system", Content: "static"}}, nil); err != nil {
		t.Fatalf("warmPrefix failed: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(bodies) != 1 {
		t.Fatalf("expected 1 warmPrefix call, got %d", len(bodies))
	}
	if mt, _ := bodies[0]["max_tokens"].(float64); mt != 1 {
		t.Fatalf("expected max_tokens=1, got %#v", bodies[0]["max_tokens"])
	}
	if st, ok := bodies[0]["stream"].(bool); ok && st {
		t.Fatalf("expected stream=false on warmPrefix, got true")
	}
	if _, ok := bodies[0]["cache_salt"]; ok {
		t.Fatalf("expected cached-unsupported cache_salt omitted")
	}
}
