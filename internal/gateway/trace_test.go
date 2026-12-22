package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTraceKeepsUnusableRepliesAndErrorsWithoutSecrets(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		if calls == 1 {
			_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"length","message":{"content":"{\"edits\":[{"}}]}`))
			return
		}
		http.Error(w, `{"error":"bad input"}`, http.StatusUnprocessableEntity)
	}))
	defer srv.Close()
	t.Setenv("KARSI_TRACE_TEST_KEY", "trace-test-credential")
	path := filepath.Join(t.TempDir(), "llm-trace.jsonl")
	client := NewLLMClient(map[string]RoleProfile{"propose": {
		BaseURL: srv.URL, Model: "m", APIKeyEnv: "KARSI_TRACE_TEST_KEY",
		ExtraHeaders: map[string]string{"x-private": "header-value"},
	}})
	client.TracePath = path
	req := ChatRequest{Role: "propose", Messages: []Message{{Role: "user", Content: "PROMPT-MARK"}}}
	if _, err := client.Chat(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if _, err := client.Chat(context.Background(), req); err == nil {
		t.Fatal("expected the second call to fail")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if s := string(raw); strings.Contains(s, "trace-test-credential") || strings.Contains(s, "header-value") {
		t.Fatalf("trace leaked a key or header: %s", s)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 2 {
		t.Fatalf("want 2 trace lines, got %d", len(lines))
	}
	var ok, bad TraceRecord
	_ = json.Unmarshal([]byte(lines[0]), &ok)
	_ = json.Unmarshal([]byte(lines[1]), &bad)
	if ok.Content != `{"edits":[{` || ok.FinishReason != "length" || !strings.Contains(string(ok.Request), "PROMPT-MARK") {
		t.Fatalf("truncated reply not kept: %+v", ok)
	}
	if bad.Status != http.StatusUnprocessableEntity || bad.Error == "" {
		t.Fatalf("failed call not kept: %+v", bad)
	}
}
