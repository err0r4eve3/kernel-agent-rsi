package gateway

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os/exec"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestHTTP400AutoStripAndCapabilityCache(t *testing.T) {
	var seenBodies []map[string]any
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		seenBodies = append(seenBodies, body)
		mu.Unlock()
		if _, ok := body["stream_options"]; ok {
			http.Error(w, `{"error":"unsupported parameter stream_options"}`, http.StatusBadRequest)
			return
		}
		if _, ok := body["reasoning_effort"]; ok {
			http.Error(w, `{"error":"unknown parameter reasoning_effort"}`, http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":2}}`))
	}))
	defer srv.Close()

	client := NewLLMClient(map[string]RoleProfile{
		"worker": {
			Name:            "worker",
			BaseURL:         srv.URL,
			Model:           "glm-5.3",
			AllowNoAPIKey:   true,
			ThinkingDialect: DialectReasoningEffort,
			ThinkingMode:    ThinkingHigh,
			Stream:          true,
		},
	})
	resp, err := client.Chat(context.Background(), ChatRequest{
		Role:     "worker",
		Messages: []Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if resp.Content != "ok" || len(resp.StrippedParams) != 2 {
		t.Fatalf("unexpected response: %+v", resp)
	}

	// Second call must NOT send stripped params at all.
	mu.Lock()
	seenBodies = nil
	mu.Unlock()
	if _, err := client.Chat(context.Background(), ChatRequest{
		Role:     "worker",
		Messages: []Message{{Role: "user", Content: "hi2"}},
	}); err != nil {
		t.Fatalf("second Chat failed: %v", err)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(seenBodies) != 1 {
		t.Fatalf("expected 1 request on cached capability call, got %d", len(seenBodies))
	}
	if _, ok := seenBodies[0]["stream_options"]; ok {
		t.Fatalf("expected stream_options omitted from cache")
	}
	if _, ok := seenBodies[0]["reasoning_effort"]; ok {
		t.Fatalf("expected reasoning_effort omitted from cache")
	}
}

func TestThinkingDialectsAlwaysThink(t *testing.T) {
	thinking, kwargs := map[string]string{"type": "enabled"}, map[string]any{"enable_thinking": true}
	for _, tc := range []struct {
		name, model string
		dialect     ThinkingDialect
		rejected    []string
		want        map[string]any
	}{
		{"thinking object", "deepseek-v4.1-flash", DialectThinkingObj, nil, map[string]any{"thinking": thinking, "reasoning_effort": "medium"}},
		{"vLLM", "qwen", DialectVLLMKwargs, nil, map[string]any{"chat_template_kwargs": kwargs}},
		{"effort", "glm-5.3", DialectReasoningEffort, nil, map[string]any{"reasoning_effort": "medium"}},
		{"auto DeepSeek", "deepseek-v4.1-flash", DialectAuto, nil, map[string]any{"thinking": thinking, "reasoning_effort": "medium"}},
		{"auto GLM", "glm-5.3", "", nil, map[string]any{"reasoning_effort": "medium"}},
		{"auto without effort", "glm-5.3", DialectAuto, []string{"reasoning_effort"}, map[string]any{"chat_template_kwargs": kwargs}},
		{"auto with only the thinking object", "glm-5.3", DialectAuto, []string{"reasoning_effort", "chat_template_kwargs"}, map[string]any{"thinking": thinking}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			caps, got := NewCapabilityCache(), map[string]any{}
			for _, p := range tc.rejected {
				caps.MarkUnsupported("http://x", tc.model, p)
			}
			applyThinkingDialect(got, "http://x", tc.model, caps, tc.dialect, ThinkingMedium)
			if !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("payload %#v, want %#v", got, tc.want)
			}
		})
	}
}

func TestSSEAssemblyWatchdogAndStarvationRetry(t *testing.T) {
	var callNum atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		n := callNum.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		if n == 1 {
			// Emit runaway repetition inside reasoning_content -> watchdog must abort and retry with medium effort.
			loopChunk := strings.Repeat("I need to rethink this warp64 mask carefully again. ", 8)
			b, _ := json.Marshal(map[string]any{
				"choices": []any{map[string]any{"delta": map[string]any{"reasoning_content": loopChunk}}},
			})
			fmt.Fprintf(w, "data: %s\n\n", b)
			fl.Flush()
			return
		}
		// The retry still thinks, with medium effort.
		if th, ok := body["thinking"].(map[string]any); !ok || th["type"] != "enabled" || body["reasoning_effort"] != "medium" {
			t.Errorf("the retry must think with medium effort, got body=%#v", body)
		}
		chunks := []string{
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"lint_and_check","arguments":"{\"ok\":"}}]}}]}`,
			`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"true}"}}]},"finish_reason":"tool_calls"}]}`,
			`{"usage":{"prompt_tokens":100,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":90}}}`,
		}
		for _, ch := range chunks {
			fmt.Fprintf(w, "data: %s\n\n", ch)
			fl.Flush()
		}
		fmt.Fprint(w, "data: [DONE]\n\n")
		fl.Flush()
	}))
	defer srv.Close()

	client := NewLLMClient(map[string]RoleProfile{
		"strong": {
			Name:            "strong",
			BaseURL:         srv.URL,
			Model:           "deepseek-v4.1-flash",
			AllowNoAPIKey:   true,
			ThinkingDialect: DialectThinkingObj,
			ThinkingMode:    ThinkingHigh,
			Stream:          true,
			ChunkTimeout:    10 * time.Second,
		},
	})
	resp, err := client.Chat(context.Background(), ChatRequest{
		Role:     "strong",
		Messages: []Message{{Role: "user", Content: "fix"}},
	})
	if err != nil {
		t.Fatalf("Chat failed: %v", err)
	}
	if !resp.RetriedMediumThinking || len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Function.Arguments != `{"ok":true}` || resp.Usage.CachedTokens != 90 {
		t.Fatalf("unexpected recovery response: %+v", resp)
	}
}

func TestLengthStarvationRecovery(t *testing.T) {
	var n atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if n.Add(1) == 1 {
			_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"length","message":{"content":"","reasoning_content":"blah"}}],"usage":{"prompt_tokens":10,"completion_tokens":1000}}`))
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"recovered"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}}`))
	}))
	defer srv.Close()

	client := NewLLMClient(map[string]RoleProfile{"strong_proposer": {
		BaseURL: srv.URL, Model: "glm-5.3", AllowNoAPIKey: true,
		ThinkingDialect: DialectReasoningEffort, ThinkingMode: ThinkingHigh, MaxTokens: 8192,
	}})

	resp, err := client.Chat(context.Background(), ChatRequest{
		Role:     "strong_proposer",
		Messages: []Message{{Role: "user", Content: "hi"}},
	})
	if err != nil || !resp.RetriedMediumThinking || resp.Content != "recovered" {
		t.Fatalf("expected length-starvation recovery, got resp=%+v err=%v", resp, err)
	}
}

func TestConcurrencySemaphoreLimitOne(t *testing.T) {
	var inFlight, maxInFlight atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cur := inFlight.Add(1)
		for {
			prev := maxInFlight.Load()
			if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
				break
			}
		}
		time.Sleep(40 * time.Millisecond)
		inFlight.Add(-1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"finish_reason":"stop","message":{"content":"ok"}}]}`))
	}))
	defer srv.Close()

	client := NewLLMClient(map[string]RoleProfile{
		"worker": {Name: "worker", BaseURL: srv.URL, Model: "glm-5.3", AllowNoAPIKey: true, Concurrency: 1},
	})
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := client.Chat(context.Background(), ChatRequest{Role: "worker", Messages: []Message{{Role: "user", Content: "x"}}}); err != nil {
				t.Errorf("Chat err: %v", err)
			}
		}()
	}
	wg.Wait()
	if maxInFlight.Load() != 1 {
		t.Fatalf("expected maxInFlight=1, got %d", maxInFlight.Load())
	}
}

func TestGatewayLowerTriangularImports(t *testing.T) {
	out, err := exec.Command("go", "list", "-f", "{{.Imports}}", ".").Output()
	if err != nil {
		t.Fatalf("go list: %v", err)
	}
	imports := string(out)
	for _, forbidden := range []string{
		"internal/tools",
		"internal/search",
		"internal/mcp",
		"/cmd/",
	} {
		if strings.Contains(imports, forbidden) {
			t.Fatalf("L2 internal/gateway must not import %s (imports: %s)", forbidden, imports)
		}
	}
}
