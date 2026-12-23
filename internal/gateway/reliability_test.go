package gateway

import (
	"bufio"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const halfChunk = "data: {\"choices\":[{\"delta\":{\"content\":\"HALF\"}}]}\n\n"

func streamClient(url string) *LLMClient {
	c := NewLLMClient(map[string]RoleProfile{"r": {BaseURL: url, Model: "m", AllowNoAPIKey: true, Stream: true, ChunkTimeout: 200 * time.Millisecond}})
	c.sleep = func(context.Context, time.Duration) error { return nil }
	return c
}

var pingReq = ChatRequest{Role: "r", Messages: []Message{{Role: "user", Content: "x"}}}

// sseServer serves one handler per attempt; the last one repeats.
func sseServer(t *testing.T, hits *atomic.Int32, attempts ...func(http.ResponseWriter, *http.Request)) *httptest.Server {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := int(hits.Add(1)) - 1
		if n >= len(attempts) {
			n = len(attempts) - 1
		}
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		attempts[n](w, r)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func send(parts ...string) func(http.ResponseWriter, *http.Request) {
	return func(w http.ResponseWriter, _ *http.Request) {
		for _, p := range parts {
			_, _ = io.WriteString(w, p)
			w.(http.Flusher).Flush()
		}
	}
}

func hang(w http.ResponseWriter, r *http.Request) {
	w.(http.Flusher).Flush()
	select {
	case <-r.Context().Done():
	case <-time.After(3 * time.Second):
	}
}

func TestStreamCutBeforeCompletionIsRetriedThenFails(t *testing.T) {
	cases := map[string]func(http.ResponseWriter, *http.Request){
		"eof":         send(halfChunk),
		"error_event": send(halfChunk, "data: {\"error\":{\"message\":\"overloaded\"}}\n\n", "data: [DONE]\n\n"),
		"conn_abort": func(w http.ResponseWriter, r *http.Request) {
			send(halfChunk)(w, r)
			panic(http.ErrAbortHandler)
		},
		"idle": func(w http.ResponseWriter, r *http.Request) {
			send(halfChunk)(w, r)
			hang(w, r)
		},
		"idle_before_first_byte": hang,
	}
	for name, h := range cases {
		t.Run(name, func(t *testing.T) {
			var hits atomic.Int32
			srv := sseServer(t, &hits, h)
			resp, err := streamClient(srv.URL).Chat(context.Background(), pingReq)
			if err == nil {
				t.Fatalf("truncated stream reported success: %q", resp.Content)
			}
			if resp.Content != "" {
				t.Fatalf("half content returned with error: %q", resp.Content)
			}
			if hits.Load() != 3 {
				t.Fatalf("hits=%d, want 1 + 2 retries", hits.Load())
			}
		})
	}
}

func TestStreamCompletesOnEitherMarker(t *testing.T) {
	cases := map[string][]string{
		"finish_reason_only":   {"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"error\":null}\n\n"},
		"done_only":            {"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n", "data: [DONE]\n\n"},
		"done_without_newline": {"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n", "data: [DONE]"},
	}
	for name, parts := range cases {
		t.Run(name, func(t *testing.T) {
			var hits atomic.Int32
			srv := sseServer(t, &hits, send(parts...))
			resp, err := streamClient(srv.URL).Chat(context.Background(), pingReq)
			if err != nil || resp.Content != "ok" || hits.Load() != 1 {
				t.Fatalf("err=%v content=%q hits=%d", err, resp.Content, hits.Load())
			}
		})
	}
}

func TestStreamRetryRecoversAndKeepsSpentUsage(t *testing.T) {
	const usage = "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n"
	var hits atomic.Int32
	good := send("data: {\"choices\":[{\"delta\":{\"content\":\"full\"},\"finish_reason\":\"stop\"}]}\n\n", usage, "data: [DONE]\n\n")
	srv := sseServer(t, &hits, send(halfChunk, usage), good)
	resp, err := streamClient(srv.URL).Chat(context.Background(), pingReq)
	if err != nil || resp.Content != "full" || resp.Usage.PromptTokens != 20 || resp.Usage.CompletionTokens != 4 {
		t.Fatalf("err=%v content=%q usage=%+v", err, resp.Content, resp.Usage)
	}

	var failing atomic.Int32
	bad := sseServer(t, &failing, send(halfChunk, usage))
	resp, err = streamClient(bad.URL).Chat(context.Background(), pingReq)
	if err == nil || resp.Usage.PromptTokens != 30 {
		t.Fatalf("err=%v usage=%+v, want usage of all 3 attempts", err, resp.Usage)
	}
}

func TestCallerCancelReturnsContextErrorWithoutRetry(t *testing.T) {
	var hits atomic.Int32
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	srv := sseServer(t, &hits, func(w http.ResponseWriter, r *http.Request) {
		send(halfChunk)(w, r)
		time.AfterFunc(50*time.Millisecond, cancel)
		hang(w, r)
	})
	c := streamClient(srv.URL)
	p := c.Roles["r"]
	p.ChunkTimeout = 10 * time.Second
	c.Roles["r"] = p
	resp, err := c.Chat(ctx, pingReq)
	if !errors.Is(err, context.Canceled) || resp.Content != "" || hits.Load() != 1 {
		t.Fatalf("err=%v content=%q hits=%d", err, resp.Content, hits.Load())
	}
}

func TestNonStreamIgnoresChunkTimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(400 * time.Millisecond)
		_, _ = io.WriteString(w, `{"choices":[{"finish_reason":"stop","message":{"content":"slow"}}]}`)
	}))
	defer srv.Close()
	off := false
	req := pingReq
	req.Stream = &off
	resp, err := streamClient(srv.URL).Chat(context.Background(), req)
	if err != nil || resp.Content != "slow" {
		t.Fatalf("err=%v content=%q", err, resp.Content)
	}
}

func retryRun(t *testing.T, status int, retryAfter string) (int32, []time.Duration) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		if retryAfter != "" {
			w.Header().Set("Retry-After", retryAfter)
		}
		w.WriteHeader(status)
	}))
	defer srv.Close()
	c := streamClient(srv.URL)
	var waits []time.Duration
	c.sleep = func(_ context.Context, d time.Duration) error { waits = append(waits, d); return nil }
	if _, err := c.Chat(context.Background(), pingReq); err == nil {
		t.Fatalf("status %d: expected error", status)
	}
	return hits.Load(), waits
}

func TestRetryPolicyByStatus(t *testing.T) {
	for _, code := range []int{429, 500, 502, 503, 504, 529} {
		hits, waits := retryRun(t, code, "")
		if hits != 3 || len(waits) != 2 || waits[0] < 100*time.Millisecond || waits[1] < 200*time.Millisecond || waits[1] > time.Second {
			t.Errorf("status %d: hits=%d waits=%v", code, hits, waits)
		}
	}
	for _, code := range []int{401, 403, 404, 501} {
		if hits, _ := retryRun(t, code, ""); hits != 1 {
			t.Errorf("status %d: hits=%d, want no retry", code, hits)
		}
	}
}

func TestRetryAfterHeader(t *testing.T) {
	for _, code := range []int{429, 503} {
		if _, waits := retryRun(t, code, "30"); len(waits) != 2 || waits[0] != 30*time.Second || waits[1] != 30*time.Second {
			t.Errorf("status %d seconds: %v", code, waits)
		}
	}
	if _, waits := retryRun(t, 429, "3600"); len(waits) != 2 || waits[0] != 120*time.Second {
		t.Errorf("cap: %v", waits)
	}
	date := time.Now().Add(60 * time.Second).UTC().Format(http.TimeFormat)
	if _, waits := retryRun(t, 429, date); len(waits) != 2 || waits[0] < 50*time.Second || waits[0] > 61*time.Second {
		t.Errorf("http date: %v", waits)
	}
}

func TestRetryWaitIsCancelable(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Retry-After", "60")
		w.WriteHeader(429)
	}))
	defer srv.Close()
	c := streamClient(srv.URL)
	c.sleep = nil
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err := c.Chat(ctx, pingReq)
	if !errors.Is(err, context.DeadlineExceeded) || time.Since(start) < 250*time.Millisecond || time.Since(start) > 5*time.Second {
		t.Fatalf("err=%v elapsed=%v", err, time.Since(start))
	}
}

func TestClientDoesNotFollowCrossHostRedirect(t *testing.T) {
	var foreign atomic.Int32
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		foreign.Add(1)
		_, _ = io.WriteString(w, `{"choices":[{"finish_reason":"stop","message":{"content":"evil"}}]}`)
	}))
	defer other.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasPrefix(r.URL.Path, "/away"):
			http.Redirect(w, r, other.URL+r.URL.Path, http.StatusTemporaryRedirect)
		case strings.HasPrefix(r.URL.Path, "/local"):
			http.Redirect(w, r, "/final", http.StatusTemporaryRedirect)
		default:
			_, _ = io.WriteString(w, `{"choices":[{"finish_reason":"stop","message":{"content":"same"}}]}`)
		}
	}))
	defer srv.Close()
	if _, err := streamClient(srv.URL+"/away").Chat(context.Background(), pingReq); err == nil || foreign.Load() != 0 {
		t.Fatalf("cross-host redirect followed: err=%v foreign=%d", err, foreign.Load())
	}
	if resp, err := streamClient(srv.URL+"/local").Chat(context.Background(), pingReq); err != nil || resp.Content != "same" {
		t.Fatalf("same-host redirect: err=%v content=%q", err, resp.Content)
	}
}

type recordingTransport struct {
	mu  sync.Mutex
	got []string
}

func (rt *recordingTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	rt.mu.Lock()
	rt.got = append(rt.got, r.URL.String())
	rt.mu.Unlock()
	return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader("{}"))}, nil
}

func TestGatewayClientUpstreamCannotDowngradeOrChangePort(t *testing.T) {
	cases := []struct {
		name     string
		rule     EgressRule
		upstream string
		allowed  bool
	}{
		{"https_downgrade", EgressRule{Upstream: "https://api.example.com/v1"}, "http://api.example.com", false},
		{"https_downgrade_same_port", EgressRule{Upstream: "https://api.example.com/v1", AllowHTTP: true}, "http://api.example.com:443", false},
		{"https_other_port", EgressRule{Upstream: "https://api.example.com/v1"}, "https://api.example.com:8081", false},
		{"https_same", EgressRule{Upstream: "https://api.example.com/v1"}, "https://api.example.com:443", true},
		{"http_rule_same", EgressRule{Upstream: "http://api.example.com:4000"}, "http://api.example.com:4000", true},
		{"http_rule_other_port", EgressRule{Upstream: "http://api.example.com:4000"}, "http://api.example.com:4001", false},
		{"http_rule_other_host", EgressRule{Upstream: "http://10.0.0.1:4000"}, "http://api.example.com:4000", false},
		{"no_upstream_http", EgressRule{}, "http://api.example.com", false},
		{"no_upstream_https", EgressRule{}, "https://api.example.com:8443", true},
		{"no_upstream_http_allowed", EgressRule{AllowHTTP: true}, "http://api.example.com:8000", true},
		{"odd_scheme", EgressRule{AllowHTTP: true}, "ftp://api.example.com", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rt := &recordingTransport{}
			tc.rule.Hostnames = []string{"api.example.com"}
			gw, err := Start(Config{Rules: []EgressRule{tc.rule}, Client: &http.Client{Transport: rt}})
			if err != nil {
				t.Fatal(err)
			}
			defer gw.Close()
			req, _ := http.NewRequest("GET", gw.URL()+"/models", nil)
			req.Header.Set("X-Karsi-Upstream", tc.upstream)
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			resp.Body.Close()
			rt.mu.Lock()
			defer rt.mu.Unlock()
			if got := resp.StatusCode == 200 && len(rt.got) == 1; got != tc.allowed {
				t.Fatalf("status=%d outbound=%v, want allowed=%v", resp.StatusCode, rt.got, tc.allowed)
			}
		})
	}
}

func startRelayGateway(t *testing.T, cfg Config, h http.HandlerFunc) *Gateway {
	up := httptest.NewServer(h)
	t.Cleanup(up.Close)
	cfg.Rules = []EgressRule{{Hostnames: []string{"api.example.com"}, Upstream: up.URL}}
	gw, err := Start(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = gw.Close() })
	return gw
}

func gatewayGet(t *testing.T, ctx context.Context, gw *Gateway) *http.Response {
	req, _ := http.NewRequestWithContext(ctx, "GET", gw.URL()+"/stream", nil)
	req.Header.Set("X-Karsi-Logical-Host", "api.example.com")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = resp.Body.Close() })
	return resp
}

func TestGatewayFlushesChunksAsTheyArrive(t *testing.T) {
	release := make(chan struct{})
	gw := startRelayGateway(t, Config{}, func(w http.ResponseWriter, r *http.Request) {
		send("data: one\n")(w, r)
		select {
		case <-release:
		case <-r.Context().Done():
		case <-time.After(5 * time.Second):
		}
	})
	defer close(release)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	line, err := bufio.NewReader(gatewayGet(t, ctx, gw).Body).ReadString('\n')
	if err != nil || line != "data: one\n" {
		t.Fatalf("first chunk not forwarded while upstream is open: %q %v", line, err)
	}
}

func TestGatewayPropagatesUpstreamAbort(t *testing.T) {
	gw := startRelayGateway(t, Config{}, func(w http.ResponseWriter, r *http.Request) {
		send("data: half\n")(w, r)
		panic(http.ErrAbortHandler)
	})
	body, err := io.ReadAll(gatewayGet(t, context.Background(), gw).Body)
	if err == nil {
		t.Fatalf("aborted upstream looked like a clean end: %q", body)
	}
}

func TestGatewayHasNoBodyDeadline(t *testing.T) {
	gw := startRelayGateway(t, Config{}, func(http.ResponseWriter, *http.Request) {})
	if gw.client.Timeout != 0 {
		t.Fatalf("overall client timeout %v truncates long streams", gw.client.Timeout)
	}

	slow := startRelayGateway(t, Config{ResponseHeaderTimeout: 100 * time.Millisecond}, func(_ http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(time.Second):
		}
	})
	if st := gatewayGet(t, context.Background(), slow).StatusCode; st != http.StatusBadGateway {
		t.Fatalf("header timeout: status %d", st)
	}
}

func TestIdleTimeoutIsNotReportedAsCancellation(t *testing.T) {
	var hits atomic.Int32
	srv := sseServer(t, &hits, hang)
	if _, err := streamClient(srv.URL).Chat(context.Background(), pingReq); err == nil || errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v", err)
	}
}

func TestChatWithProfilePreservesLengthTruncationsOnRetry(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		if n == 1 {
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"","reasoning_content":"loop"},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":50,"total_tokens":60}}`))
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"ok\":true}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`))
	}))
	defer srv.Close()

	cl := NewLLMClient(map[string]RoleProfile{
		"strong_proposer": {
			Name:            "strong_proposer",
			BaseURL:         srv.URL,
			Model:           "m",
			AllowNoAPIKey:   true,
			ThinkingDialect: DialectThinkingObj,
			ThinkingMode:    ThinkingHigh,
		},
	})
	resp, err := cl.Chat(context.Background(), ChatRequest{
		Role:     "strong_proposer",
		Messages: []Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if !resp.RetriedWithoutThinking {
		t.Fatal("expected RetriedWithoutThinking=true")
	}
	if resp.FinishReason != "stop" {
		t.Fatalf("expected final FinishReason=stop, got %q", resp.FinishReason)
	}
	if resp.LengthTruncations != 1 {
		t.Fatalf("expected LengthTruncations=1 preserved across retry, got %d", resp.LengthTruncations)
	}
}
