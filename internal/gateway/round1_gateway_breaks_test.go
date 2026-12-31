package gateway

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestSetDeadlineActivatesWallTailAndInjectsChatStreamOptions(t *testing.T) {
	t.Parallel()
	var gotMessagesEffort atomic.Value
	var gotChatStreamOpts atomic.Bool
	var strict400Calls atomic.Int32

	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var doc map[string]any
		_ = json.Unmarshal(body, &doc)
		switch r.URL.Path {
		case "/v1/messages":
			if oc, ok := doc["output_config"].(map[string]any); ok {
				if eff, _ := oc["effort"].(string); eff != "" {
					gotMessagesEffort.Store(eff)
				}
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"m1","type":"message","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":10,"output_tokens":5}}`)
		case "/v1/chat/completions":
			if so, ok := doc["stream_options"].(map[string]any); ok && so["include_usage"] == true {
				gotChatStreamOpts.Store(true)
			}
			if r.Header.Get("X-Strict-No-Stream-Opts") == "1" {
				n := strict400Calls.Add(1)
				if _, hasSO := doc["stream_options"]; hasSO {
					w.WriteHeader(http.StatusBadRequest)
					_, _ = io.WriteString(w, `{"error":{"message":"unknown field stream_options"}}`)
					return
				}
				_ = n
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fl, _ := w.(http.Flusher)
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello world\"}}]}\n\n")
			if fl != nil {
				fl.Flush()
			}
			_, _ = io.WriteString(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\n\ndata: [DONE]\n\n")
		case "/v1/chat/completions/interrupt":
			// Not used directly; handled via custom query below.
		}
	}))
	defer up.Close()

	auditPath := filepath.Join(t.TempDir(), "gateway_audit.jsonl")
	gw, err := Start(Config{
		Rules: []EgressRule{{
			Hostnames:      []string{"model-switch.karsi.internal"},
			Upstream:       up.URL,
			AllowHTTP:      true,
			ReplaceHeaders: []HeaderInjection{{Header: "Authorization", Prefix: "Bearer ", SecretValue: "secret"}},
		}},
		DefaultUpstream: up.URL,
		AuditLogPath:    auditPath,
	})
	if err != nil {
		t.Fatalf("Start gateway: %v", err)
	}
	defer gw.Close()

	// Dynamically activate wall_tail deadline (simulating checkNetWall watchdog update).
	gw.SetDeadline(time.Now().Add(15 * time.Second))

	reqBody := `{"model":"glm-5.3","max_tokens":4096,"messages":[{"role":"user","content":"hi"}]}`
	req, _ := http.NewRequest(http.MethodPost, gw.URL()+"/v1/messages", strings.NewReader(reqBody))
	req.Header.Set("Authorization", "Bearer "+gw.PlaceholderToken())
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/messages: %v", err)
	}
	_, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	waitForAudit(t, gw)
	if got, _ := gotMessagesEffort.Load().(string); got != "medium" {
		t.Fatalf("expected SetDeadline to trigger wall_tail effort=medium, got %q", got)
	}

	// Verify proxied streaming /v1/chat/completions gets stream_options.include_usage=true.
	chatBody := `{"model":"glm-5.3","stream":true,"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}`
	creq, _ := http.NewRequest(http.MethodPost, gw.URL()+"/v1/chat/completions", strings.NewReader(chatBody))
	creq.Header.Set("Authorization", "Bearer "+gw.PlaceholderToken())
	creq.Header.Set("Content-Type", "application/json")
	cresp, err := http.DefaultClient.Do(creq)
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	_, _ = io.ReadAll(cresp.Body)
	_ = cresp.Body.Close()
	waitForAudit(t, gw)
	if !gotChatStreamOpts.Load() {
		t.Fatal("expected gateway to inject stream_options.include_usage=true on streaming /v1/chat/completions")
	}

	// Verify transparent 400 retry when upstream rejects stream_options.
	sreq, _ := http.NewRequest(http.MethodPost, gw.URL()+"/v1/chat/completions", strings.NewReader(chatBody))
	sreq.Header.Set("Authorization", "Bearer "+gw.PlaceholderToken())
	sreq.Header.Set("Content-Type", "application/json")
	sreq.Header.Set("X-Strict-No-Stream-Opts", "1")
	sresp, err := http.DefaultClient.Do(sreq)
	if err != nil {
		t.Fatalf("POST strict /v1/chat/completions: %v", err)
	}
	_, _ = io.ReadAll(sresp.Body)
	_ = sresp.Body.Close()
	waitForAudit(t, gw)
	if sresp.StatusCode != http.StatusOK || strict400Calls.Load() != 2 {
		t.Fatalf("expected transparent 400 fallback on stream_options (2 upstream calls, status 200), got status=%d calls=%d", sresp.StatusCode, strict400Calls.Load())
	}

	evs, err := ReadAuditLog(auditPath)
	if err != nil || len(evs) < 3 {
		t.Fatalf("ReadAuditLog: len=%d err=%v", len(evs), err)
	}
	if evs[1].Usage["completion_tokens"] != 3 {
		t.Fatalf("expected metered completion_tokens=3 from injected stream_options, got %+v", evs[1].Usage)
	}
}

func TestReplyObserverTracksStreamedOutputBytesOnInterruptedStream(t *testing.T) {
	t.Parallel()
	obs := newReplyObserver(false)
	chunks := []string{
		`data: {"type":"message_start","message":{"usage":{"input_tokens":100}}}`,
		`data: {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"reasoning tokens flowing here"}}`,
		`data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"partial kernel code"}}`,
	}
	var buf bytes.Buffer
	for _, c := range chunks {
		fmt.Fprintln(&buf, c)
	}
	_, _ = obs.Write(buf.Bytes())
	obs.finish()
	if obs.usage["input_tokens"] != 100 {
		t.Fatalf("expected input_tokens=100 from message_start, got %+v", obs.usage)
	}
	wantBytes := len("reasoning tokens flowing here") + len("partial kernel code")
	if obs.streamedOutputBytes != wantBytes {
		t.Fatalf("expected streamedOutputBytes=%d, got %d", wantBytes, obs.streamedOutputBytes)
	}
}

func TestDetectRejectedParamDoesNotBlameJSONSchemaOnOtherNamedParam(t *testing.T) {
	t.Parallel()
	payload := map[string]any{
		"model":            "glm-5.3",
		"stream_options":   map[string]any{"include_usage": true},
		"reasoning_effort": "high",
		"response_format":  map[string]any{"type": "json_schema", "json_schema": map[string]any{"name": "out"}},
	}
	if got := detectRejectedParam(`{"error":"invalid parameter: stream_options is not supported"}`, payload); got != "stream_options" {
		t.Fatalf("expected stream_options stripped, got %q", got)
	}
	if got := detectRejectedParam(`{"error":"unknown field reasoning_effort"}`, payload); got != "reasoning_effort" {
		t.Fatalf("expected reasoning_effort stripped, got %q", got)
	}
	if got := detectRejectedParam(`{"error":"response_format json_schema is unsupported"}`, payload); got != "response_format_schema" {
		t.Fatalf("expected response_format_schema stripped when explicitly named, got %q", got)
	}
}
