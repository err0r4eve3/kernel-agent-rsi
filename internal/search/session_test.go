package search

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func newPrefixSession(systemPrompt, baselineSource string, maxSourceBytes, maxTurns int) *PrefixSession {
	return NewPrefixSessionWithOptions(systemPrompt, baselineSource, maxSourceBytes, maxTurns, false)
}

func (s *PrefixSession) snapshotForTurn(deltaUser string) []ChatMessage {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.snapshotLocked(deltaUser)
}

func (s *PrefixSession) commitTurn(deltaUser, compactAssistant string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.commitLocked(deltaUser, compactAssistant)
}

func (s *PrefixSession) turnCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.history) / 2
}

func TestPrefixSessionByteIdenticalInvariant(t *testing.T) {
	sys := "immutable system prefix"
	root := "def run():\n    BLOCK_TOK = 32\n    return BLOCK_TOK\n"
	sess := newPrefixSession(sys, root, 4000, 12)

	m0 := sess.snapshotForTurn("it00 parent=root fam=tiling")
	if len(m0) != 3 || m0[0].Role != "system" || m0[0].Content != sys {
		t.Fatalf("unexpected initial snapshot: %+v", m0)
	}
	sess.commitTurn("it00 parent=root fam=tiling", CompactAssistantJSON(ProposalResponse{
		Hypothesis:     "halve block",
		Family:         "tiling",
		ParamOverrides: map[string]string{"BLOCK_TOK": "16"},
	}))

	m1 := sess.snapshotForTurn("it01 parent=it00-r0 fam=load-width")
	if len(m1) != 5 {
		t.Fatalf("expected 5 messages on turn 1, got %d", len(m1))
	}
	for i := 0; i < 3; i++ {
		if m1[i] != m0[i] {
			t.Fatalf("prefix bytes mutated at %d:\nm0=%+v\nm1=%+v", i, m0[i], m1[i])
		}
	}
}

func TestCanonicalCodeHashDetectsCommentsAndWhitespace(t *testing.T) {
	a := "def run():\n    # comment one\n    x = 1\n    return x\n"
	b := "def run():\n    # different comment!\n\n    x  =  1\n    return x  # tail\n"
	c := "def run():\n    x = 2\n    return x\n"
	if CanonicalCodeHash(a) != CanonicalCodeHash(b) {
		t.Fatalf("expected comment/whitespace-only Python edits to share CanonicalCodeHash")
	}
	if CanonicalCodeHash(a) == CanonicalCodeHash(c) {
		t.Fatalf("expected real code change to produce distinct CanonicalCodeHash")
	}
}

func TestOpenAICompatAutoStripAndLengthFallbackTelemetry(t *testing.T) {
	var calls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		n := atomic.AddInt32(&calls, 1)

		// Call 1: reject stream_options with HTTP 400 to test auto-strip caching.
		if n == 1 {
			if _, has := body["stream_options"]; !has {
				t.Errorf("expected stream_options on first SSE request")
			}
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"unknown parameter: stream_options"}`))
			return
		}
		// Call 2: simulate length truncation with reasoning only (no JSON content).
		if n == 2 {
			if _, has := body["stream_options"]; has {
				t.Errorf("expected stream_options to be stripped after HTTP 400")
			}
			w.Header().Set("Content-Type", "text/event-stream")
			fl, _ := w.(http.Flusher)
			chunk, _ := json.Marshal(map[string]any{
				"choices": []map[string]any{{
					"delta":         map[string]any{"reasoning_content": "thinking forever..."},
					"finish_reason": "length",
				}},
				"usage": map[string]any{
					"prompt_tokens":         1000,
					"completion_tokens":     512,
					"prompt_tokens_details": map[string]any{"cached_tokens": 960},
				},
			})
			fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
			if fl != nil {
				fl.Flush()
			}
			return
		}
		// Call 3: fallback retry must disable thinking using thinking_obj for deepseek models.
		th, ok := body["thinking"].(map[string]any)
		if !ok || th["type"] != "disabled" {
			t.Errorf("expected thinking:{type:disabled} on deepseek fallback retry, got %v", body["thinking"])
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		chunk, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{
				"delta":         map[string]any{"content": `{"family":"tiling","hypothesis":"ok","param_overrides":{"BLOCK_TOK":"16"}}`},
				"finish_reason": "stop",
			}},
			"usage": map[string]any{
				"prompt_tokens":         1000,
				"completion_tokens":     40,
				"prompt_tokens_details": map[string]any{"cached_tokens": 960},
			},
		})
		fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
		if fl != nil {
			fl.Flush()
		}
	}))
	defer srv.Close()

	op := &OpenAICompatProposer{
		BaseURL:       srv.URL,
		Model:         "deepseek-v4.1-flash",
		AllowNoAPIKey: true,
		Stream:        true,
		ChunkTimeout:  5 * time.Second,
	}
	resp, err := op.Propose(context.Background(), ProposalRequest{
		Messages: []ChatMessage{
			{Role: "system", Content: "sys"},
			{Role: "user", Content: "u0"},
		},
	})
	if err != nil {
		t.Fatalf("expected fallback retry to succeed, got error: %v", err)
	}
	if resp.Family != "tiling" || resp.ParamOverrides["BLOCK_TOK"] != "16" {
		t.Fatalf("unexpected response: %+v", resp)
	}
	// Tokens must accumulate across BOTH the truncated attempt and the fallback retry.
	if resp.InputTokens != 2000 || resp.CachedPromptTokens != 1920 || resp.OutputTokens != 552 {
		t.Fatalf("expected accumulated tokens (2000/1920/552), got %d/%d/%d",
			resp.InputTokens, resp.CachedPromptTokens, resp.OutputTokens)
	}
}

func TestOpenAICompatPreservesFailedCallTelemetry(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"message":       map[string]any{"content": "not valid json at all"},
				"finish_reason": "stop",
			}},
			"usage": map[string]any{
				"prompt_tokens":         800,
				"completion_tokens":     25,
				"prompt_tokens_details": map[string]any{"cached_tokens": 768},
			},
		})
	}))
	defer srv.Close()

	op := &OpenAICompatProposer{
		BaseURL:       srv.URL,
		Model:         "deepseek-v4.1-flash",
		AllowNoAPIKey: true,
		Stream:        false,
	}
	resp, err := op.Propose(context.Background(), ProposalRequest{
		Messages: []ChatMessage{{Role: "user", Content: "test"}},
	})
	if err == nil || !strings.Contains(err.Error(), "LLM content invalid") {
		t.Fatalf("expected parse error, got %v", err)
	}
	if resp.InputTokens != 800 || resp.CachedPromptTokens != 768 || resp.OutputTokens != 25 {
		t.Fatalf("failed call must preserve token metrics, got %+v", resp)
	}
}

func TestOpenAICompatReasoningCharCapAbortsAndFallsBack(t *testing.T) {
	var calls int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := atomic.AddInt32(&calls, 1)
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		if n == 1 {
			big := strings.Repeat("r", 200)
			for i := 0; i < 5; i++ {
				chunk, _ := json.Marshal(map[string]any{
					"choices": []map[string]any{{"delta": map[string]any{"reasoning_content": big}}},
				})
				fmt.Fprintf(w, "data: %s\n\n", chunk)
				if fl != nil {
					fl.Flush()
				}
			}
			fmt.Fprintf(w, "data: [DONE]\n\n")
			return
		}
		chunk, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{
				"delta":         map[string]any{"content": `{"family":"ok","param_overrides":{"K":"2"}}`},
				"finish_reason": "stop",
			}},
		})
		fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", chunk)
		if fl != nil {
			fl.Flush()
		}
	}))
	defer srv.Close()

	op := &OpenAICompatProposer{
		BaseURL:           srv.URL,
		Model:             "deepseek-v4.1-flash",
		AllowNoAPIKey:     true,
		Stream:            true,
		MaxReasoningChars: 300,
		ChunkTimeout:      5 * time.Second,
	}
	resp, err := op.Propose(context.Background(), ProposalRequest{
		Messages: []ChatMessage{{Role: "user", Content: "test"}},
	})
	if err != nil {
		t.Fatalf("expected abort+fallback success, got %v", err)
	}
	if resp.Family != "ok" || resp.ParamOverrides["K"] != "2" {
		t.Fatalf("unexpected fallback response: %+v", resp)
	}
}

func TestDisableThinkingAndParseExecutionPlanFallback(t *testing.T) {
	var sawDisabled int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if th, ok := body["thinking"].(map[string]any); ok && th["type"] == "disabled" {
			atomic.AddInt32(&sawDisabled, 1)
		}
		if _, hasEffort := body["reasoning_effort"]; hasEffort {
			t.Errorf("reasoning_effort must be omitted when DisableThinking=true")
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{
				"message":       map[string]any{"content": `{"family":"tiling","hypothesis":"halve tile","param_overrides":{"BLOCK_TOK":"16"}}`},
				"finish_reason": "stop",
			}},
		})
	}))
	defer srv.Close()

	op := &OpenAICompatProposer{
		BaseURL:         srv.URL,
		Model:           "deepseek-v4.1-flash",
		AllowNoAPIKey:   true,
		DisableThinking: true,
		ReasoningEffort: "high", // must be suppressed by DisableThinking
	}
	if _, err := op.Propose(context.Background(), ProposalRequest{Messages: []ChatMessage{{Role: "user", Content: "go"}}}); err != nil {
		t.Fatalf("Propose: %v", err)
	}
	if atomic.LoadInt32(&sawDisabled) != 1 {
		t.Fatalf("expected thinking:{type:disabled} on normal turn when DisableThinking=true")
	}

	plan, err := ParseExecutionPlan(`{"proposals":[{"hypothesis":"vec2","family":"load-width","param_overrides":{"BLOCK_TOK":"32"}}]}`)
	if err != nil || len(plan.Steps) != 1 || plan.Steps[0].Family != "load-width" {
		t.Fatalf("expected ParseExecutionPlan fallback from proposals JSON, got plan=%+v err=%v", plan, err)
	}
}
