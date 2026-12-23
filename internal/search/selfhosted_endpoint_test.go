package search

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
)

// Regression (review 2026-12-22): --disable-thinking-on-repair silently stopped
// working for intranet self-hosted endpoints because only loopback counted as local.
func TestIsSelfHostedEndpoint(t *testing.T) {
	for base, want := range map[string]bool{
		"http://127.0.0.1:8000/v1":         true,
		"http://10.2.3.4:8000/v1":          true,
		"http://192.168.1.20/v1":           true,
		"http://[fd00::1]:8000/v1":         true,
		"http://gpu-node:8000/v1":          true,
		"http://vllm.svc.cluster.local/v1": true,
		"http://llm.corp/v1":               true,
		"https://api.openai.com/v1":        false,
		"https://api.deepseek.com/v1":      false,
		"https://8.8.8.8/v1":               false,
	} {
		if got := gateway.IsSelfHostedEndpoint(base); got != want {
			t.Errorf("IsSelfHostedEndpoint(%q)=%v want %v", base, got, want)
		}
	}
}

func TestRepairKwargsRetriedWithoutOn400(t *testing.T) {
	var bodies []map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var m map[string]any
		_ = json.NewDecoder(r.Body).Decode(&m)
		bodies = append(bodies, m)
		if _, ok := m["chat_template_kwargs"]; ok {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":"Unrecognized request argument supplied: chat_template_kwargs"}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"hypothesis\":\"h\",\"family\":\"tiling\",\"param_overrides\":{\"T\":\"64\"}}"}}]}`))
	}))
	defer srv.Close()
	p := &OpenAICompatProposer{BaseURL: srv.URL, Model: "m", AllowNoAPIKey: true, DisableThinkingOnRepair: true}
	_, err := p.Propose(context.Background(), ProposalRequest{RepairAttempt: 1, Brief: "b", ParentSource: "int x;"})
	if err != nil {
		t.Fatalf("Propose: %v", err)
	}
	if len(bodies) != 2 {
		t.Fatalf("want 1 rejected + 1 retried request, got %d", len(bodies))
	}
	if _, ok := bodies[0]["chat_template_kwargs"]; !ok {
		t.Fatalf("first repair request to loopback should carry chat_template_kwargs")
	}
	if !strings.Contains(strings.ToLower(bodies[1]["reasoning_effort"].(string)), "low") {
		t.Fatalf("retry should keep reasoning_effort=low, got %v", bodies[1]["reasoning_effort"])
	}
}
