package gateway

import (
	"bytes"
	"encoding/json"
	"net/http/httptest"
	"testing"
)

func TestThinkingDefaultIsMediumAndGeneric400NeverStripsThinking(t *testing.T) {
	caps := NewCapabilityCache()
	payload := map[string]any{}
	applyThinkingDialect(payload, "http://x", "glm-5.3", caps, DialectAuto, ThinkingDefault)
	if got := payload["reasoning_effort"]; got != string(ThinkingMedium) {
		t.Fatalf("expected ThinkingDefault to resolve to %q, got %#v", ThinkingMedium, got)
	}

	nonePayload := map[string]any{}
	applyThinkingDialect(nonePayload, "http://x", "glm-5.3", caps, DialectNone, ThinkingDefault)
	if len(nonePayload) != 0 {
		t.Fatalf("DialectNone should skip injection, got %#v", nonePayload)
	}

	// Generic 400 error must never strip thinking controls.
	reqPayload := map[string]any{
		"thinking":             map[string]string{"type": "enabled"},
		"reasoning_effort":     "medium",
		"chat_template_kwargs": map[string]any{"enable_thinking": true},
	}
	if rejected := detectRejectedParam(`{"error":"unsupported parameter foo"}`, reqPayload); rejected != "" {
		t.Fatalf("generic 400 must not strip thinking controls, stripped %q", rejected)
	}
	// Explicit field mention still lets the client fall back to the next dialect.
	if rejected := detectRejectedParam(`{"error":"unknown field: reasoning_effort"}`, reqPayload); rejected != "reasoning_effort" {
		t.Fatalf("explicit mention should reject reasoning_effort, got %q", rejected)
	}
}

func TestModelSwitchUpgradesDisabledThinkingPerProtocol(t *testing.T) {
	g := &Gateway{}

	// 1. Anthropic /v1/messages: must populate budget_tokens >= 1024 and output_config.effort = medium.
	msgBody := []byte(`{"model":"claude-sonnet-4-6","max_tokens":16384,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]}`)
	reqMsg := httptest.NewRequest("POST", "http://127.0.0.1/v1/messages", bytes.NewReader(msgBody))
	outMsg, _, _, _, _, _, err := g.applyModelSwitch(reqMsg)
	if err != nil {
		t.Fatalf("applyModelSwitch /v1/messages: %v", err)
	}
	var parsedMsg map[string]any
	if err := json.Unmarshal(outMsg, &parsedMsg); err != nil {
		t.Fatal(err)
	}
	thMsg, _ := parsedMsg["thinking"].(map[string]any)
	if thMsg["type"] != "enabled" {
		t.Fatalf("expected thinking.type=enabled on /v1/messages, got %#v", thMsg)
	}
	if bt, _ := thMsg["budget_tokens"].(float64); bt < 1024 {
		t.Fatalf("expected thinking.budget_tokens >= 1024 on /v1/messages, got %#v", thMsg["budget_tokens"])
	}
	ocMsg, _ := parsedMsg["output_config"].(map[string]any)
	if ocMsg["effort"] != "medium" {
		t.Fatalf("expected output_config.effort=medium on /v1/messages, got %#v", ocMsg)
	}

	// 2. OpenAI /v1/chat/completions: must NOT inject Anthropic-only output_config; sets reasoning_effort = medium.
	chatBody := []byte(`{"model":"glm-5.3","thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]}`)
	reqChat := httptest.NewRequest("POST", "http://127.0.0.1/v1/chat/completions", bytes.NewReader(chatBody))
	outChat, _, _, _, _, _, err := g.applyModelSwitch(reqChat)
	if err != nil {
		t.Fatalf("applyModelSwitch /v1/chat/completions: %v", err)
	}
	var parsedChat map[string]any
	if err := json.Unmarshal(outChat, &parsedChat); err != nil {
		t.Fatal(err)
	}
	thChat, _ := parsedChat["thinking"].(map[string]any)
	if thChat["type"] != "enabled" {
		t.Fatalf("expected thinking.type=enabled on /v1/chat/completions, got %#v", thChat)
	}
	if _, hasOC := parsedChat["output_config"]; hasOC {
		t.Fatalf("must not inject output_config on /v1/chat/completions: %#v", parsedChat["output_config"])
	}
	if parsedChat["reasoning_effort"] != "medium" {
		t.Fatalf("expected reasoning_effort=medium on /v1/chat/completions, got %#v", parsedChat["reasoning_effort"])
	}
}
