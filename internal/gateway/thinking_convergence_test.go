package gateway

import "testing"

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
