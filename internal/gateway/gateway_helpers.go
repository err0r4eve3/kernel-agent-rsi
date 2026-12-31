package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// SetDeadline updates the campaign wall-clock deadline used by tailWindow to downgrade trailing
// generation turns to medium effort before hard wall-clock cancellation.
func (g *Gateway) SetDeadline(d time.Time) {
	if g == nil {
		return
	}
	g.tail.setDeadline(d)
}

func effectivePort(u *url.URL) string {
	if p := u.Port(); p != "" {
		return p
	}
	if u.Scheme == "http" {
		return "80"
	}
	return "443"
}

func isTransientPreHeaderStatus(status int) bool {
	switch status {
	case http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout, 529:
		return true
	}
	return false
}

func isTransientPreHeaderErr(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	low := strings.ToLower(err.Error())
	if strings.Contains(low, "awaiting response headers") {
		return false
	}
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return true
	}
	return strings.Contains(low, "eof") ||
		strings.Contains(low, "connection reset") ||
		strings.Contains(low, "broken pipe") ||
		strings.Contains(low, "server closed idle connection") ||
		strings.Contains(low, "use of closed network connection") ||
		strings.Contains(low, "http2: client connection lost") ||
		strings.Contains(low, "http2: server sent goaway") ||
		strings.Contains(low, "bad record mac") ||
		strings.Contains(low, "tls handshake timeout")
}

// redactErr drops the request URL query/userinfo secrets from client errors.
func redactErr(err error) string {
	var ue *url.Error
	if errors.As(err, &ue) {
		if ue.Err != nil {
			return ue.Op + ": " + RedactErrorString(ue.Err.Error())
		}
		return ue.Op
	}
	return RedactErrorString(err.Error())
}

func singleJoiningSlash(a, b string) string {
	aslash := strings.HasSuffix(a, "/")
	bslash := strings.HasPrefix(b, "/")
	switch {
	case aslash && bslash:
		return a + b[1:]
	case !aslash && !bslash:
		if a == "" {
			return b
		}
		return a + "/" + b
	default:
		return a + b
	}
}

func detectRejectedParam(errBody string, payload map[string]any) string {
	low := strings.ToLower(errBody)
	// Match explicitly named optional parameters first so a 400 naming e.g. "stream_options" or
	// "reasoning_effort" on a request that also carries json_schema never falsely disables json_schema.
	if _, ok := payload["structured_outputs"]; ok && (strings.Contains(low, "structured_outputs") || strings.Contains(low, "structural_tag")) {
		return "structured_outputs"
	}
	if _, ok := payload["cache_salt"]; ok && strings.Contains(low, "cache_salt") {
		return "cache_salt"
	}
	for _, p := range optionalStripOrder {
		if p == "response_format" || p == "guided_json" {
			continue
		}
		if _, present := payload[p]; present && strings.Contains(low, p) {
			return p
		}
	}
	if rf, ok := payload["response_format"].(map[string]any); ok {
		if t, _ := rf["type"].(string); t == "json_schema" {
			if strings.Contains(low, "json_schema") || strings.Contains(low, "response_format") || strings.Contains(low, "schema") {
				return "response_format_schema"
			}
		}
	}
	if _, present := payload["response_format"]; present && strings.Contains(low, "response_format") {
		return "response_format"
	}
	if _, ok := payload["guided_json"]; ok && strings.Contains(low, "guided_json") {
		return "guided_json"
	}
	// Generic fallback when upstream 400 did not explicitly name another present optional field.
	if rf, ok := payload["response_format"].(map[string]any); ok {
		if t, _ := rf["type"].(string); t == "json_schema" {
			if strings.Contains(low, "unsupported") || strings.Contains(low, "invalid") || strings.Contains(low, "unknown") {
				return "response_format_schema"
			}
		}
	}
	if _, ok := payload["guided_json"]; ok {
		if strings.Contains(low, "extra") || strings.Contains(low, "unsupported") || strings.Contains(low, "unknown") {
			return "guided_json"
		}
	}
	// If error is generic unknown/unsupported param, strip highest-priority optional present field,
	// never silently stripping thinking controls unless the error explicitly named them above.
	if strings.Contains(low, "unsupported") || strings.Contains(low, "unknown") || strings.Contains(low, "unrecognized") || strings.Contains(low, "extra inputs") || strings.Contains(low, "not permitted") {
		for _, p := range optionalStripOrder {
			if p == "thinking" || p == "chat_template_kwargs" || p == "reasoning_effort" {
				continue
			}
			if _, present := payload[p]; present {
				return p
			}
		}
	}
	return ""
}

func hasJSONError(raw json.RawMessage) bool {
	s := string(raw)
	return s != "" && s != "null" && s != `""`
}

// detectRepetition returns true when a >=32-byte substring repeats >=4 times inside
// the trailing 512 bytes of s (catching runaway reasoning loops).
func detectRepetition(s string, minWindow int) bool {
	if len(s) > 512 {
		// byte-cut: the parts are only compared with each other
		s = s[len(s)-512:]
	}
	if minWindow < 32 {
		minWindow = 32
	}
	if len(s) < minWindow*4 {
		return false
	}
	// byte-cut: the parts are only compared with each other
	tail := s[len(s)-minWindow:]
	if strings.Count(s, tail) >= 4 {
		return true
	}
	chunk := s[len(s)-48 : len(s)-16]
	return strings.Count(s, chunk) >= 4
}

func clipErr(s string) string {
	const limit = 240
	if len(s) <= limit {
		return s
	}
	return verify.ClipHead(s, limit) + "..."
}

func (g *Gateway) applyEffortAndStreamOptions(doc map[string]any, raw []byte, lower string, isMessagesPath, isChatCompletionsPath, isResponsesPath, changed bool) (loweredEffort, bool) {
	var lowered loweredEffort
	if lower != "" {
		if isMessagesPath {
			fillEmptyContent(doc) // Claude Code can resume a truncated turn with an empty assistant message
			lowered.reason, lowered.original = lower, raw
			if kept, merr := json.Marshal(doc); merr == nil {
				lowered.original = kept
			}
			oc, _ := doc["output_config"].(map[string]any)
			if oc == nil {
				oc = map[string]any{}
			}
			oc["effort"] = "medium"
			doc["output_config"] = oc
			changed = true
		} else if isChatCompletionsPath {
			if cur, _ := doc["reasoning_effort"].(string); strings.EqualFold(cur, "high") || strings.EqualFold(cur, "xhigh") {
				pre := raw
				if changed {
					if kept, merr := json.Marshal(doc); merr == nil {
						pre = kept
					}
				}
				lowered.reason, lowered.original = lower, pre
				doc["reasoning_effort"] = "medium"
				changed = true
			}
		} else if isResponsesPath {
			if rm, ok := doc["reasoning"].(map[string]any); ok {
				if cur, _ := rm["effort"].(string); strings.EqualFold(cur, "high") || strings.EqualFold(cur, "xhigh") {
					pre := raw
					if changed {
						if kept, merr := json.Marshal(doc); merr == nil {
							pre = kept
						}
					}
					lowered.reason, lowered.original = lower, pre
					rmCopy := maps.Clone(rm)
					rmCopy["effort"] = "medium"
					doc["reasoning"] = rmCopy
					changed = true
				}
			}
		}
	}
	// Ensure proxied streaming /chat/completions requests ask OpenAI-compatible upstreams for a final
	// usage chunk so MeterGatewayEvents and campaign audit receive exact token counts.
	if isChatCompletionsPath && !g.noStreamOptions.Load() {
		if stream, _ := doc["stream"].(bool); stream && doc["stream_options"] == nil {
			pre := raw
			if changed {
				if kept, merr := json.Marshal(doc); merr == nil {
					pre = kept
				}
			}
			lowered.streamOptionsFallback = pre
			doc["stream_options"] = map[string]any{"include_usage": true}
			changed = true
		}
	}
	return lowered, changed
}

func (o *replyObserver) inspectStreamDeltas(doc map[string]any) {
	if delta, ok := doc["delta"].(map[string]any); ok {
		for _, k := range []string{"text", "thinking", "partial_json"} {
			if s, ok := delta[k].(string); ok {
				o.streamedOutputBytes += len(s)
			}
		}
	} else if s, ok := doc["delta"].(string); ok {
		o.streamedOutputBytes += len(s)
	}
	if choices, ok := doc["choices"].([]any); ok {
		for _, ch := range choices {
			cm, ok := ch.(map[string]any)
			if !ok {
				continue
			}
			if fr, _ := cm["finish_reason"].(string); fr != "" && o.stopReason == "" {
				o.stopReason = fr
			}
			if delta, ok := cm["delta"].(map[string]any); ok {
				for _, k := range []string{"content", "reasoning_content", "reasoning"} {
					if s, ok := delta[k].(string); ok {
						o.streamedOutputBytes += len(s)
					}
				}
				if tcs, ok := delta["tool_calls"].([]any); ok {
					if len(tcs) > 0 {
						o.sawToolUse = true
					}
					for _, tc := range tcs {
						if tcm, ok := tc.(map[string]any); ok {
							if fn, ok := tcm["function"].(map[string]any); ok {
								if args, ok := fn["arguments"].(string); ok {
									o.streamedOutputBytes += len(args)
								}
							}
						}
					}
				}
			}
		}
	}
}

// minTailWindow is the shortest time before the deadline in which requests run with medium effort.
const minTailWindow = 60 * time.Second

// tailWindow decides when a request with its own effort would probably be cut off by the campaign deadline.
type tailWindow struct {
	start, deadline time.Time
	off             atomic.Bool // the upstream rejected a request with a changed effort
	mu              sync.Mutex
	seen            []time.Duration // complete requests that kept their own effort
}

func (t *tailWindow) observe(d time.Duration) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.seen = append(t.seen, d)
}

func (t *tailWindow) setDeadline(d time.Time) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.start.IsZero() {
		t.start = time.Now()
	}
	t.deadline = d
}

// reached reports whether less time is left than three of four such requests needed, within one
// minute and a quarter of the whole run.
func (t *tailWindow) reached(now time.Time) bool {
	if t.off.Load() {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.deadline.IsZero() {
		return false
	}
	window := minTailWindow
	if len(t.seen) > 0 {
		sorted := slices.Sorted(slices.Values(t.seen))
		window = max(window, sorted[len(sorted)*3/4])
	}
	if total := t.deadline.Sub(t.start); total > 0 {
		window = min(window, max(minTailWindow/2, total/4))
	}
	return t.deadline.Sub(now) < window
}
