package gateway

import (
	"bytes"
	"encoding/json"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

// maxObservedDocBytes bounds one SSE line or one JSON reply held in memory. The final event of
// /v1/responses repeats the whole reply, so this is far above a normal delta.
const maxObservedDocBytes = 4 << 20

// replyObserver reads a copy of one generation reply (SSE or JSON; Anthropic or OpenAI shape). It
// collects the token usage and detects replies that spent max_tokens on thinking alone.
type replyObserver struct {
	wholeDoc            bool // the reply is one JSON document, which may span lines
	buf                 []byte
	oversized           bool
	usage               map[string]int
	streamedOutputBytes int
	failed              bool // the stream carried an error event
	sawToolUse          bool
	stopReason          string
}

func newReplyObserver(wholeDoc bool) *replyObserver { return &replyObserver{wholeDoc: wholeDoc} }

func (o *replyObserver) Write(p []byte) (int, error) {
	total := len(p)
	for len(p) > 0 {
		nl := -1
		if !o.wholeDoc {
			nl = bytes.IndexByte(p, '\n')
		}
		chunk := p
		if nl >= 0 {
			chunk = p[:nl]
		}
		if len(o.buf)+len(chunk) > maxObservedDocBytes {
			o.oversized, o.buf = true, nil
		}
		if !o.oversized {
			o.buf = append(o.buf, chunk...)
		}
		if nl < 0 {
			break
		}
		o.endDoc()
		p = p[nl+1:]
	}
	return total, nil
}

// finish parses what follows the last newline.
func (o *replyObserver) finish() { o.endDoc() }

func (o *replyObserver) endDoc() {
	line := bytes.TrimSpace(o.buf)
	line = bytes.TrimSpace(bytes.TrimPrefix(line, []byte("data:")))
	if !o.oversized && len(line) > 0 && line[0] == '{' {
		var doc map[string]any
		if json.Unmarshal(line, &doc) == nil {
			o.inspect(doc)
		}
	}
	o.buf, o.oversized = o.buf[:0], false
}

func (o *replyObserver) inspect(doc map[string]any) {
	if t, _ := doc["type"].(string); t == "error" || t == "response.failed" {
		o.failed = true
	}
	o.addUsage(doc["usage"])
	for _, key := range []string{"message", "response"} { // message_start, response.completed
		if inner, ok := doc[key].(map[string]any); ok {
			o.addUsage(inner["usage"])
		}
	}
	for _, holder := range []any{doc, doc["delta"]} {
		if m, ok := holder.(map[string]any); ok {
			if sr, _ := m["stop_reason"].(string); sr != "" {
				o.stopReason = sr
			}
		}
	}
	blocks, _ := doc["content"].([]any)
	for _, b := range append(blocks, doc["content_block"]) {
		if m, ok := b.(map[string]any); ok && m["type"] == "tool_use" {
			o.sawToolUse = true
		}
	}
	// Track incremental generated payload bytes across Anthropic, OpenAI Chat, and Responses SSE events
	// so interrupted streams leave observable lower-bound output telemetry instead of a zero blind spot.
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

// addUsage keeps the latest positive value of each counter: a stream repeats its counters, and some
// upstreams send zeros until the last event.
func (o *replyObserver) addUsage(raw any) {
	u, ok := raw.(map[string]any)
	if !ok {
		return
	}
	set := func(name string, v any) {
		if n, ok := v.(float64); ok && n > 0 {
			if o.usage == nil {
				o.usage = map[string]int{}
			}
			o.usage[name] = int(n)
		}
	}
	for _, name := range []string{
		"input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens",
		"cached_input_tokens", "prompt_tokens", "completion_tokens",
	} {
		set(name, u[name])
	}
	// Both details are a part of the input count next to them, not an addition to it.
	if d, ok := u["input_tokens_details"].(map[string]any); ok {
		set("cached_input_tokens", d["cached_tokens"])
	}
	if d, ok := u["prompt_tokens_details"].(map[string]any); ok {
		set("cached_tokens", d["cached_tokens"])
	}
}

func (o *replyObserver) shouldTrip() (bool, string) {
	if o.stopReason == "max_tokens" && !o.sawToolUse {
		return true, "thinking_recovery=next_turn_only (max_tokens without tool_use)"
	}
	return false, ""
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
