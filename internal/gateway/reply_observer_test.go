package gateway

import (
	"context"
	"encoding/json"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

// startMeteredGateway serves handler behind a gateway and returns the gateway with its audit log path.
func startMeteredGateway(t *testing.T, deadline time.Time, handler http.HandlerFunc) (*Gateway, string) {
	t.Helper()
	return startMeteredGatewayWithConfig(t, Config{Deadline: deadline}, handler)
}

func startMeteredGatewayWithConfig(t *testing.T, cfg Config, handler http.HandlerFunc) (*Gateway, string) {
	t.Helper()
	up := httptest.NewServer(handler)
	t.Cleanup(up.Close)
	log := filepath.Join(t.TempDir(), "audit.jsonl")
	cfg.Rules = []EgressRule{{Hostnames: []string{"llm.karsi.internal"}, Upstream: up.URL, AllowHTTP: true}}
	cfg.DefaultUpstream = up.URL
	cfg.AuditLogPath = log
	gw, err := Start(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = gw.Close() })
	return gw, log
}

// waitForAudit waits for the audit event of the last request. The gateway writes it after the answer,
// so without this wait the event may be missing, or the event of the next request may come first.
func waitForAudit(t *testing.T, gw *Gateway) {
	t.Helper()
	if !gw.WaitIdle(10 * time.Second) {
		t.Fatal("the gateway still has a request in flight")
	}
}

func lastAudit(t *testing.T, gw *Gateway, log string) AuditEvent {
	t.Helper()
	waitForAudit(t, gw)
	evs, err := ReadAuditLog(log)
	if err != nil || len(evs) == 0 {
		t.Fatalf("audit log: %d events, err=%v", len(evs), err)
	}
	return evs[len(evs)-1]
}

func TestGatewayMetersEveryReplyShape(t *testing.T) {
	const sse, js = "text/event-stream", "application/json"
	for _, tc := range []struct {
		name, path, ctype, body string
		want                    map[string]int
	}{
		{"anthropic stream with usage in the last event", "/v1/messages", sse,
			"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}}\n\n" +
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"input_tokens\":3775,\"cache_read_input_tokens\":32064,\"output_tokens\":22442}}\n\n",
			map[string]int{"input_tokens": 3775, "cache_read_input_tokens": 32064, "output_tokens": 22442}},
		{"anthropic JSON over several lines", "/v1/messages", js,
			"{\n \"type\": \"message\",\n \"usage\": {\"input_tokens\": 5,\n \"output_tokens\": 7}\n}",
			map[string]int{"input_tokens": 5, "output_tokens": 7}},
		{"chat completions stream", "/v1/chat/completions", sse,
			"data: {\"usage\":null}\n\ndata: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\ndata: [DONE]\n\n",
			map[string]int{"prompt_tokens": 100, "completion_tokens": 9, "cached_tokens": 80}},
		{"responses stream with a long last line", "/v1/responses", sse,
			"data: {\"type\":\"response.completed\",\"response\":{\"text\":\"" + strings.Repeat("x", 200<<10) + "\",\"usage\":{\"input_tokens\":100,\"input_tokens_details\":{\"cached_tokens\":60},\"output_tokens\":4}}}\n",
			map[string]int{"input_tokens": 100, "cached_input_tokens": 60, "output_tokens": 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gw, log := startMeteredGateway(t, time.Time{}, func(w http.ResponseWriter, r *http.Request) {
				if enc := r.Header.Get("Accept-Encoding"); enc != "identity" {
					t.Errorf("Accept-Encoding=%q lets the upstream hide the usage", enc)
				}
				w.Header().Set("Content-Type", tc.ctype)
				_, _ = io.WriteString(w, tc.body)
			})
			req, _ := http.NewRequest(http.MethodPost, gw.URL()+tc.path, strings.NewReader(`{"model":"m"}`))
			req.Header.Set("Accept-Encoding", "gzip, br")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			got, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if string(got) != tc.body {
				t.Fatal("the gateway changed the reply")
			}
			ev := lastAudit(t, gw, log)
			if !maps.Equal(ev.Usage, tc.want) || ev.Interrupted || !ev.MeteredGeneration() {
				t.Fatalf("usage=%v interrupted=%v, want %v", ev.Usage, ev.Interrupted, tc.want)
			}
		})
	}
}

// The campaign deadline kills the agent in the middle of a reply. GLM reports its usage only in the last event.
func TestGatewayMarksCutOffRepliesInsteadOfCallingThemFree(t *testing.T) {
	gw, log := startMeteredGateway(t, time.Time{}, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":0}}}\n\n")
		_ = http.NewResponseController(w).Flush()
		<-r.Context().Done()
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, gw.URL()+"/v1/messages", strings.NewReader(`{"model":"m"}`))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	_ = resp.Body.Close()
	if ev := lastAudit(t, gw, log); !ev.Interrupted || len(ev.Usage) != 0 || !ev.MeteredGeneration() {
		t.Fatalf("a cut-off reply must be marked: %+v", ev)
	}
}

func TestGatewayLowersEffortOnlyNearTheDeadline(t *testing.T) {
	for _, tc := range []struct {
		name string
		left time.Duration // of a run of 15 minutes
		seen []time.Duration
		low  bool
	}{
		{"early", 10 * time.Minute, nil, false},
		{"just outside one minute", 65 * time.Second, nil, false},
		{"last minute", 50 * time.Second, nil, true},
		{"slow requests widen the window", 100 * time.Second, []time.Duration{20 * time.Second, 120 * time.Second, 130 * time.Second, 140 * time.Second}, true},
		{"one slow request does not", 100 * time.Second, []time.Duration{5 * time.Second, 6 * time.Second, 7 * time.Second, 8 * time.Second, 300 * time.Second}, false},
		{"never more than a quarter of the run", 4 * time.Minute, []time.Duration{10 * time.Minute}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var sent string
			gw, log := startMeteredGateway(t, time.Now().Add(tc.left), func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				sent = string(b)
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, `{"usage":{"output_tokens":1}}`)
			})
			gw.tail.start = gw.tail.deadline.Add(-15 * time.Minute)
			for _, d := range tc.seen {
				gw.tail.observe(d)
			}
			const body = `{"model":"m","thinking":{"type":"adaptive"},"output_config":{"effort":"high","format":"f"},"messages":[]}`
			resp, err := http.Post(gw.URL()+"/v1/messages", "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			ev := lastAudit(t, gw, log)
			want := body
			if tc.low {
				want = strings.Replace(body, "high", "medium", 1)
			}
			if !sameJSON(t, sent, want) || (ev.Reason == "effort_medium=wall_tail") != tc.low {
				t.Fatalf("reason=%q sent %s, want %s", ev.Reason, sent, want)
			}
			if !tc.low && sent != body {
				t.Fatalf("the request changed outside the window: %s", sent)
			}
		})
	}
}

func sameJSON(t *testing.T, a, b string) bool {
	t.Helper()
	var x, y any
	if json.Unmarshal([]byte(a), &x) != nil || json.Unmarshal([]byte(b), &y) != nil {
		t.Fatalf("not JSON: %s / %s", a, b)
	}
	return reflect.DeepEqual(x, y)
}

// Only the effort changes: the thinking blocks and the context edits that need thinking stay.
func TestTailRequestSurvivesAnUpstreamThatRejectsEffort(t *testing.T) {
	const body = `{"model":"m","thinking":{"type":"adaptive"},"context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"x","signature":"s"},{"type":"text","text":"y"}]}]}`
	lowered := strings.TrimSuffix(body, "}") + `,"output_config":{"effort":"medium"}}`
	for _, rejects := range []bool{false, true} {
		var sent []string
		gw, log := startMeteredGateway(t, time.Now().Add(30*time.Second), func(w http.ResponseWriter, r *http.Request) {
			b, _ := io.ReadAll(r.Body)
			sent = append(sent, string(b))
			if rejects && strings.Contains(string(b), "output_config") {
				http.Error(w, "unknown field output_config", http.StatusBadRequest)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"stop_reason":"end_turn","usage":{"output_tokens":1}}`)
		})
		gw.tail.start = gw.tail.deadline.Add(-15 * time.Minute)
		for range 2 {
			resp, err := http.Post(gw.URL()+"/v1/messages", "application/json", strings.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			if ev := lastAudit(t, gw, log); resp.StatusCode != http.StatusOK || ev.Usage["output_tokens"] != 1 {
				t.Fatalf("rejects=%v: status=%d event=%+v", rejects, resp.StatusCode, ev)
			}
		}
		want := []string{lowered, lowered}
		if rejects { // rejected once, sent again unchanged, and not tried again
			want = []string{lowered, body, body}
		}
		if len(sent) != len(want) {
			t.Fatalf("rejects=%v: sent %q", rejects, sent)
		}
		for i := range want {
			if !sameJSON(t, sent[i], want[i]) {
				t.Fatalf("rejects=%v request %d: sent %s, want %s", rejects, i, sent[i], want[i])
			}
		}
	}
}
