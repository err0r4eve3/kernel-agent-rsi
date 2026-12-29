package gateway

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// HeaderInjection replaces an outbound header value outside the sandbox so the
// real API key never enters subprocess environment variables or logs.
// Distilled from Google AX Gateway (docs/manifests.md).
type HeaderInjection struct {
	Header      string `json:"header"`
	Prefix      string `json:"prefix,omitempty"`
	SecretValue string `json:"-"` // never serialized
	SecretEnv   string `json:"secret_env,omitempty"`
}

// EgressRule authorizes outbound requests to specific DNS hostnames and optional header injections.
type EgressRule struct {
	Hostnames []string `json:"hostnames"`
	// Upstream is an operator-configured base URL (e.g. an intranet LiteLLM IP) that
	// requests routed to this rule are sent to. Clients can never redirect injected
	// credentials elsewhere: a client-supplied X-Karsi-Upstream must itself match the rule.
	Upstream       string            `json:"upstream,omitempty"`
	ReplaceHeaders []HeaderInjection `json:"replace_headers,omitempty"`
	// AllowHTTP lets a client-supplied X-Karsi-Upstream use cleartext http for this rule.
	// It never permits downgrading an https Upstream.
	AllowHTTP bool `json:"allow_http,omitempty"`
}

// AuditEvent records redacted egress decisions.
type AuditEvent struct {
	Timestamp    string `json:"timestamp"`
	CampaignID   string `json:"campaign_id,omitempty"`
	SessionID    string `json:"session_id,omitempty"`
	TraceID      string `json:"trace_id,omitempty"`
	SpanID       string `json:"span_id,omitempty"`
	ParentSpanID string `json:"parent_span_id,omitempty"`
	Host         string `json:"host"`
	Method       string `json:"method"`
	Path         string `json:"path"`
	Allowed      bool   `json:"allowed"`
	Status       int    `json:"status"`
	Injected     int    `json:"injected_headers"`
	RoutedModel  string `json:"routed_model,omitempty"`
	ErrorKind    string `json:"error_kind,omitempty"`
	DurationMs   int64  `json:"duration_ms,omitempty"`
	Reason       string `json:"reason,omitempty"`
	// Usage holds the token counts of one generation reply. It is empty when the reply carried none.
	Usage map[string]int `json:"usage,omitempty"`
	// Interrupted marks a generation request that ended before its reply was complete, so its tokens are unknown.
	Interrupted bool `json:"interrupted,omitempty"`
	// LocalHandover marks a synthetic turn-boundary reply served locally to drain a rolling-over session.
	LocalHandover bool `json:"local_handover,omitempty"`
}

// MeteredGeneration reports whether e is an LLM generation request that reached the upstream.
func (e AuditEvent) MeteredGeneration() bool {
	return e.Allowed && !e.LocalHandover && e.Method == http.MethodPost && isLLMGenerationPath(e.Path) && (e.Status == http.StatusOK || e.Interrupted)
}

// ValidateRule enforces Google AX egress rule constraints:
// rejects bare "*", raw IP literals, localhost/*.localhost, and malformed wildcards.
func ValidateRule(r EgressRule) error {
	if len(r.Hostnames) == 0 {
		return fmt.Errorf("egress rule requires at least one hostname")
	}
	for _, raw := range r.Hostnames {
		h := strings.ToLower(strings.TrimSpace(raw))
		if h == "" {
			return fmt.Errorf("hostname must not be empty")
		}
		if h == "*" {
			return fmt.Errorf("bare wildcard \"*\" hostname is forbidden")
		}
		if h == "localhost" || strings.HasSuffix(h, ".localhost") {
			return fmt.Errorf("localhost hostname %q is forbidden", h)
		}
		if ip := net.ParseIP(strings.Trim(h, "[]")); ip != nil {
			return fmt.Errorf("raw IP literal %q is forbidden in egress rules", h)
		}
		if strings.Contains(h, "*") {
			if !strings.HasPrefix(h, "*.") || strings.Count(h, "*") > 1 {
				return fmt.Errorf("invalid wildcard hostname %q (only single leftmost label *.example.com allowed)", h)
			}
			rest := strings.TrimPrefix(h, "*.")
			if rest == "" || rest == "localhost" || strings.HasSuffix(rest, ".localhost") {
				return fmt.Errorf("invalid wildcard target %q", h)
			}
		}
	}
	if r.Upstream != "" {
		if u, err := url.Parse(r.Upstream); err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
			return fmt.Errorf("invalid rule upstream %q", r.Upstream)
		}
	}
	for _, inj := range r.ReplaceHeaders {
		if strings.TrimSpace(inj.Header) == "" {
			return fmt.Errorf("replace_headers entry requires header name")
		}
	}
	return nil
}

// MatchHostname implements AX's single-leftmost-label wildcard matching:
// "*.example.com" matches "api.example.com", not "example.com" or "a.b.example.com".
func MatchHostname(pattern, host string) bool {
	p := strings.ToLower(strings.TrimSpace(pattern))
	h := strings.ToLower(strings.TrimSpace(host))
	if hostOnly, _, err := net.SplitHostPort(h); err == nil {
		h = hostOnly
	}
	if strings.HasPrefix(p, "*.") {
		suffix := strings.TrimPrefix(p, "*.")
		if !strings.HasSuffix(h, "."+suffix) {
			return false
		}
		left := strings.TrimSuffix(h, "."+suffix)
		return left != "" && !strings.Contains(left, ".")
	}
	return p == h
}

// Config configures the local loopback credential-injecting Gateway.
type Config struct {
	Rules            []EgressRule
	DefaultUpstream  string // optional upstream when X-Karsi-Upstream is absent; used only when exactly one rule exists
	PlaceholderToken string // inbound credential headers must equal Prefix+PlaceholderToken; random when empty
	AuditLogPath     string // optional JSONL path where every redacted AuditEvent is persisted
	CampaignID       string // optional campaign attribution tag attached to emitted AuditEvents
	SessionID        string // optional session tag attached to emitted AuditEvents
	Client           *http.Client
	// ResponseHeaderTimeout bounds the wait for upstream response headers (default 30m).
	// Bodies have no hard wall deadline: they are protected by SSEHeartbeatInterval and StreamIdleTimeout.
	ResponseHeaderTimeout time.Duration
	// SSEHeartbeatInterval sets how often the gateway sends `: keepalive\n\n` comments between SSE
	// events while waiting on upstream chunks (default 15s; negative disables).
	SSEHeartbeatInterval time.Duration
	// StreamIdleTimeout bounds silence between consecutive upstream response body chunks (default 10m;
	// negative disables).
	StreamIdleTimeout time.Duration
	// ShouldHandoverOnGeneration is consulted before forwarding a generation POST to the upstream.
	// When it returns true, the gateway answers locally with a clean end-of-turn handover reply so
	// the agent exits without dropping an in-flight upstream connection.
	ShouldHandoverOnGeneration func(ctx context.Context) bool
	// ModelSwitch optionally enables zero-Judge state-driven model switching on outbound
	// LLM generation requests (/v1/messages, /v1/chat/completions, /v1/responses).
	ModelSwitch ModelSwitchConfig
	// Deadline is when the campaign stops its agent. Close to it, /v1/messages requests run with
	// medium effort so that the last reply still arrives. Zero means no deadline.
	Deadline time.Time
}

const (
	// Slow models answer non-stream requests only after generating the whole reply.
	defaultResponseHeaderTimeout = 30 * time.Minute
	defaultSSEHeartbeatInterval  = 15 * time.Second
	defaultStreamIdleTimeout     = 10 * time.Minute
	defaultPreHeaderRetries      = 2
	defaultPreHeaderRetryCap     = 2 * time.Second
	maxLocalRolloverBodyBytes    = 4096
)

func tcpKeepAliveConfig() net.KeepAliveConfig {
	return net.KeepAliveConfig{
		Enable:   true,
		Idle:     15 * time.Second,
		Interval: 10 * time.Second,
		Count:    3,
	}
}

func newLongConnTransport() *http.Transport {
	ka := tcpKeepAliveConfig()
	dialer := &net.Dialer{
		Timeout:         30 * time.Second,
		KeepAlive:       ka.Idle,
		KeepAliveConfig: ka,
	}
	return &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           dialer.DialContext,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          32,
		MaxIdleConnsPerHost:   8,
		IdleConnTimeout:       45 * time.Second,
		TLSHandshakeTimeout:   15 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
	}
}

// Gateway listens on 127.0.0.1:0, blocks non-allowlisted hosts with 403, and injects
// real credentials on authorized egress requests outside the agent sandbox.
type Gateway struct {
	cfg      Config
	listener net.Listener
	server   *http.Server
	client   *http.Client

	recoverNextThinkingTurn atomic.Bool
	drainArmed              atomic.Bool
	rolloverServed          atomic.Bool
	inFlight                atomic.Int64
	tail                    tailWindow
	mu                      sync.Mutex
	lastUsage               map[string]int
}

// InFlight returns the number of active requests currently handled by the gateway.
func (g *Gateway) InFlight() int64 { return g.inFlight.Load() }

// ArmRolloverDrain tells the gateway to answer subsequent generation POSTs with a local handover reply.
func (g *Gateway) ArmRolloverDrain() { g.drainArmed.Store(true) }

// RolloverDrained reports whether a local handover reply has been served and no requests remain in flight.
func (g *Gateway) RolloverDrained() bool {
	return g.rolloverServed.Load() && g.InFlight() == 0
}

// ResetRolloverDrain clears rollover drain state, recovery flag, and cached last-reply usage before a new session starts.
func (g *Gateway) ResetRolloverDrain() {
	g.drainArmed.Store(false)
	g.rolloverServed.Store(false)
	g.recoverNextThinkingTurn.Store(false)
	g.mu.Lock()
	g.lastUsage = nil
	g.mu.Unlock()
}

// LastReplyUsage returns a copy of the token usage from the most recent complete generation reply.
func (g *Gateway) LastReplyUsage() map[string]int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if len(g.lastUsage) == 0 {
		return nil
	}
	return maps.Clone(g.lastUsage)
}

// WaitIdle waits until every request has written its audit record, but at most limit.
func (g *Gateway) WaitIdle(limit time.Duration) bool {
	for end := time.Now().Add(limit); g.InFlight() > 0; time.Sleep(10 * time.Millisecond) {
		if time.Now().After(end) {
			return false
		}
	}
	return true
}

// Start validates rules and starts the loopback gateway listener.
func Start(cfg Config) (*Gateway, error) {
	for i, r := range cfg.Rules {
		if err := ValidateRule(r); err != nil {
			return nil, fmt.Errorf("rule[%d]: %w", i, err)
		}
	}
	if cfg.PlaceholderToken == "" {
		buf := make([]byte, 24)
		if _, err := rand.Read(buf); err != nil {
			return nil, err
		}
		cfg.PlaceholderToken = "karsi-ph-" + hex.EncodeToString(buf)
	}
	// No overall client timeout: it would cut long streams. Dialing and response headers are
	// bounded, and the body uses event-boundary SSE heartbeats + sliding idle protection.
	transport := newLongConnTransport()
	transport.ResponseHeaderTimeout = cfg.ResponseHeaderTimeout
	if transport.ResponseHeaderTimeout <= 0 {
		transport.ResponseHeaderTimeout = defaultResponseHeaderTimeout
	}
	client := &http.Client{Transport: transport}
	if cfg.Client != nil {
		c := *cfg.Client
		client = &c
	}
	// Never follow redirects: Go keeps custom credential headers (x-api-key) on cross-host hops.
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	ka := tcpKeepAliveConfig()
	lc := net.ListenConfig{KeepAlive: ka.Idle, KeepAliveConfig: ka}
	ln, err := lc.Listen(context.Background(), "tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	g := &Gateway{
		cfg:      cfg,
		listener: ln,
		client:   client,
		tail:     tailWindow{start: time.Now(), deadline: cfg.Deadline},
	}
	g.server = &http.Server{
		Handler:           http.HandlerFunc(g.handle),
		ReadHeaderTimeout: 30 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	go func() { _ = g.server.Serve(ln) }()
	return g, nil
}

// URL returns the loopback base URL (http://127.0.0.1:<port>) given to sandboxed subprocesses.
func (g *Gateway) URL() string { return "http://" + g.listener.Addr().String() }

// PlaceholderToken returns the dummy credential value placed in subprocess environments.
func (g *Gateway) PlaceholderToken() string { return g.cfg.PlaceholderToken }

// Close gracefully drains in-flight requests (flushing pending audit records) and shuts down the gateway listener.
func (g *Gateway) Close() error {
	if g == nil || g.server == nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := g.server.Shutdown(ctx); err != nil {
		return g.server.Close()
	}
	return nil
}

func (g *Gateway) record(ev AuditEvent) {
	ev.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	if ev.CampaignID == "" {
		ev.CampaignID = g.cfg.CampaignID
	}
	if ev.SessionID == "" {
		ev.SessionID = g.cfg.SessionID
	}
	g.mu.Lock()
	auditPath := strings.TrimSpace(g.cfg.AuditLogPath)
	if auditPath != "" {
		if b, err := json.Marshal(ev); err == nil {
			_ = os.MkdirAll(filepath.Dir(auditPath), 0o755)
			if f, ferr := os.OpenFile(auditPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600); ferr == nil {
				_, _ = f.Write(append(b, '\n'))
				_ = f.Close()
			}
		}
	}
	g.mu.Unlock()
}

// ReadAuditLog loads persisted redacted AuditEvents from an audit JSONL file.
func ReadAuditLog(path string) ([]AuditEvent, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []AuditEvent
	for _, line := range bytes.Split(b, []byte("\n")) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}
		var ev AuditEvent
		if err := json.Unmarshal(line, &ev); err != nil {
			return out, err
		}
		out = append(out, ev)
	}
	return out, nil
}

func classifyUpstreamHTTPError(status int, bodySample []byte) string {
	low := strings.ToLower(string(bodySample))
	if status == http.StatusTooManyRequests {
		if isHardQuotaExhausted(status, string(bodySample)) {
			return "hard_quota_exhausted"
		}
		return "rate_limited"
	}
	if status == http.StatusBadRequest || status == http.StatusUnprocessableEntity {
		if strings.Contains(low, "invalid_function_arguments") ||
			(strings.Contains(low, "function.arguments") && strings.Contains(low, "json")) ||
			(strings.Contains(low, "tool") && strings.Contains(low, "arguments") && strings.Contains(low, "json")) {
			return "malformed_tool_json"
		}
		if strings.Contains(low, "reasoning") || strings.Contains(low, "thinking") || strings.Contains(low, "unknown parameter") {
			return "unsupported_dialect_param"
		}
		return "bad_request"
	}
	return ""
}

func (g *Gateway) matchRule(host string) *EgressRule {
	for i := range g.cfg.Rules {
		for _, pat := range g.cfg.Rules[i].Hostnames {
			if MatchHostname(pat, host) {
				return &g.cfg.Rules[i]
			}
		}
	}
	return nil
}

func (g *Gateway) handle(w http.ResponseWriter, r *http.Request) {
	reqStart := time.Now()
	g.inFlight.Add(1)
	defer g.inFlight.Add(-1)
	campID := strings.TrimSpace(r.Header.Get("X-Karsi-Campaign"))
	if campID == "" {
		campID = g.cfg.CampaignID
	}
	reqCtx := r.Context()
	if inSpan, ok := store.ParseTraceparent(r.Header.Get("traceparent")); ok {
		reqCtx = store.WithParentSpan(reqCtx, inSpan)
	}
	reqCtx, span := store.StartChildSpan(reqCtx, campID)

	rule, upURL, ruleHost, status, reason := g.route(r)
	if rule == nil {
		g.record(AuditEvent{CampaignID: campID, TraceID: span.TraceID, SpanID: span.SpanID, ParentSpanID: span.ParentSpanID, Host: ruleHost, Method: r.Method, Path: r.URL.Path, Allowed: false, Status: status, DurationMs: time.Since(reqStart).Milliseconds(), Reason: reason})
		http.Error(w, "forbidden: "+reason, status)
		return
	}

	target := *upURL
	target.Path = singleJoiningSlash(upURL.Path, r.URL.Path)
	target.RawQuery = r.URL.RawQuery

	bodyBytes, bodyReader, contentLen, routedModel, isMessagesPath, lowered, switchErr := g.applyModelSwitch(r)
	if switchErr != nil {
		g.record(AuditEvent{CampaignID: campID, TraceID: span.TraceID, SpanID: span.SpanID, ParentSpanID: span.ParentSpanID, Host: ruleHost, Method: r.Method, Path: r.URL.Path, Allowed: false, Status: http.StatusRequestEntityTooLarge, DurationMs: time.Since(reqStart).Milliseconds(), Reason: switchErr.Error()})
		http.Error(w, switchErr.Error(), http.StatusRequestEntityTooLarge)
		return
	}
	if bodyBytes == nil && bodyReader != nil && (r.Method == http.MethodPost || r.Method == http.MethodPut) && r.ContentLength <= maxModelSwitchBodyLen {
		if raw, rerr := io.ReadAll(io.LimitReader(bodyReader, maxModelSwitchBodyLen+1)); rerr == nil {
			if len(raw) <= maxModelSwitchBodyLen {
				_ = r.Body.Close()
				bodyBytes = raw
				bodyReader = bytes.NewReader(raw)
				contentLen = int64(len(raw))
			} else {
				bodyReader = io.MultiReader(bytes.NewReader(raw), bodyReader)
			}
		}
	}

	isGeneration := r.Method == http.MethodPost && isLLMGenerationPath(r.URL.Path)
	upCtx, cancelUpstream := context.WithCancel(reqCtx)
	defer cancelUpstream()
	buildOutReq := func(br io.Reader) (*http.Request, error) {
		req, err := http.NewRequestWithContext(upCtx, r.Method, target.String(), br)
		if err != nil {
			return nil, err
		}
		if contentLen >= 0 {
			req.ContentLength = contentLen
		}
		for k, vals := range r.Header {
			if strings.EqualFold(k, "X-Karsi-Upstream") || strings.EqualFold(k, "X-Karsi-Logical-Host") || strings.EqualFold(k, "Host") {
				continue
			}
			if contentLen >= 0 && strings.EqualFold(k, "Content-Length") {
				continue
			}
			for _, v := range vals {
				req.Header.Add(k, v)
			}
		}
		if isGeneration {
			req.Header.Set("Accept-Encoding", "identity") // a compressed reply would hide its token usage
		}
		req.Header.Set("traceparent", store.FormatTraceparent(span))
		return req, nil
	}

	outReq, err := buildOutReq(bodyReader)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	injected := 0
	injectedHeaders := make(map[string]string)
	for _, inj := range rule.ReplaceHeaders {
		got := outReq.Header.Get(inj.Header)
		if got == "" {
			continue
		}
		want := inj.Prefix + g.cfg.PlaceholderToken
		if subtle.ConstantTimeCompare([]byte(got), []byte(want)) != 1 {
			g.record(AuditEvent{CampaignID: campID, TraceID: span.TraceID, SpanID: span.SpanID, ParentSpanID: span.ParentSpanID, Host: ruleHost, Method: r.Method, Path: r.URL.Path, Allowed: false, Status: http.StatusUnauthorized, DurationMs: time.Since(reqStart).Milliseconds(), Reason: "credential header does not carry the gateway placeholder"})
			http.Error(w, "unauthorized: placeholder token required", http.StatusUnauthorized)
			return
		}
		val := inj.Prefix + inj.SecretValue
		outReq.Header.Set(inj.Header, val)
		injectedHeaders[inj.Header] = val
		injected++
	}

	if isGeneration && (g.drainArmed.Load() || (g.cfg.ShouldHandoverOnGeneration != nil && g.cfg.ShouldHandoverOnGeneration(reqCtx))) {
		g.drainArmed.Store(true)
		g.rolloverServed.Store(true)
		modelName := routedModel
		wantStream := strings.Contains(strings.ToLower(r.Header.Get("Accept")), "text/event-stream")
		if len(bodyBytes) > 0 {
			var meta struct {
				Model  string `json:"model"`
				Stream *bool  `json:"stream"`
			}
			if json.Unmarshal(bodyBytes, &meta) == nil {
				if meta.Stream != nil {
					wantStream = *meta.Stream
				}
				if strings.TrimSpace(meta.Model) != "" {
					modelName = strings.TrimSpace(meta.Model)
				}
			}
		}
		if modelName == "" {
			modelName = "karsi-handover"
		}
		writeLocalRolloverHandover(w, r.URL.Path, modelName, wantStream)
		g.record(AuditEvent{
			CampaignID:    campID,
			SessionID:     r.Header.Get("X-Karsi-Session"),
			TraceID:       span.TraceID,
			SpanID:        span.SpanID,
			ParentSpanID:  span.ParentSpanID,
			Host:          ruleHost,
			Method:        r.Method,
			Path:          r.URL.Path,
			Allowed:       true,
			Status:        http.StatusOK,
			Injected:      injected,
			RoutedModel:   modelName,
			DurationMs:    time.Since(reqStart).Milliseconds(),
			Reason:        "session_rollover_handover",
			LocalHandover: true,
		})
		return
	}

	resend := func(body []byte) (*http.Response, error) {
		var br io.Reader
		if body != nil {
			br, contentLen = bytes.NewReader(body), int64(len(body))
		}
		req, err := buildOutReq(br)
		if err != nil {
			return nil, err
		}
		for k, v := range injectedHeaders {
			req.Header.Set(k, v)
		}
		return g.client.Do(req)
	}
	canReplay := bodyBytes != nil || r.Method == http.MethodGet || r.Method == http.MethodHead
	resp, err := g.client.Do(outReq)
	for retry := 0; retry < defaultPreHeaderRetries && reqCtx.Err() == nil && canReplay; retry++ {
		shouldRetry := false
		delay := time.Duration(200*(1<<retry)) * time.Millisecond
		if err != nil {
			shouldRetry = isTransientPreHeaderErr(err)
		} else if isGeneration && isTransientPreHeaderStatus(resp.StatusCode) {
			shouldRetry = true
			if ra, ok := parseRetryAfter(resp.Header.Get("Retry-After")); ok && ra <= defaultPreHeaderRetryCap {
				delay = ra
			}
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxLocalRolloverBodyBytes))
			_ = resp.Body.Close()
		}
		if !shouldRetry {
			break
		}
		g.client.CloseIdleConnections()
		timer := time.NewTimer(delay)
		select {
		case <-reqCtx.Done():
			timer.Stop()
			if err == nil {
				err = reqCtx.Err()
			}
			goto donePreHeaderRetry
		case <-timer.C:
			resp, err = resend(bodyBytes)
		}
	}
donePreHeaderRetry:
	if err == nil && resp.StatusCode == http.StatusBadRequest && lowered.reason != "" {
		_ = resp.Body.Close()
		if resp, err = resend(lowered.original); err == nil && resp.StatusCode != http.StatusBadRequest {
			g.tail.off.Store(true) // this upstream rejects the effort field; do not try again
		}
		lowered.reason += " rejected with HTTP 400, sent again unchanged"
	}
	if err != nil {
		g.record(AuditEvent{CampaignID: campID, TraceID: span.TraceID, SpanID: span.SpanID, ParentSpanID: span.ParentSpanID, Host: ruleHost, Method: r.Method, Path: r.URL.Path, Allowed: true, Status: http.StatusBadGateway, Injected: injected, RoutedModel: routedModel, DurationMs: time.Since(reqStart).Milliseconds(), Reason: joinReasons(lowered.reason, "upstream request failed: "+redactErr(err)), Interrupted: isGeneration && reqCtx.Err() != nil})
		http.Error(w, "upstream error", http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()
	for k, vals := range resp.Header {
		for _, v := range vals {
			w.Header().Add(k, v)
		}
	}
	w.WriteHeader(resp.StatusCode)
	ev := AuditEvent{
		CampaignID:   campID,
		SessionID:    r.Header.Get("X-Karsi-Session"),
		TraceID:      span.TraceID,
		SpanID:       span.SpanID,
		ParentSpanID: span.ParentSpanID,
		Host:         ruleHost,
		Method:       r.Method,
		Path:         r.URL.Path,
		Allowed:      true,
		Status:       resp.StatusCode,
		Injected:     injected,
		RoutedModel:  routedModel,
		Reason:       lowered.reason,
	}
	respCT := strings.ToLower(resp.Header.Get("Content-Type"))
	isSSE := strings.Contains(respCT, "text/event-stream")
	var tap io.Writer
	var peekBuf bytes.Buffer
	var obs *replyObserver
	if resp.StatusCode >= 400 {
		tap = &cappedWriter{dst: &peekBuf, max: 4096}
	} else if isGeneration && resp.StatusCode == http.StatusOK {
		obs = newReplyObserver(strings.Contains(respCT, "json"))
		tap = obs
	}
	hbInterval := g.cfg.SSEHeartbeatInterval
	if hbInterval == 0 {
		hbInterval = defaultSSEHeartbeatInterval
	}
	idleTimeout := g.cfg.StreamIdleTimeout
	if idleTimeout == 0 {
		idleTimeout = defaultStreamIdleTimeout
	}
	clientGone, err := forwardStreamBody(w, resp.Body, tap, isSSE, hbInterval, idleTimeout, cancelUpstream)
	if obs != nil {
		obs.finish()
		ev.Usage = obs.usage
		ev.Interrupted = err != nil || clientGone || obs.failed
		if !ev.Interrupted && len(obs.usage) > 0 {
			g.mu.Lock()
			g.lastUsage = maps.Clone(obs.usage)
			g.mu.Unlock()
		}
	}
	if err != nil {
		ev.Reason = joinReasons(lowered.reason, "upstream body failed: "+redactErr(err))
		ev.DurationMs = time.Since(reqStart).Milliseconds()
		if resp.StatusCode >= 400 {
			ev.ErrorKind = classifyUpstreamHTTPError(resp.StatusCode, peekBuf.Bytes())
		}
		g.record(ev)
		// Abort the connection so the client cannot mistake a truncated body for a complete one.
		panic(http.ErrAbortHandler)
	}
	ev.DurationMs = time.Since(reqStart).Milliseconds()
	if isMessagesPath && obs != nil && !ev.Interrupted {
		if lowered.reason == "" {
			g.tail.observe(time.Since(reqStart))
		}
		if tripped, why := obs.shouldTrip(); tripped {
			g.recoverNextThinkingTurn.Store(true)
			ev.Reason = joinReasons(ev.Reason, why)
		}
	}
	if resp.StatusCode >= 400 {
		ev.ErrorKind = classifyUpstreamHTTPError(resp.StatusCode, peekBuf.Bytes())
	}
	g.record(ev)
}

type cappedWriter struct {
	dst *bytes.Buffer
	max int
}

func (c *cappedWriter) Write(p []byte) (int, error) {
	total := len(p)
	rem := c.max - c.dst.Len()
	if rem > 0 {
		if len(p) > rem {
			p = p[:rem]
		}
		_, _ = c.dst.Write(p)
	}
	return total, nil
}

func joinReasons(a, b string) string {
	if a == "" || b == "" {
		return a + b
	}
	return a + "; " + b
}

type streamChunk struct {
	data []byte
	err  error
}

func stopAndDrain(t *time.Timer) {
	if t != nil && !t.Stop() {
		select {
		case <-t.C:
		default:
		}
	}
}

func resetTimer(t *time.Timer, d time.Duration) {
	if t == nil || d <= 0 {
		return
	}
	stopAndDrain(t)
	t.Reset(d)
}

func updateSSEBoundary(cur bool, chunk []byte, prevNL *int) bool {
	nl := *prevNL
	for _, b := range chunk {
		if b == '\r' {
			continue
		}
		if b == '\n' {
			nl++
		} else {
			nl = 0
		}
	}
	*prevNL = nl
	if nl >= 2 {
		return true
	}
	if len(chunk) == 0 {
		return cur
	}
	return false
}

// forwardStreamBody copies src to w, flushing each chunk, sending SSE `: keepalive\n\n`
// comments only at event boundaries during silent gaps, and enforcing a sliding idle timeout.
// tap receives only real upstream bytes (never synthetic keepalives).
func forwardStreamBody(w http.ResponseWriter, src io.Reader, tap io.Writer, isSSE bool, hbInterval, idleTimeout time.Duration, cancelUpstream context.CancelFunc) (clientGone bool, err error) {
	rc := http.NewResponseController(w)
	_ = rc.Flush()

	ch := make(chan streamChunk, 4)
	go func() {
		defer close(ch)
		for {
			buf := make([]byte, 32*1024)
			n, rerr := src.Read(buf)
			if n > 0 {
				ch <- streamChunk{data: buf[:n]}
			}
			if rerr != nil {
				ch <- streamChunk{err: rerr}
				return
			}
		}
	}()
	drain := func() {
		if cancelUpstream != nil {
			cancelUpstream()
		}
		for range ch {
		}
	}

	var hbTimer *time.Timer
	var hbCh <-chan time.Time
	if isSSE && hbInterval > 0 {
		hbTimer = time.NewTimer(hbInterval)
		hbCh = hbTimer.C
		defer stopAndDrain(hbTimer)
	}
	var idleTimer *time.Timer
	var idleCh <-chan time.Time
	if idleTimeout > 0 {
		idleTimer = time.NewTimer(idleTimeout)
		idleCh = idleTimer.C
		defer stopAndDrain(idleTimer)
	}

	atSSEBoundary := true
	trailingNL := 2
	for {
		select {
		case pkt, ok := <-ch:
			if !ok {
				return false, nil
			}
			if len(pkt.data) > 0 {
				if tap != nil {
					_, _ = tap.Write(pkt.data)
				}
				if _, werr := w.Write(pkt.data); werr != nil {
					drain()
					return true, nil
				}
				_ = rc.Flush()
				if isSSE {
					atSSEBoundary = updateSSEBoundary(atSSEBoundary, pkt.data, &trailingNL)
				}
				resetTimer(hbTimer, hbInterval)
				resetTimer(idleTimer, idleTimeout)
			}
			if pkt.err != nil {
				if errors.Is(pkt.err, io.EOF) {
					return false, nil
				}
				return false, pkt.err
			}
		case <-hbCh:
			if isSSE && atSSEBoundary {
				if _, werr := w.Write([]byte(": keepalive\n\n")); werr != nil {
					drain()
					return true, nil
				}
				_ = rc.Flush()
			}
			resetTimer(hbTimer, hbInterval)
		case <-idleCh:
			drain()
			return false, fmt.Errorf("upstream stream idle for %s", idleTimeout)
		}
	}
}

func writeLocalRolloverHandover(w http.ResponseWriter, urlPath, modelName string, stream bool) {
	p := strings.ToLower(strings.TrimRight(urlPath, "/"))
	msgID := "msg_karsi_rollover_" + strconv.FormatInt(time.Now().UnixNano(), 10)
	const handoverText = "Rolling over to a fresh session to keep context compact."
	writeSSE := func(lines ...string) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		rc := http.NewResponseController(w)
		for _, ln := range lines {
			_, _ = io.WriteString(w, ln)
		}
		_ = rc.Flush()
	}
	writeJSON := func(v any) {
		b, _ := json.Marshal(v)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(b)
	}
	jsonStr := func(v any) string {
		b, _ := json.Marshal(v)
		return string(b)
	}

	switch {
	case strings.HasSuffix(p, "/messages"):
		if stream {
			writeSSE(
				"event: message_start\ndata: "+jsonStr(map[string]any{
					"type": "message_start",
					"message": map[string]any{
						"id":            msgID,
						"type":          "message",
						"role":          "assistant",
						"model":         modelName,
						"content":       []any{},
						"stop_reason":   nil,
						"stop_sequence": nil,
						"usage":         map[string]any{"input_tokens": 0, "output_tokens": 0},
					},
				})+"\n\n",
				"event: content_block_start\ndata: "+jsonStr(map[string]any{
					"type":          "content_block_start",
					"index":         0,
					"content_block": map[string]any{"type": "text", "text": ""},
				})+"\n\n",
				"event: content_block_delta\ndata: "+jsonStr(map[string]any{
					"type":  "content_block_delta",
					"index": 0,
					"delta": map[string]any{"type": "text_delta", "text": handoverText},
				})+"\n\n",
				"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
				"event: message_delta\ndata: "+jsonStr(map[string]any{
					"type":  "message_delta",
					"delta": map[string]any{"stop_reason": "end_turn", "stop_sequence": nil},
					"usage": map[string]any{"output_tokens": 0},
				})+"\n\n",
				"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
			)
			return
		}
		writeJSON(map[string]any{
			"id":            msgID,
			"type":          "message",
			"role":          "assistant",
			"model":         modelName,
			"content":       []any{map[string]any{"type": "text", "text": handoverText}},
			"stop_reason":   "end_turn",
			"stop_sequence": nil,
			"usage":         map[string]any{"input_tokens": 0, "output_tokens": 0},
		})
	case strings.HasSuffix(p, "/responses"):
		respObj := map[string]any{
			"id":     msgID,
			"object": "response",
			"status": "completed",
			"model":  modelName,
			"output": []any{map[string]any{
				"type":    "message",
				"role":    "assistant",
				"content": []any{map[string]any{"type": "output_text", "text": handoverText}},
			}},
			"usage": map[string]any{"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
		}
		if stream {
			writeSSE(
				"event: response.completed\ndata: " + jsonStr(map[string]any{
					"type":     "response.completed",
					"response": respObj,
				}) + "\n\n",
			)
			return
		}
		writeJSON(respObj)
	default: // /chat/completions
		if stream {
			writeSSE(
				"data: "+jsonStr(map[string]any{
					"id":      msgID,
					"object":  "chat.completion.chunk",
					"model":   modelName,
					"choices": []any{map[string]any{"index": 0, "delta": map[string]any{"role": "assistant", "content": handoverText}, "finish_reason": nil}},
				})+"\n\n",
				"data: "+jsonStr(map[string]any{
					"id":      msgID,
					"object":  "chat.completion.chunk",
					"model":   modelName,
					"choices": []any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": "stop"}},
					"usage":   map[string]any{"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
				})+"\n\n",
				"data: [DONE]\n\n",
			)
			return
		}
		writeJSON(map[string]any{
			"id":     msgID,
			"object": "chat.completion",
			"model":  modelName,
			"choices": []any{map[string]any{
				"index":         0,
				"message":       map[string]any{"role": "assistant", "content": handoverText},
				"finish_reason": "stop",
			}},
			"usage": map[string]any{"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
		})
	}
}

// route picks the egress rule and upstream. Credentials only ever go to (a) the
// allowlisted host itself, or (b) an operator-configured upstream for that rule.
func (g *Gateway) route(r *http.Request) (*EgressRule, *url.URL, string, int, string) {
	logical := strings.TrimSpace(r.Header.Get("X-Karsi-Logical-Host"))
	if rawUp := r.Header.Get("X-Karsi-Upstream"); rawUp != "" {
		upURL, err := url.Parse(rawUp)
		if err != nil || upURL.Host == "" {
			return nil, nil, "", http.StatusBadRequest, "invalid upstream URL"
		}
		if logical != "" && !strings.EqualFold(logical, upURL.Hostname()) && !strings.EqualFold(logical, upURL.Host) {
			return nil, nil, logical, http.StatusForbidden, "logical host must match client-supplied upstream"
		}
		rule := g.matchRule(upURL.Host)
		if rule == nil {
			return nil, nil, upURL.Host, http.StatusForbidden, "host not in gateway allowlist"
		}
		if msg := g.clientUpstreamViolation(rule, upURL); msg != "" {
			return nil, nil, upURL.Host, http.StatusForbidden, msg
		}
		return rule, upURL, upURL.Host, 0, ""
	}
	var defURL *url.URL
	if g.cfg.DefaultUpstream != "" {
		u, err := url.Parse(g.cfg.DefaultUpstream)
		if err != nil || u.Host == "" {
			return nil, nil, "", http.StatusBadRequest, "invalid upstream URL"
		}
		defURL = u
	}
	hasExplicitLogical := logical != ""
	if logical == "" {
		if defURL == nil {
			return nil, nil, "", http.StatusForbidden, "no upstream specified"
		}
		logical = defURL.Host
		if len(g.cfg.Rules) == 1 && len(g.cfg.Rules[0].Hostnames) == 1 && g.cfg.Rules[0].Upstream == g.cfg.DefaultUpstream {
			if g.matchRule(logical) == nil {
				logical = g.cfg.Rules[0].Hostnames[0]
			}
		}
	}
	_ = hasExplicitLogical
	rule := g.matchRule(logical)
	if rule == nil {
		return nil, nil, logical, http.StatusForbidden, "host not in gateway allowlist"
	}
	switch {
	case rule.Upstream != "":
		u, _ := url.Parse(rule.Upstream) // validated in Start
		return rule, u, logical, 0, ""
	case defURL != nil && len(g.cfg.Rules) == 1:
		return rule, defURL, logical, 0, ""
	default:
		return rule, &url.URL{Scheme: "https", Host: logical}, logical, 0, ""
	}
}

// clientUpstreamViolation keeps a client-chosen upstream from weakening the operator's
// transport choice: no https-to-http downgrade and no port other than the rule's Upstream.
func (g *Gateway) clientUpstreamViolation(rule *EgressRule, up *url.URL) string {
	if up.Scheme != "http" && up.Scheme != "https" {
		return "client upstream must use http or https"
	}
	if rule.Upstream != "" {
		ru, err := url.Parse(rule.Upstream)
		if err != nil {
			return "invalid rule upstream"
		}
		if effectivePort(up) != effectivePort(ru) {
			return "client upstream port differs from the rule upstream"
		}
		if up.Scheme == "https" {
			return ""
		}
		if ru.Scheme != "http" {
			return "client upstream may not downgrade the rule upstream to http"
		}
		if !strings.EqualFold(up.Hostname(), ru.Hostname()) && !rule.AllowHTTP {
			return "cleartext http is not allowed for this host"
		}
		return ""
	}
	if up.Scheme == "https" || rule.AllowHTTP {
		return ""
	}
	if len(g.cfg.Rules) == 1 {
		if d, err := url.Parse(g.cfg.DefaultUpstream); err == nil && d.Scheme == "http" &&
			strings.EqualFold(d.Hostname(), up.Hostname()) && effectivePort(d) == effectivePort(up) {
			return ""
		}
	}
	return "cleartext http requires allow_http on the rule"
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
	return strings.Contains(low, "unexpected eof") ||
		strings.Contains(low, "eof") ||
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
