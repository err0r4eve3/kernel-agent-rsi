package gateway

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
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
}

// AuditEvent records redacted egress decisions.
type AuditEvent struct {
	Timestamp string `json:"timestamp"`
	Host      string `json:"host"`
	Method    string `json:"method"`
	Path      string `json:"path"`
	Allowed   bool   `json:"allowed"`
	Status    int    `json:"status"`
	Injected  int    `json:"injected_headers"`
	Reason    string `json:"reason,omitempty"`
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
	Client           *http.Client
}

// Gateway listens on 127.0.0.1:0, blocks non-allowlisted hosts with 403, and injects
// real credentials on authorized egress requests outside the agent sandbox.
type Gateway struct {
	cfg      Config
	listener net.Listener
	server   *http.Server
	client   *http.Client

	mu     sync.Mutex
	events []AuditEvent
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
	client := &http.Client{Timeout: 60 * time.Second}
	if cfg.Client != nil {
		c := *cfg.Client
		client = &c
	}
	// Never follow redirects: Go keeps custom credential headers (x-api-key) on cross-host hops.
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	g := &Gateway{
		cfg:      cfg,
		listener: ln,
		client:   client,
	}
	g.server = &http.Server{Handler: http.HandlerFunc(g.handle)}
	go func() { _ = g.server.Serve(ln) }()
	return g, nil
}

// URL returns the loopback base URL (http://127.0.0.1:<port>) given to sandboxed subprocesses.
func (g *Gateway) URL() string { return "http://" + g.listener.Addr().String() }

// PlaceholderToken returns the dummy credential value placed in subprocess environments.
func (g *Gateway) PlaceholderToken() string { return g.cfg.PlaceholderToken }

// AuditEvents returns a copy of all redacted audit records.
func (g *Gateway) AuditEvents() []AuditEvent {
	g.mu.Lock()
	defer g.mu.Unlock()
	out := make([]AuditEvent, len(g.events))
	copy(out, g.events)
	return out
}

// Close shuts down the gateway listener.
func (g *Gateway) Close() error {
	if g == nil || g.server == nil {
		return nil
	}
	return g.server.Close()
}

func (g *Gateway) record(ev AuditEvent) {
	ev.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	g.mu.Lock()
	g.events = append(g.events, ev)
	g.mu.Unlock()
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
	rule, upURL, ruleHost, status, reason := g.route(r)
	if rule == nil {
		g.record(AuditEvent{Host: ruleHost, Method: r.Method, Path: r.URL.Path, Allowed: false, Status: status, Reason: reason})
		http.Error(w, "forbidden: "+reason, status)
		return
	}

	target := *upURL
	target.Path = singleJoiningSlash(upURL.Path, r.URL.Path)
	target.RawQuery = r.URL.RawQuery

	outReq, err := http.NewRequestWithContext(r.Context(), r.Method, target.String(), r.Body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	for k, vals := range r.Header {
		if strings.EqualFold(k, "X-Karsi-Upstream") || strings.EqualFold(k, "X-Karsi-Logical-Host") || strings.EqualFold(k, "Host") {
			continue
		}
		for _, v := range vals {
			outReq.Header.Add(k, v)
		}
	}

	injected := 0
	for _, inj := range rule.ReplaceHeaders {
		got := outReq.Header.Get(inj.Header)
		if got == "" {
			continue
		}
		want := inj.Prefix + g.cfg.PlaceholderToken
		if subtle.ConstantTimeCompare([]byte(got), []byte(want)) != 1 {
			g.record(AuditEvent{Host: ruleHost, Method: r.Method, Path: r.URL.Path, Allowed: false, Status: http.StatusUnauthorized, Reason: "credential header does not carry the gateway placeholder"})
			http.Error(w, "unauthorized: placeholder token required", http.StatusUnauthorized)
			return
		}
		outReq.Header.Set(inj.Header, inj.Prefix+inj.SecretValue)
		injected++
	}

	resp, err := g.client.Do(outReq)
	if err != nil {
		g.record(AuditEvent{Host: ruleHost, Method: r.Method, Path: r.URL.Path, Allowed: true, Status: http.StatusBadGateway, Injected: injected, Reason: "upstream request failed: " + redactErr(err)})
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
	_, _ = io.Copy(w, resp.Body)
	g.record(AuditEvent{Host: ruleHost, Method: r.Method, Path: r.URL.Path, Allowed: true, Status: resp.StatusCode, Injected: injected})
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
	if logical == "" {
		if defURL == nil {
			return nil, nil, "", http.StatusForbidden, "no upstream specified"
		}
		logical = defURL.Host
	}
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

// redactErr drops the request URL (which may carry query-string secrets) from client errors.
func redactErr(err error) string {
	var ue *url.Error
	if errors.As(err, &ue) {
		return ue.Op + ": " + ue.Err.Error()
	}
	return err.Error()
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
