package gateway

import (
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func TestEgressRuleValidationAndMatching(t *testing.T) {
	badRules := []EgressRule{
		{Hostnames: []string{"*"}},
		{Hostnames: []string{"127.0.0.1"}},
		{Hostnames: []string{"localhost"}},
		{Hostnames: []string{"sub.localhost"}},
		{Hostnames: []string{"a.*.example.com"}},
	}
	for _, br := range badRules {
		if err := ValidateRule(br); err == nil {
			t.Fatalf("expected invalid rule rejected: %+v", br)
		}
	}

	good := EgressRule{Hostnames: []string{"api.example.com", "*.llm.internal"}}
	if err := ValidateRule(good); err != nil {
		t.Fatalf("expected valid rule, got %v", err)
	}
	if !MatchHostname("*.llm.internal", "glm.llm.internal:443") {
		t.Fatal("expected single leftmost label wildcard match")
	}
	if MatchHostname("*.llm.internal", "llm.internal") || MatchHostname("*.llm.internal", "a.b.llm.internal") {
		t.Fatal("wildcard must only match single leftmost label")
	}
}

func TestGatewayCredentialInjectionAndBlock(t *testing.T) {
	realSecret := "demo-" + "injected-token-value"
	var gotAuth string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer upstream.Close()

	auditPath := filepath.Join(t.TempDir(), "audit.jsonl")
	gw, err := Start(Config{
		AuditLogPath:     auditPath,
		DefaultUpstream:  upstream.URL,
		PlaceholderToken: "placeholder",
		Rules: []EgressRule{
			{
				Hostnames: []string{"api.llm.example"},
				ReplaceHeaders: []HeaderInjection{
					{Header: "Authorization", Prefix: "Bearer ", SecretValue: realSecret},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer gw.Close()

	// Allowed logical host with placeholder token -> upstream receives real token.
	req, _ := http.NewRequest(http.MethodPost, gw.URL()+"/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set("X-Karsi-Logical-Host", "api.llm.example")
	req.Header.Set("Authorization", "Bearer "+gw.PlaceholderToken())
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("authorized request: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}
	if gotAuth != "Bearer "+realSecret {
		t.Fatalf("expected upstream to receive injected token, got %q", gotAuth)
	}

	// Non-allowlisted host must be blocked with 403.
	badReq, _ := http.NewRequest(http.MethodGet, gw.URL()+"/leak", nil)
	badReq.Header.Set("X-Karsi-Logical-Host", "evil.example.org")
	badResp, err := http.DefaultClient.Do(badReq)
	if err != nil {
		t.Fatalf("blocked request: %v", err)
	}
	badResp.Body.Close()
	if badResp.StatusCode != http.StatusForbidden {
		t.Fatalf("expected 403 for disallowed host, got %d", badResp.StatusCode)
	}

	// Audit log must never contain the real secret.
	auditJSON, err := os.ReadFile(auditPath)
	if err != nil || len(auditJSON) == 0 {
		t.Fatalf("expected a persisted audit log, got %d bytes err=%v", len(auditJSON), err)
	}
	if strings.Contains(string(auditJSON), realSecret) {
		t.Fatalf("real secret leaked into audit log: %s", auditJSON)
	}
}

// Regression (review 2026-12-22): a client must not steer injected credentials to an
// arbitrary host by pairing an allowlisted X-Karsi-Logical-Host with a foreign X-Karsi-Upstream.
func TestGatewayRejectsUpstreamSpoofAndBadPlaceholder(t *testing.T) {
	realSecret := "demo-" + "spoof-secret"
	var evilGot, goodGot string
	evil := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		evilGot = r.Header.Get("Authorization")
	}))
	defer evil.Close()
	good := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		goodGot = r.Header.Get("Authorization")
		if r.URL.Path == "/redirect" {
			http.Redirect(w, r, evil.URL+"/stolen", http.StatusFound)
		}
	}))
	defer good.Close()

	gw, err := Start(Config{Rules: []EgressRule{
		{Hostnames: []string{"api.llm.example"}, Upstream: good.URL,
			ReplaceHeaders: []HeaderInjection{{Header: "Authorization", Prefix: "Bearer ", SecretValue: realSecret}}},
		{Hostnames: []string{"other.example"}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	defer gw.Close()
	if gw.PlaceholderToken() == "" || gw.PlaceholderToken() == "karsi-placeholder" {
		t.Fatalf("expected random placeholder, got %q", gw.PlaceholderToken())
	}
	do := func(hdr map[string]string, path string) int {
		req, _ := http.NewRequest(http.MethodGet, gw.URL()+path, nil)
		for k, v := range hdr {
			req.Header.Set(k, v)
		}
		noFollow := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
		resp, err := noFollow.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	auth := "Bearer " + gw.PlaceholderToken()

	if st := do(map[string]string{"X-Karsi-Upstream": evil.URL, "X-Karsi-Logical-Host": "api.llm.example", "Authorization": auth}, "/x"); st != http.StatusForbidden {
		t.Fatalf("spoofed upstream: want 403, got %d", st)
	}
	if st := do(map[string]string{"X-Karsi-Logical-Host": "api.llm.example", "Authorization": "Bearer guessed"}, "/x"); st != http.StatusUnauthorized {
		t.Fatalf("wrong placeholder: want 401, got %d", st)
	}
	if st := do(map[string]string{"X-Karsi-Logical-Host": "api.llm.example", "Authorization": auth}, "/ok"); st != http.StatusOK || goodGot != "Bearer "+realSecret {
		t.Fatalf("rule upstream: status %d auth %q", st, goodGot)
	}
	if st := do(map[string]string{"X-Karsi-Logical-Host": "api.llm.example", "Authorization": auth}, "/redirect"); st != http.StatusFound {
		t.Fatalf("redirect must be returned, not followed: got %d", st)
	}
	if evilGot != "" {
		t.Fatalf("secret reached non-allowlisted host: %q", evilGot)
	}
}

func TestGatewayRetriesOnceOnTransientPreHeaderEOF(t *testing.T) {
	var attempts atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := attempts.Add(1)
		body, _ := io.ReadAll(r.Body)
		if n == 1 {
			if hj, ok := w.(http.Hijacker); ok {
				if conn, _, err := hj.Hijack(); err == nil {
					_ = conn.Close()
					return
				}
			}
		}
		if string(body) != `{"model":"glm-5.3","messages":[]}` {
			http.Error(w, "bad body on retry: "+string(body), http.StatusBadRequest)
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer upstream.Close()

	gw, err := Start(Config{
		DefaultUpstream: upstream.URL,
		Rules: []EgressRule{
			{Hostnames: []string{"api.llm.example"}, Upstream: upstream.URL, AllowHTTP: true},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer gw.Close()

	req, _ := http.NewRequest(http.MethodPost, gw.URL()+"/v1/messages", strings.NewReader(`{"model":"glm-5.3","messages":[]}`))
	req.Header.Set("X-Karsi-Logical-Host", "api.llm.example")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("request failed: %v", err)
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK || attempts.Load() != 2 {
		t.Fatalf("want 200 after 2 attempts, got status=%d attempts=%d body=%s", resp.StatusCode, attempts.Load(), respBody)
	}
}
