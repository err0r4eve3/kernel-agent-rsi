package gateway

import (
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestGatewayPersistsAuditLogAndClassifiesUpstreamErrors(t *testing.T) {
	t.Parallel()
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/bad-tool":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"code":"invalid_function_arguments","message":"tool arguments invalid json"}}`))
		case "/v1/bad-param":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"unknown parameter reasoning_effort"}}`))
		case "/v1/quota":
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = w.Write([]byte(`{"error":{"code":"insufficient_quota","message":"You exceeded your current quota, check billing"}}`))
		default:
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
		}
	}))
	defer up.Close()

	auditPath := filepath.Join(t.TempDir(), "sessions", "gateway_audit.jsonl")
	const realSecret = "dummy-upstream-credential-val"
	gw, err := Start(Config{
		Rules: []EgressRule{{
			Hostnames: []string{"api.example.com"},
			Upstream:  up.URL,
			AllowHTTP: true,
			ReplaceHeaders: []HeaderInjection{{
				Header:      "Authorization",
				Prefix:      "Bearer ",
				SecretValue: realSecret,
			}},
		}},
		DefaultUpstream:  up.URL,
		PlaceholderToken: "ph-tok-123",
		AuditLogPath:     auditPath,
		CampaignID:       "camp-gw",
	})
	if err != nil {
		t.Fatalf("Start gateway: %v", err)
	}
	defer gw.Close()

	for _, p := range []string{"/v1/ok", "/v1/bad-tool", "/v1/bad-param", "/v1/quota"} {
		req, _ := http.NewRequest(http.MethodPost, gw.URL()+p, strings.NewReader(`{}`))
		req.Header.Set("Authorization", "Bearer ph-tok-123")
		req.Header.Set("X-Karsi-Logical-Host", "api.example.com")
		req.Header.Set("X-Karsi-Session", "sess-1")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("POST %s: %v", p, err)
		}
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		waitForAudit(t, gw)
	}
	_ = gw.Close()

	evs, err := ReadAuditLog(auditPath)
	if err != nil || len(evs) != 4 {
		t.Fatalf("ReadAuditLog expected 4 events, got len=%d err=%v", len(evs), err)
	}
	if evs[0].CampaignID != "camp-gw" || evs[0].SessionID != "sess-1" || evs[0].Injected != 1 {
		t.Fatalf("unexpected ok event metadata: %+v", evs[0])
	}
	if evs[1].ErrorKind != "malformed_tool_json" {
		t.Fatalf("expected malformed_tool_json, got %+v", evs[1])
	}
	if evs[2].ErrorKind != "unsupported_dialect_param" {
		t.Fatalf("expected unsupported_dialect_param, got %+v", evs[2])
	}
	if evs[3].ErrorKind != "hard_quota_exhausted" {
		t.Fatalf("expected hard_quota_exhausted, got %+v", evs[3])
	}
}

func TestGatewayReportsALostAuditLog(t *testing.T) {
	t.Parallel()
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, `{}`) }))
	defer up.Close()
	blocked := filepath.Join(t.TempDir(), "sessions")
	if err := os.WriteFile(blocked, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	gw, err := Start(Config{
		Rules:            []EgressRule{{Hostnames: []string{"api.example.com"}, Upstream: up.URL, AllowHTTP: true}},
		DefaultUpstream:  up.URL,
		PlaceholderToken: "ph-tok-123",
		AuditLogPath:     filepath.Join(blocked, "gateway_audit.jsonl"),
	})
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.Post(gw.URL()+"/v1/ok", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if err := gw.Close(); err == nil || !strings.Contains(err.Error(), "audit log") {
		t.Fatalf("Close() = %v, want the lost audit log", err)
	}
}
