package gateway

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type failingRoundTripper struct{}

func (failingRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	return nil, errors.New("dial tcp 127.0.0.1:1: connection refused while calling " + req.URL.String())
}

func TestGatewayURLQuerySecretNeverLeaksOnTransportFailure(t *testing.T) {
	secret := "AIzaSyTestQueryKey987654321"
	rawBase := "https://user:pass123@api.example.com/v1?key=" + secret + "&api-version=2026-12#frag"

	if got := RedactURL(rawBase); strings.Contains(got, secret) || strings.Contains(got, "pass123") || strings.Contains(got, "?") {
		t.Fatalf("RedactURL leaked query or userinfo: %q", got)
	}

	tracePath := filepath.Join(t.TempDir(), "llm_trace.jsonl")
	client := &LLMClient{
		HTTPClient: &http.Client{Transport: failingRoundTripper{}},
		TracePath:  tracePath,
		Roles: map[string]RoleProfile{
			"executor": {
				Name:       "executor",
				BaseURL:    rawBase,
				Model:      "test-model",
				MaxRetries: -1, // 0 retries for instant test
				Timeout:    2 * time.Second,
			},
		},
	}

	_, err := client.Chat(context.Background(), ChatRequest{
		Role:     "executor",
		Messages: []Message{{Role: "user", Content: "hi"}},
	})
	if err == nil {
		t.Fatal("expected transport error")
	}
	if strings.Contains(err.Error(), secret) || strings.Contains(err.Error(), "pass123") {
		t.Fatalf("Chat error leaked URL secret: %v", err)
	}

	// Check TracePath JSONL
	traceRaw, rerr := os.ReadFile(tracePath)
	if rerr != nil {
		t.Fatalf("read trace file: %v", rerr)
	}
	if strings.Contains(string(traceRaw), secret) || strings.Contains(string(traceRaw), "pass123") {
		t.Fatalf("trace JSONL leaked URL secret: %s", string(traceRaw))
	}

}
