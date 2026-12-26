package gateway

import (
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestGatewayPreservesInboundTraceparentAndRecordsParentSpan(t *testing.T) {
	var seenTraceparent string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenTraceparent = r.Header.Get("traceparent")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer up.Close()

	auditPath := filepath.Join(t.TempDir(), "audit.jsonl")
	gw, err := Start(Config{
		Rules: []EgressRule{{
			Hostnames: []string{"llm.karsi.internal"},
			Upstream:  up.URL,
			AllowHTTP: true,
		}},
		DefaultUpstream: up.URL,
		AuditLogPath:    auditPath,
		CampaignID:      "camp-gw-trace",
	})
	if err != nil {
		t.Fatalf("gateway.Start: %v", err)
	}

	inboundTraceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	inboundSpanID := "00f067aa0ba902b7"
	req, _ := http.NewRequest(http.MethodPost, gw.URL()+"/v1/chat/completions", strings.NewReader(`{}`))
	req.Header.Set("traceparent", "00-"+inboundTraceID+"-"+inboundSpanID+"-01")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		_ = gw.Close()
		t.Fatalf("do request: %v", err)
	}
	_, _ = io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err := gw.Close(); err != nil {
		t.Fatalf("gateway.Close: %v", err)
	}

	outSpan, ok := store.ParseTraceparent(seenTraceparent)
	if !ok || outSpan.TraceID != inboundTraceID || outSpan.SpanID == inboundSpanID {
		t.Fatalf("expected outbound traceparent to preserve trace_id with new child span_id, got %q", seenTraceparent)
	}

	evs, err := ReadAuditLog(auditPath)
	if err != nil {
		t.Fatalf("ReadAuditLog: %v", err)
	}
	if len(evs) != 1 {
		t.Fatalf("expected 1 audit event, got %d", len(evs))
	}
	ev := evs[0]
	if ev.TraceID != inboundTraceID || ev.ParentSpanID != inboundSpanID || ev.SpanID != outSpan.SpanID {
		t.Fatalf("unexpected audit trace linkage: %+v", ev)
	}
}
