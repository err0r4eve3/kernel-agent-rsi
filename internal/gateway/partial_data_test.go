package gateway

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// A killed process or a full disk leaves half a line. The records around it must stay readable,
// and the damage must still be reported.
func TestAuditLogKeepsRecordsAroundADamagedLine(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "audit.jsonl")
	if err := appendAudit(path, AuditEvent{Path: "/first"}); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString(`{"campaign_id":"cut`); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"/second", "/third"} {
		if err := appendAudit(path, AuditEvent{Path: p}); err != nil {
			t.Fatal(err)
		}
	}
	evs, err := ReadAuditLog(path)
	if err == nil {
		t.Error("the damaged line was not reported")
	}
	var got []string
	for _, ev := range evs {
		got = append(got, ev.Path)
	}
	if strings.Join(got, " ") != "/first /second /third" {
		t.Fatalf("records = %q", got)
	}
}

// Half a request must not reach the model: the upstream would see a complete but wrong body.
func TestGatewayDoesNotForwardATruncatedRequest(t *testing.T) {
	t.Parallel()
	for _, path := range []string{"/v1/messages", "/v1/files"} {
		t.Run(path, func(t *testing.T) {
			t.Parallel()
			var hits atomic.Int32
			gw, log := startMeteredGateway(t, time.Time{}, func(w http.ResponseWriter, r *http.Request) {
				hits.Add(1)
				_, _ = io.Copy(io.Discard, r.Body)
				_, _ = io.WriteString(w, `{}`)
			})
			conn, err := net.Dial("tcp", strings.TrimPrefix(gw.URL(), "http://"))
			if err != nil {
				t.Fatal(err)
			}
			defer conn.Close()
			// The second chunk size is not a number, so the body ends in a read error.
			_, _ = fmt.Fprintf(conn, "POST %s HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"a\":\r\nzz\r\n", path)
			_ = conn.SetReadDeadline(time.Now().Add(10 * time.Second))
			reply, _ := io.ReadAll(conn)
			if n := hits.Load(); n != 0 {
				t.Errorf("the upstream got %d request(s)", n)
			}
			if !strings.HasPrefix(string(reply), "HTTP/1.1 400") {
				t.Errorf("reply = %q, want HTTP 400", reply)
			}
			if ev := lastAudit(t, gw, log); ev.Status != http.StatusBadRequest || ev.Allowed {
				t.Errorf("audit = %+v", ev)
			}
		})
	}
}

// Only a successful resend proves that the upstream rejects the added field. A 503 proves nothing,
// and giving up the field would hide the token count of every later reply.
func TestGatewayKeepsStreamOptionsAfterAnInconclusiveResend(t *testing.T) {
	t.Parallel()
	var withOptions, hits atomic.Int32
	gw, _ := startMeteredGateway(t, time.Time{}, func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), "stream_options") {
			withOptions.Add(1)
		}
		switch hits.Add(1) {
		case 1:
			http.Error(w, "bad request", http.StatusBadRequest)
		case 2:
			http.Error(w, "overloaded", http.StatusServiceUnavailable)
		default:
			_, _ = io.WriteString(w, `{}`)
		}
	})
	for range 2 {
		resp, err := http.Post(gw.URL()+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m","stream":true,"messages":[]}`))
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
	}
	if withOptions.Load() != 2 {
		t.Fatalf("%d of 2 requests asked for the token count", withOptions.Load())
	}
}

func TestStreamWithADamagedEventIsRetried(t *testing.T) {
	t.Parallel()
	var hits atomic.Int32
	cut := send(halfChunk, "data: {\"choices\":[{\"delta\":{\"content\":\"LOST\n\n", "data: [DONE]\n\n")
	good := send(": note\n\n", "data: ping\n\n", "data: {\"choices\":[{\"delta\":{\"content\":\"full\"},\"finish_reason\":\"stop\"}]}\n\n")
	srv := sseServer(t, &hits, cut, good)
	resp, err := streamClient(srv.URL).Chat(context.Background(), pingReq)
	if err != nil || resp.Content != "full" || hits.Load() != 2 {
		t.Fatalf("err=%v content=%q hits=%d", err, resp.Content, hits.Load())
	}
}
