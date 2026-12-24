package relay

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func TestRelayWebStripsURLQuerySecretsFromOriginAndErrors(t *testing.T) {
	q := Queue{Path: filepath.Join(t.TempDir(), "advice.json")}
	srv := &Server{Digest: DigestInput{Queue: q}}
	h := srv.Handler()

	secret := "AIzaRelayQueryTokenSecret555"
	body, _ := json.Marshal(map[string]string{
		"Text":   "### Card: Vec4 Load\n- Family: memory_bandwidth\n- Hypothesis: Load float4\n- Edit: use float4\n",
		"Origin": "https://advisor.example.com/session?api_key=" + secret + "#top",
	})
	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1/api/enqueue", bytes.NewReader(body))
	req.Host = "127.0.0.1"
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	cards, err := q.Load()
	if err != nil {
		t.Fatalf("Queue.Load: %v", err)
	}
	for _, c := range cards {
		if strings.Contains(c.Origin, secret) || strings.Contains(c.Origin, "?") {
			t.Fatalf("relay stored unredacted URL query in card origin: %q", c.Origin)
		}
	}

	// Verify reply() redacts embedded URL query strings from error payloads.
	errRec := httptest.NewRecorder()
	reply(errRec, nil, relayErr("upstream failed calling https://llm.example.com/v1/chat?token="+secret))
	if strings.Contains(errRec.Body.String(), secret) {
		t.Fatalf("relay error reply leaked query token: %s", errRec.Body.String())
	}
}
