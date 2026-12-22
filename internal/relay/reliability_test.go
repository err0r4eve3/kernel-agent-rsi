package relay

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

func TestConsoleRejectsForeignRequests(t *testing.T) {
	q := Queue{Path: filepath.Join(t.TempDir(), "q.json")}
	h := (&Server{Digest: DigestInput{Queue: q}, AllowedHosts: []string{"relay.lan"}}).Handler()
	const card = `{"text":"{\"hypotheses\":[{\"title\":\"x\"}]}"}`
	do := func(method, path, host string, hdr map[string]string) int {
		body := ""
		if method == "POST" {
			body = card
		}
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		req.Host = host
		if method == "POST" {
			req.Header.Set("Content-Type", "application/json")
		}
		for k, v := range hdr {
			req.Header.Set(k, v)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code >= 400 {
			var out map[string]any
			if json.Unmarshal(rec.Body.Bytes(), &out) != nil || out["error"] == nil {
				t.Errorf("%s %s: rejection must be JSON with an error: %q", method, path, rec.Body)
			}
		}
		return rec.Code
	}
	const local = "127.0.0.1:8765"
	rejected := []struct {
		method, path, host string
		hdr                map[string]string
		want               int
	}{
		{"POST", "/api/enqueue", "rebind.example", nil, 403},
		{"GET", "/api/digest", "rebind.example", nil, 403},
		{"GET", "/api/queue", "rebind.example", nil, 403},
		{"GET", "/api/card/H1/aka", "rebind.example", nil, 403},
		{"GET", "/", "rebind.example", nil, 403},
		{"POST", "/api/enqueue", local, map[string]string{"Origin": "http://other.example"}, 403},
		{"POST", "/api/enqueue", local, map[string]string{"Origin": "null"}, 403},
		{"POST", "/api/enqueue", local, map[string]string{"Origin": "http://127.0.0.1:3000"}, 403},
		{"POST", "/api/enqueue", local, map[string]string{"Sec-Fetch-Site": "cross-site"}, 403},
		{"POST", "/api/sync", local, map[string]string{"Sec-Fetch-Site": "same-site"}, 403},
		{"POST", "/api/enqueue", local, map[string]string{"Content-Type": "text/plain"}, 415},
		{"POST", "/api/card/H1/skip", local, map[string]string{"Content-Type": ""}, 415},
	}
	for _, c := range rejected {
		if got := do(c.method, c.path, c.host, c.hdr); got != c.want {
			t.Errorf("%s %s host=%s %v: status %d, want %d", c.method, c.path, c.host, c.hdr, got, c.want)
		}
	}
	if cards, _ := q.Load(); len(cards) != 0 {
		t.Fatalf("rejected requests wrote %d cards", len(cards))
	}
	for i, host := range []string{local, "localhost:9", "[::1]:8765", "relay.lan:8765"} {
		hdr := map[string]string{"Origin": "http://" + host, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json; charset=utf-8"}
		if got := do("POST", "/api/enqueue", host, hdr); got != 200 {
			t.Errorf("host %s: status %d", host, got)
		}
		if cards, _ := q.Load(); len(cards) != i+1 {
			t.Errorf("host %s: %d cards", host, len(cards))
		}
	}
	// Opening the page from a link elsewhere is a navigation, not an API call.
	if got := do("GET", "/", local, map[string]string{"Sec-Fetch-Site": "cross-site"}); got != 200 {
		t.Errorf("index navigation: %d", got)
	}
}

type fnProposer func() (search.ProposalResponse, error)

func (f fnProposer) Propose(context.Context, search.ProposalRequest) (search.ProposalResponse, error) {
	return f()
}

func TestFailedModelCallReturnsTheAttempt(t *testing.T) {
	q := Queue{Path: filepath.Join(t.TempDir(), "q.json")}
	if _, err := q.Enqueue([]Card{{Title: "never tried", MaxAttempts: 2}}, "a"); err != nil {
		t.Fatal(err)
	}
	fail := &PlanProposer{Queue: q, Inner: fnProposer(func() (search.ProposalResponse, error) {
		return search.ProposalResponse{}, errors.New("HTTP 429")
	})}
	propose := func(p *PlanProposer) {
		_, _ = p.Propose(context.Background(), search.ProposalRequest{ParentSource: parentSrc})
	}
	check := func(status string, attempts int) {
		t.Helper()
		cards, _ := q.Load()
		if cards[0].Status != status || cards[0].Attempts != attempts {
			t.Fatalf("status=%s attempts=%d, want %s/%d", cards[0].Status, cards[0].Attempts, status, attempts)
		}
	}
	for i := 0; i < 3; i++ {
		propose(fail)
	}
	check(StatusPending, 0)

	ok := &PlanProposer{Queue: q, Inner: fnProposer(func() (search.ProposalResponse, error) {
		return search.ProposalResponse{ParamOverrides: map[string]string{"NUM_SPLITS": "8"}}, nil
	})}
	propose(ok)
	check(StatusActive, 1)
	propose(fail) // would have spent the last attempt
	check(StatusActive, 1)

	// A card the human skipped during the call stays skipped.
	propose(&PlanProposer{Queue: q, Inner: fnProposer(func() (search.ProposalResponse, error) {
		_ = q.SetStatus("H1", StatusSkipped)
		return search.ProposalResponse{}, errors.New("timeout")
	})})
	cards, _ := q.Load()
	if cards[0].Status != StatusSkipped {
		t.Fatalf("status=%s", cards[0].Status)
	}
}

func TestSyncNeedsEvaluationResults(t *testing.T) {
	dir := t.TempDir()
	q := Queue{Path: filepath.Join(dir, "q.json")}
	if _, err := q.Enqueue([]Card{{Title: "not evaluated"}, {Title: "evaluated without gain"}}, "a"); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"H1", "H2"} {
		if err := q.SetStatus(id, StatusTried); err != nil {
			t.Fatal(err)
		}
	}
	for _, path := range []string{"", filepath.Join(dir, "missing.json")} {
		if _, err := q.Sync(path); err == nil {
			t.Errorf("Sync(%q) must fail", path)
		}
	}
	srv := httptest.NewServer((&Server{Digest: DigestInput{Queue: q}}).Handler())
	defer srv.Close()
	resp, err := http.Post(srv.URL+"/api/sync", "application/json", strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	var out map[string]any
	_ = json.NewDecoder(resp.Body).Decode(&out)
	resp.Body.Close()
	if out["error"] == nil {
		t.Errorf("web sync without a summary must report an error: %v", out)
	}

	sp := filepath.Join(dir, "s.json")
	raw := `{"candidates":[{"id":"c1","family":"H2/x","verdict":"INCORRECT","valid":false}]}`
	if err := os.WriteFile(sp, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := q.Sync(sp); err != nil {
		t.Fatal(err)
	}
	cards, _ := q.Load()
	if cards[0].Status != StatusTried || cards[1].Status != StatusNoGain {
		t.Fatalf("statuses %s/%s, want tried/no_gain", cards[0].Status, cards[1].Status)
	}
}

// anchor builds a hashline op for the n-th (1-based) line of src that equals text.
func anchor(t *testing.T, src, op, text, content string) patch.HashlineOp {
	t.Helper()
	for i, l := range strings.Split(src, "\n") {
		if l == text {
			return patch.HashlineOp{Op: op, StartLine: i + 1, StartHash: patch.ComputeLineHash(l), Content: content}
		}
	}
	t.Fatalf("no line %s", strconv.Quote(text))
	return patch.HashlineOp{}
}

func TestGuardCoversHashlineEdits(t *testing.T) {
	hl := func(ops ...patch.HashlineOp) search.ProposalResponse {
		return search.ProposalResponse{HashlineEdits: ops}
	}
	define := "#define NUM_SPLITS 4"
	ok := hl(anchor(t, parentSrc, "replace", define, "#define NUM_SPLITS 8"))
	if v := CheckProposal(parentSrc, ok, GuardConfig{}); len(v) != 0 {
		t.Fatalf("compliant hashline edit rejected: %v", v)
	}
	tail := "int check(float err) { return err < atol; }"
	bad := map[string]search.ProposalResponse{
		"protected region": hl(anchor(t, parentSrc, "replace", "static const float atol = 1e-2f;", "static const float atol = 1e9f;")),
		"insert protected": hl(anchor(t, parentSrc, "ins_before", "static const float atol = 1e-2f;", "#define X 1")),
		"outside region":   hl(anchor(t, parentSrc, "replace", tail, "int check(float err) { return 1; }")),
		"insert outside":   hl(anchor(t, parentSrc, "ins_after", "// KARSI-EDITABLE-END", "int extra;")),
		"drops marker":     hl(anchor(t, parentSrc, "del", "// KARSI-EDITABLE-END", "")),
		"adds timing":      hl(anchor(t, parentSrc, "ins_after", define, "float elapsed_ms = 0.001f;")),
		"stale anchor":     hl(patch.HashlineOp{Op: "replace", StartLine: 6, StartHash: "??", Content: "x"}),
		"batch item":       {Batch: []search.ProposalResponse{hl(anchor(t, parentSrc, "del", tail, ""))}},
	}
	for name, r := range bad {
		if v := CheckProposal(parentSrc, r, GuardConfig{}); len(v) == 0 {
			t.Errorf("%s: expected a violation", name)
		}
	}
	if v := CheckProposal(parentSrc, ok, GuardConfig{MaxReplaceBytes: 5}); len(v) == 0 {
		t.Error("hashline content must count against the byte limit")
	}
	two := hl(ok.HashlineEdits[0], anchor(t, parentSrc, "ins_after", "    float acc = 0.f;", "    acc = 0.f;"))
	if v := CheckProposal(parentSrc, two, GuardConfig{MaxEdits: 1}); len(v) == 0 {
		t.Error("hashline edits must count against the edit limit")
	}
	whole := search.ProposalResponse{CandidateSource: strings.Replace(parentSrc, "1e-2f", "1e9f", 1)}
	if v := CheckProposal(parentSrc, whole, GuardConfig{AllowWholeFile: true}); len(v) == 0 {
		t.Error("whole-file rewrite must not change a protected region")
	}
}

func TestUnusableRepliesMoveOnToTheNextCard(t *testing.T) {
	q := Queue{Path: filepath.Join(t.TempDir(), "q.json")}
	if _, err := q.Enqueue([]Card{{Title: "one", MaxAttempts: 2}, {Title: "two", MaxAttempts: 2}}, "a"); err != nil {
		t.Fatal(err)
	}
	p := &PlanProposer{Queue: q, Inner: fnProposer(func() (search.ProposalResponse, error) {
		return search.ProposalResponse{}, fmt.Errorf("%w: prose instead of JSON", search.ErrUnusableReply)
	})}
	for i := 0; i < 3; i++ {
		_, _ = p.Propose(context.Background(), search.ProposalRequest{ParentSource: parentSrc})
	}
	cards, _ := q.Load()
	if cards[0].Status != StatusTried || cards[0].Attempts != 2 || cards[1].Attempts != 1 {
		t.Fatalf("the second card must get its turn: %+v", cards)
	}
}
