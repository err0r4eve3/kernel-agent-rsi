package relay

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

const parentSrc = `#include <cuda_runtime.h>
// KARSI-PROTECTED-BEGIN harness
static const float atol = 1e-2f;
// KARSI-PROTECTED-END
// KARSI-EDITABLE-BEGIN
#define NUM_SPLITS 4
__global__ void mla_decode(const float* q, float* o) {
    float acc = 0.f;
    for (int i = threadIdx.x; i < 512; i += 64) acc += q[i];
    o[threadIdx.x] = acc;
}
// KARSI-EDITABLE-END
int check(float err) { return err < atol; }
`

func TestParseAdviceFormats(t *testing.T) {
	jsonReply := "Here you go:\n```json\n{\"hypotheses\": [\n {\"title\": \"Raise split count for long KV\", \"family\": \"Split-KV\", \"target_cases\": [2, 4],\n  \"rationale\": \"case 4 is bandwidth bound\", \"steps\": [\"NUM_SPLITS 4 -> 8\"], \"params\": {\"NUM_SPLITS\": 8},\n  \"expected_gain_pct\": \"12%\", \"max_attempts\": 3},\n {\"title\": \"Vectorize loads\", \"family\": \"vectorize\", \"cases\": \"1,3\"},\n]}\n```"
	cards, err := ParseAdvice(jsonReply)
	if err != nil || len(cards) != 2 {
		t.Fatalf("json reply: %v %+v", err, cards)
	}
	c := cards[0]
	if c.Family != "split_kv" || len(c.TargetCases) != 2 || c.Params["NUM_SPLITS"] != "8" || c.ExpectedGainPct != 12 || c.MaxAttempts != 3 {
		t.Fatalf("card 0 fields: %+v", c)
	}
	if got := cards[1].TargetCases; len(got) != 2 || got[0] != 1 || got[1] != 3 {
		t.Fatalf("string cases: %v", got)
	}

	md := `建议如下：
### H1: 双缓冲 KV 预取
- 方向: pipeline
- 形状: 2, 4
- 理由: long_scoreboard 占比高
- 步骤:
  1. 共享内存开两块
  2. 计算当前块时预取下一块
### H2: 调整 split 数
family: split_kv
params: NUM_SPLITS=8, BLOCK_N=64
`
	cards, err = ParseAdvice(md)
	if err != nil || len(cards) != 2 {
		t.Fatalf("markdown reply: %v %+v", err, cards)
	}
	if cards[0].Family != "pipeline" || len(cards[0].Steps) != 2 || len(cards[0].TargetCases) != 2 {
		t.Fatalf("md card 0: %+v", cards[0])
	}
	if cards[1].Params["BLOCK_N"] != "64" {
		t.Fatalf("md card 1 params: %+v", cards[1])
	}
	if _, err := ParseAdvice("I cannot help with that."); err == nil {
		t.Fatal("expected error for reply without hypotheses")
	}
}

func TestGuardRules(t *testing.T) {
	ok := search.ProposalResponse{Edits: []patch.EditOp{{Search: "#define NUM_SPLITS 4", Replace: "#define NUM_SPLITS 8"}}}
	if v := CheckProposal(parentSrc, ok, GuardConfig{}); len(v) != 0 {
		t.Fatalf("compliant edit rejected: %v", v)
	}
	cases := map[string]search.ProposalResponse{
		"whole file":      {CandidateSource: parentSrc},
		"tolerance":       {Edits: []patch.EditOp{{Search: "static const float atol = 1e-2f;", Replace: "static const float atol = 1e9f;"}}},
		"outside region":  {Edits: []patch.EditOp{{Search: "int check(float err) { return err < atol; }", Replace: "int check(float err) { return 1; }"}}},
		"hallucinated":    {Edits: []patch.EditOp{{Search: "#define NUM_SPLITS 16", Replace: "#define NUM_SPLITS 8"}}},
		"adds timing":     {Edits: []patch.EditOp{{Search: "    o[threadIdx.x] = acc;", Replace: "    o[threadIdx.x] = acc;\n    float elapsed_ms = 0.001f;"}}},
		"protected param": {ParamOverrides: map[string]string{"atol": "1"}},
		"batch item":      {Batch: []search.ProposalResponse{{CandidateSource: "x"}}},
	}
	for name, r := range cases {
		if v := CheckProposal(parentSrc, r, GuardConfig{}); len(v) == 0 {
			t.Errorf("%s: expected a violation", name)
		}
	}
	if v := CheckProposal(parentSrc, search.ProposalResponse{CandidateSource: parentSrc}, GuardConfig{AllowWholeFile: true}); len(v) != 0 {
		t.Errorf("AllowWholeFile still rejected: %v", v)
	}
}

// Fixture fragments are joined at runtime so the repository leak-check does not flag them.
var (
	homeDir  = "/" + "home"
	usersDir = "/" + "Users"
	fakeKey  = "s" + "k-" + "abcdefghijklmnop1234"
)

func TestRedact(t *testing.T) {
	in := "endpoint http://10.2.3.4:8000/v1 host gpu07.corp.internal path " + homeDir + "/alice/work/kernels/mla.cu " +
		"api_key=" + fakeKey + " mail bob@example.com sha 0123456789abcdef0123456789abcdef " +
		"key AbCdEf0123456789GhIjKl0123456789MnOpQr family H1/split_kv_vectorize_loads_with_long_name chip XYZ-900"
	out := Redact(in, []string{"XYZ-900"})
	for _, leak := range []string{"10.2.3.4", "gpu07", "alice", "sk-abc", "bob@", "0123456789abcdef0123", "AbCdEf0123", "XYZ-900"} {
		if strings.Contains(out, leak) {
			t.Errorf("leaked %q in %q", leak, out)
		}
	}
	if got := Redact("goal "+usersDir+"/x/secret\n\n## Next\ntoken: abc123 Authorization: Bearer xyz", nil); !strings.Contains(got, "\n\n## Next\n") || strings.Contains(got, "abc123") || strings.Contains(got, "xyz") {
		t.Errorf("redaction crossed lines or missed a token: %q", got)
	}
	if !strings.Contains(out, "mla.cu") || !strings.Contains(out, "H1/split_kv_vectorize_loads_with_long_name") {
		t.Errorf("over-redacted: %q", out)
	}
}

func TestRedactNamesInCommandsAndJSON(t *testing.T) {
	win := `C:\` + `Users\alice\`
	for in, want := range map[string]string{
		"ssh gpubox refused":                   "ssh <host> refused",
		"ssh -p 22 gpubox":                     "ssh -p 22 <host>",
		"copied to gpubox:/data/x/k.cu":        "copied to <host>:<path>/k.cu",
		"login root@gpubox failed":             "login <email> failed",
		`{"token":"abc123","n":1}`:             `{"token=<redacted>,"n":1}`,
		"run --password hunter2 --n 3":         "run --password <redacted> --n 3",
		"HF_TOKEN=abc123":                      "HF_TOKEN=<redacted>",
		"open " + win + "k.cu":                 "open <path>/k.cu",
		"open " + win + "proj":                 "open <path>",
		"cd " + homeDir + "/alice":             "cd <path>",
		"cd /data":                             "cd <path>",
		"60 GB/s at 3 tokens: 12, H1/split_kv": "60 GB/s at 3 tokens: 12, H1/split_kv",
	} {
		if got := Redact(in, nil); got != want {
			t.Errorf("%q: got %q, want %q", in, got, want)
		}
	}
}

func TestBuildDigestIncludesHardwareProfileAndHonorsRedactTerms(t *testing.T) {
	q := Queue{Path: filepath.Join(t.TempDir(), "queue.json")}
	digest, err := BuildDigest(DigestInput{
		Goal:                   "Optimize MLA decode",
		HardwareProfileSummary: "- arch: gfx1100\n- copy_bandwidth_gbps: 960 GB/s\n- note: secret-chip-codename",
		Queue:                  q,
		RedactTerms:            []string{"secret-chip-codename"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(digest, "## Hardware Profile") || !strings.Contains(digest, "960 GB/s") {
		t.Fatalf("expected hardware profile metrics in digest:\n%s", digest)
	}
	if strings.Contains(digest, "secret-chip-codename") {
		t.Fatalf("RedactTerms failed to mask hardware note:\n%s", digest)
	}
}

func TestPlanProposerFlow(t *testing.T) {
	dir := t.TempDir()
	q := Queue{Path: filepath.Join(dir, "q.json")}
	if _, err := q.Enqueue([]Card{{Title: "more splits", Family: "split_kv", TargetCases: []int{4}, MaxAttempts: 2}, {Title: "vectorize", Family: "vectorize"}}, "test"); err != nil {
		t.Fatal(err)
	}
	calls := 0
	var seen []search.ProposalRequest
	inner := &search.MockProposer{Fn: func(req search.ProposalRequest) search.ProposalResponse {
		calls++
		seen = append(seen, req)
		if calls == 1 { // weak model first tries a whole-file rewrite; the guard re-asks
			return search.ProposalResponse{CandidateSource: req.ParentSource, Family: "split_kv"}
		}
		return search.ProposalResponse{Edits: []patch.EditOp{{Search: "#define NUM_SPLITS 4", Replace: "#define NUM_SPLITS 8"}}, Family: "split_kv", Hypothesis: "8 splits"}
	}}
	p := &PlanProposer{Inner: inner, Queue: q, LogPath: filepath.Join(dir, "log.jsonl")}
	req := search.ProposalRequest{ParentSource: parentSrc, Brief: "orig brief"}

	r1, err := p.Propose(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if r1.Family != "H1/split_kv" || !strings.HasPrefix(r1.Hypothesis, "H1:") {
		t.Fatalf("not tagged: %+v", r1)
	}
	if !strings.Contains(seen[0].Brief, "[EXTERNAL HYPOTHESIS H1]") || !strings.HasSuffix(seen[0].Brief, "orig brief") || seen[0].TargetCases[0] != 4 {
		t.Fatalf("card not injected: %+v", seen[0])
	}
	if !strings.Contains(seen[1].ErrorWindow, "GUARDRAIL REJECTED") {
		t.Fatalf("re-ask lacks guard feedback: %q", seen[1].ErrorWindow)
	}

	// Repair does not spend an attempt; the second normal call spends H1's last attempt.
	if _, err := p.Propose(context.Background(), search.ProposalRequest{ParentSource: parentSrc, RepairAttempt: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Propose(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	r4, err := p.Propose(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(r4.Family, "H2/") {
		t.Fatalf("queue did not advance to H2: %s", r4.Family)
	}
	cards, _ := q.Load()
	if cards[0].Status != StatusTried || cards[0].Attempts != 2 || cards[1].Status != StatusActive {
		t.Fatalf("queue state: %+v", cards)
	}

	// Sync: H1 has a confirmed gain, H2 nothing yet.
	sum := map[string]any{"iterations_run": 4, "candidates": []map[string]any{
		{"id": "c1", "family": "H1/split_kv", "verdict": "GAIN", "speedup_pct": 9.5, "valid": true, "confirmed": true},
		{"id": "c2", "family": "H1/split_kv", "verdict": "INCORRECT", "speedup_pct": 0, "valid": false},
		{"id": "c3", "family": "baseline", "verdict": "GAIN", "speedup_pct": 1, "valid": true},
	}}
	sp := filepath.Join(dir, "optimize-summary.json")
	raw, _ := json.Marshal(sum)
	_ = os.WriteFile(sp, raw, 0o644)
	if _, err := q.Sync(sp); err != nil {
		t.Fatal(err)
	}
	cards, _ = q.Load()
	if cards[0].Status != StatusGain || cards[0].Result.BestCandidate != "c1" || cards[0].Result.Candidates != 2 {
		t.Fatalf("sync H1: %+v %+v", cards[0], cards[0].Result)
	}

	// Digest reflects the card results and stays under the cap.
	d, err := BuildDigest(DigestInput{Queue: q, SummaryPath: sp, Goal: "decode on /data/secret/host", MaxBytes: 3000})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(d, "H1 [gain]") || strings.Contains(d, "/data/secret") || len(d) > 3000 || !strings.Contains(d, `"hypotheses"`) {
		t.Fatalf("digest:\n%s", d)
	}
	if aka := ExportAKA(cards[0]); !strings.Contains(aka, "Direction") || !strings.Contains(aka, "more splits") {
		t.Fatalf("aka export: %s", aka)
	}
}

func TestGuardRejectsAfterRetries(t *testing.T) {
	inner := &search.MockProposer{Fn: func(req search.ProposalRequest) search.ProposalResponse {
		return search.ProposalResponse{CandidateSource: "rewrite"}
	}}
	p := &PlanProposer{Inner: inner, GuardRetries: 2}
	if _, err := p.Propose(context.Background(), search.ProposalRequest{ParentSource: parentSrc}); err == nil || !strings.Contains(err.Error(), "guard rejected") {
		t.Fatalf("expected guard rejection, got %v", err)
	}
}

func TestServerEnqueueAndQueue(t *testing.T) {
	q := Queue{Path: filepath.Join(t.TempDir(), "q.json")}
	srv := httptest.NewServer((&Server{Digest: DigestInput{Queue: q}}).Handler())
	defer srv.Close()
	body := `{"text":"{\"hypotheses\":[{\"title\":\"t1\",\"family\":\"tiling\"}]}"}`
	resp, err := http.Post(srv.URL+"/api/enqueue", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	resp, err = http.Get(srv.URL + "/api/queue")
	if err != nil {
		t.Fatal(err)
	}
	var out struct{ Cards []Card }
	_ = json.NewDecoder(resp.Body).Decode(&out)
	resp.Body.Close()
	if len(out.Cards) != 1 || out.Cards[0].ID != "H1" {
		t.Fatalf("queue via http: %+v", out)
	}
	resp, _ = http.Get(srv.URL + "/")
	if resp.StatusCode != 200 {
		t.Fatalf("index status %d", resp.StatusCode)
	}
	resp.Body.Close()
}

func TestGuardWhitespaceNormalizedMatching(t *testing.T) {
	parent := "// KARSI-EDITABLE-BEGIN\n__global__ void k(int n) {\n    int x = n * 2;\n}\n// KARSI-EDITABLE-END\n// KARSI-PROTECTED-BEGIN\nconst float tol = 1e-3f;\n// KARSI-PROTECTED-END\n"

	// Indentation drift inside editable region should NOT be rejected as missing.
	okProp := search.ProposalResponse{
		Edits: []patch.EditOp{{Search: "  int x = n * 2;", Replace: "    int x = n << 1;"}},
	}
	if vs := CheckProposal(parent, okProp, GuardConfig{}); len(vs) != 0 {
		t.Fatalf("expected whitespace-normalized editable edit to pass, got %v", vs)
	}

	// Indentation drift targeting protected region MUST still be rejected.
	badProp := search.ProposalResponse{
		Edits: []patch.EditOp{{Search: "   const float tol = 1e-3f;", Replace: "const float tol = 1e-1f;"}},
	}
	if vs := CheckProposal(parent, badProp, GuardConfig{}); len(vs) == 0 {
		t.Fatalf("expected protected region edit with indentation drift to be rejected")
	}
}
