package search

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
)

// Campaigns w2 to w5 passed their audit with zero tokens: the agent was killed, its log held only zeros,
// and both ledgers read that same log.
func TestAuditFindsTokensThatTheLedgerMisses(t *testing.T) {
	const killedLog = `{"type":"assistant","message":{"usage":{"input_tokens":0,"output_tokens":0},"content":[{"type":"tool_use"}]}}` + "\n"
	const paid = `{"allowed":true,"method":"POST","path":"/v1/messages","status":200,"usage":{"input_tokens":1000,"output_tokens":500}}` + "\n"
	const cutOff = `{"allowed":true,"method":"POST","path":"/v1/messages","status":200,"interrupted":true}` + "\n"
	const free = `{"allowed":true,"method":"POST","path":"/v1/messages","status":200}` + "\n"
	const other = `{"allowed":true,"method":"POST","path":"/v1/messages/count_tokens","status":200}` + "\n"
	for _, tc := range []struct {
		name, record, gateway string
		ok                    bool
		detail                string
	}{
		{"killed agent without a gateway", `{"log":"001.log"}`, "", false, "zero tokens"},
		{"gateway count missing in the ledger", `{"log":"001.log"}`, paid, false, "below the gateway count"},
		{"ledger holds half", `{"log":"001.log","usage_source":"gateway","requests":1,"usage":{"input_tokens":1000,"output_tokens":500}}`, paid + paid, false, "below the gateway count"},
		{"filled from the gateway", `{"log":"001.log","usage_source":"gateway","requests":1,"interrupted_requests":1,"usage":{"input_tokens":1000,"output_tokens":500}}`, paid + cutOff + other, true, "lower bound: 1 interrupted"},
		{"only reply cut off", `{"log":"001.log","interrupted_requests":1}`, cutOff, true, "lower bound: 1 interrupted"},
		{"cut-off reply hides an uncounted one", `{"log":"001.log","interrupted_requests":1,"unmetered_requests":1}`, cutOff + free, false, "zero tokens"},
		{"complete reply without a count", `{"log":"001.log","usage_source":"gateway","requests":1,"unmetered_requests":1,"usage":{"input_tokens":1000,"output_tokens":500}}`, paid + free, false, "carried no token count"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			sess := filepath.Join(dir, "sessions")
			if err := os.MkdirAll(sess, 0o755); err != nil {
				t.Fatal(err)
			}
			for name, body := range map[string]string{"001.log": killedLog, "sessions.jsonl": tc.record + "\n", "gateway_audit.jsonl": tc.gateway} {
				if err := os.WriteFile(filepath.Join(sess, name), []byte(body), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			meter, err := campaignGatewayMeter(dir)
			if err != nil {
				t.Fatal(err)
			}
			var billed float64
			if led := datarsi.LoadSessionTokenLedger(dir, 0); led != nil {
				billed = led.BilledEquivalentTokens
			}
			ok, detail := auditSessionTokens(ComputeCampaignEfficiency(dir, nil), billed, meter)
			if ok != tc.ok || !strings.Contains(detail, tc.detail) {
				t.Fatalf("ok=%v detail=%q, want ok=%v with %q", ok, detail, tc.ok, tc.detail)
			}
		})
	}
}

func TestAblationReportSeparatesUnmeasuredFromNoEffect(t *testing.T) {
	big, none := 12.5, 0.0
	md := ExplainReport{DropoutHunks: []HunkAttribution{
		{HunkIndex: 0, Kept: true, MarginalGainPct: &big},
		{HunkIndex: 1, Kept: true, MarginalGainPct: &none},
		{HunkIndex: 2, Kept: true, Unmeasured: "the kernel without it failed"},
	}}.Markdown()
	for _, want := range []string{"+12.50% | KEPT (essential)", "+0.00% | KEPT (no clear effect)", "not measured | KEPT (not measured: the kernel without it failed)"} {
		if !strings.Contains(md, want) {
			t.Errorf("missing %q in:\n%s", want, md)
		}
	}
}
