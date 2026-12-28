package search

import (
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestParentDeltaReadsSpillsAgainstSpeed(t *testing.T) {
	parent := store.Submission{ID: "p", Purpose: campaign.PurposeScore, State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true,"n_spills":1464,"n_regs":256}`}
	for _, tc := range []struct {
		name, purpose, parent, result string
		want, not                     string
	}{
		{"faster", campaign.PurposeQuick, "p", `{"verdict":"PASS_FASTER","n_spills":0,"n_regs":167,"parent_speedup":3.4}`, "vs parent p: n_spills 1464->0, n_regs 256->167, speed 3.400x", "effect"},
		{"inside the spread", campaign.PurposeQuick, "p", `{"verdict":"PASS_SLOWER_THAN_PARENT","n_spills":292,"n_regs":256,"parent_speedup":0.98}`, "no effect yet", "cost more"},
		{"spills fell, slower", campaign.PurposeQuick, "p", `{"verdict":"PASS_SLOWER_THAN_PARENT","n_spills":292,"n_regs":256,"parent_speedup":0.8}`, "Spills fell but the kernel got slower", "no effect"},
		{"a paired score has a verdict of its own", campaign.PurposeScore, "p", `{"verdict":"GAIN","accepted":true,"n_spills":1464,"n_regs":256,"gain_vs_parent_pct":2}`, "speed 1.020x", "no effect"},
		{"the baseline has no facts", campaign.PurposeQuick, "root", `{"verdict":"PASS_FASTER","n_spills":0,"parent_speedup":3.4}`, "", ""},
		{"wrong results", campaign.PurposeQuick, "p", `{"verdict":"FAIL_CHECK","n_spills":0,"parent_speedup":3.4}`, "", ""},
	} {
		got := parentDelta(store.Submission{ID: "c", ParentID: tc.parent, Purpose: tc.purpose, State: store.SubmissionDone, ResultJSON: tc.result}, []store.Submission{parent})
		if tc.want == "" && got != "" || !strings.Contains(got, tc.want) {
			t.Errorf("%s: got %q, want %q", tc.name, got, tc.want)
		}
		if tc.not != "" && strings.Contains(got, tc.not) {
			t.Errorf("%s: %q must not contain %q", tc.name, got, tc.not)
		}
	}
}
