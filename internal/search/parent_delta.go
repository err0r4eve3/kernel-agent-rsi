package search

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// quickSpread is how far two runs of one kernel may differ without a cause. In 40 recorded pairs of quick and score
// the median ratio was 1.008 and the range 0.948 to 1.124, so a quick difference below 5% shows no direction.
const quickSpread = 0.05

// parentDelta puts the compiler facts of a kernel next to those of its parent and next to the change in speed, so
// that the agent can see whether the resource it changed was the one that limited the kernel. It is "" when
// the parent is the baseline or when either side has no such facts.
func parentDelta(s store.Submission, subs []store.Submission) string {
	if s.Purpose != campaign.PurposeQuick && s.Purpose != campaign.PurposeScore || !submissionPassedCorrectness(s) {
		return ""
	}
	type facts struct {
		NRegs         *int    `json:"n_regs"`
		NSpills       *int    `json:"n_spills"`
		ParentSpeedup float64 `json:"parent_speedup"`
		ParentGainPct float64 `json:"gain_vs_parent_pct"`
	}
	var cur, par facts
	if json.Unmarshal([]byte(s.ResultJSON), &cur) != nil {
		return ""
	}
	for _, p := range subs {
		if p.ID == s.ParentID {
			_ = json.Unmarshal([]byte(p.ResultJSON), &par)
			break
		}
	}
	if cur.NSpills == nil || par.NSpills == nil {
		return ""
	}
	parts := []string{fmt.Sprintf("n_spills %d->%d", *par.NSpills, *cur.NSpills)}
	if cur.NRegs != nil && par.NRegs != nil {
		parts = append(parts, fmt.Sprintf("n_regs %d->%d", *par.NRegs, *cur.NRegs))
	}
	speedup := cur.ParentSpeedup
	if s.Purpose == campaign.PurposeScore && cur.ParentGainPct < 100 {
		speedup = 100 / (100 - cur.ParentGainPct)
	}
	if speedup <= 0 {
		return ""
	}
	out := fmt.Sprintf("vs parent %s: %s, speed %.3fx", s.ParentID, strings.Join(parts, ", "), speedup)
	fell := *cur.NSpills < *par.NSpills
	switch {
	case s.Purpose == campaign.PurposeQuick && speedup > 1-quickSpread && speedup < 1+quickSpread:
		out += ". Two runs of one kernel differ this much, so the change shows no effect yet."
	case fell && speedup < 1:
		out += ". Spills fell but the kernel got slower, so the change cost more than the spills did."
	}
	return out
}
