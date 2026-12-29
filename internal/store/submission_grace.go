package store

import "context"

// Engine-assigned ExemptReason tags for promoted or closing score evaluations whose candidate
// already completed in-budget screening or synthesis.
const (
	ExemptAutoPromoteQuick = "auto_promote_quick"
	ExemptPreFinishQuick   = "pre_finish_quick"
	ExemptPreFinishSynth   = "pre_finish_synth"
	ExemptAutoBucketSynth  = "auto_bucket_synth"
)

// IsPreFinishScore reports whether s is an engine-initiated closing score promotion
// (salvaging an already-completed quick winner or closing bucket synthesis during campaign_finish)
// that may reserve and start after the agent wall-clock search window has elapsed.
func (s Submission) IsPreFinishScore() bool {
	return s.Purpose == "score" && s.QuotaExempt &&
		(s.ExemptReason == ExemptPreFinishQuick || s.ExemptReason == ExemptPreFinishSynth)
}

// HasWallCompletionGrace reports whether s is a promoted or closing score evaluation whose
// candidate already completed in-budget screening/synthesis and therefore gets a bounded
// wall-clock completion grace instead of mid-flight wall-clock truncation.
func (s Submission) HasWallCompletionGrace() bool {
	if s.Purpose != "score" {
		return false
	}
	switch s.ExemptReason {
	case ExemptAutoPromoteQuick, ExemptPreFinishQuick, ExemptPreFinishSynth, ExemptAutoBucketSynth:
		return true
	default:
		return false
	}
}

func checkGPUBudgetOnly(c CampaignContract, u CampaignUsage) error {
	cNoWall := c
	cNoWall.MaxWallMillis = nil
	return checkTimeBudgets(cNoWall, u)
}

func checkReservationBudgets(ctx context.Context, q rowQuerier, c CampaignContract, u CampaignUsage, s Submission) (freeSameHashScore bool, err error) {
	hasQuick := s.Purpose == "score" && hasQuickForHash(ctx, q, s.CampaignID, s.SourceSHA256)
	freeSameHashScore = s.Purpose == "score" && (s.QuotaExempt || hasQuick)
	if s.IsPreFinishScore() || (s.Purpose == "score" && s.ExemptReason == ExemptAutoPromoteQuick && hasQuick) {
		return freeSameHashScore, checkGPUBudgetOnly(c, u)
	}
	return freeSameHashScore, checkTimeBudgets(c, u)
}

func checkClaimBudgets(c CampaignContract, u CampaignUsage, s Submission) error {
	if s.HasWallCompletionGrace() {
		return checkGPUBudgetOnly(c, u)
	}
	return checkTimeBudgets(c, u)
}
