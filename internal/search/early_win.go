package search

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// EarlyWinStatus reports whether a campaign already has a winning score submission
// that reaches the target physical roofline threshold without regressing any case
// (KernelFalcon early-win parallel search convergence).
type EarlyWinStatus struct {
	Reached             bool    `json:"reached"`
	SubmissionID        string  `json:"submission_id,omitempty"`
	PhysicalRooflinePct float64 `json:"physical_roofline_pct,omitempty"`
	GainPct             float64 `json:"gain_vs_baseline_pct,omitempty"`
	Reason              string  `json:"reason,omitempty"`
}

// CheckEarlyWin inspects completed score submissions in the ledger and reports
// whether parallel workers can gracefully converge to synthesis and confirmation.
func (s *CampaignService) CheckEarlyWin(ctx context.Context, campaignID string, minRooflinePct float64) (EarlyWinStatus, error) {
	if s == nil || minRooflinePct <= 0 {
		return EarlyWinStatus{}, nil
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return EarlyWinStatus{}, err
	}
	defer closeDB()
	subs, err := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone)
	if err != nil {
		return EarlyWinStatus{}, err
	}
	var best EarlyWinStatus
	for _, sub := range subs {
		if sub.Purpose != campaign.PurposeScore {
			continue
		}
		var res ScoreOutcome
		if json.Unmarshal([]byte(sub.ResultJSON), &res) != nil || !res.Accepted {
			continue
		}
		roof := res.PhysicalRooflinePct
		if res.WeightedSOLPct > roof {
			roof = res.WeightedSOLPct
		}
		if roof < minRooflinePct {
			continue
		}
		if len(res.Cases) == 0 || slices.ContainsFunc(res.Cases, func(cs CaseOutcome) bool { return cs.GainPct < 0 }) {
			continue // a result without cases shows no case that held its speed
		}
		if !best.Reached || roof > best.PhysicalRooflinePct || (roof == best.PhysicalRooflinePct && res.GainPct > best.GainPct) {
			best = EarlyWinStatus{
				Reached:             true,
				SubmissionID:        sub.ID,
				PhysicalRooflinePct: roof,
				GainPct:             res.GainPct,
				Reason:              fmt.Sprintf("accepted score %s reached %.1f%% roofline (>= %.1f%%) with zero regressed cases", sub.ID, roof, minRooflinePct),
			}
		}
	}
	return best, nil
}
