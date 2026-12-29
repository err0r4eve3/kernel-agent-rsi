package search

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// evalDuration is the time a finished submission took from the budget: waiting for the GPU lock is not charged.
func evalDuration(s store.Submission) time.Duration {
	return s.NetEvalDuration()
}

// fastestAcceptedScore returns the shortest time an accepted score took in this campaign, or 0 without one.
// Scores that lost do not count: they also re-time the parent, which takes about 20 s more.
func fastestAcceptedScore(subs []store.Submission) time.Duration {
	var best time.Duration
	for _, s := range subs {
		var res struct {
			Accepted bool `json:"accepted"`
		}
		if s.Purpose != campaign.PurposeScore || s.State != store.SubmissionDone ||
			json.Unmarshal([]byte(s.ResultJSON), &res) != nil || !res.Accepted {
			continue
		}
		if d := evalDuration(s); d > 0 && (best == 0 || d < best) {
			best = d
		}
	}
	return best
}

// scoreReserve compares the time left in a campaign with the time a score needs. The zero value reserves nothing.
type scoreReserve struct{ left, score time.Duration }

// tooLate says that even the fastest accepted score of this campaign would not finish. The bound is low on purpose:
// a score that is refused by mistake loses a champion, and one that is started in vain costs seconds of GPU time.
func (b scoreReserve) tooLate() bool { return b.score > 0 && b.left < b.score }

func (b scoreReserve) String() string {
	return fmt.Sprintf("%.1f s of the time budget are left and the fastest accepted score of this campaign took %.1f s", b.left.Seconds(), b.score.Seconds())
}

// scoreReserve reads the ledger. A campaign without a time limit or without an accepted score has no reserve.
func (o *openCampaign) scoreReserve(ctx context.Context) (scoreReserve, error) {
	left, bounded, err := o.TimeLeft(ctx, o.contract, campaign.PurposeScore)
	if err != nil || !bounded {
		return scoreReserve{}, err
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone)
	if err != nil {
		return scoreReserve{}, err
	}
	return scoreReserve{left: left, score: fastestAcceptedScore(subs)}, nil
}

// tooLateStep tells the agent to stop, because a new kernel cannot be scored in time.
func (o *openCampaign) tooLateStep(b scoreReserve) string {
	return "Too late for another score: " + b.String() + ". Without a score no kernel can become the best candidate. " + o.finishStep()
}

// markTooLate replaces the advice to go on, or to score a quick winner, with the advice to stop.
func (o *openCampaign) markTooLate(out *SubmissionReply, b scoreReserve) {
	out.NextStep = o.tooLateStep(b)
	kept := []string{out.NextStep}
	for _, h := range out.hints {
		if !strings.Contains(h, `purpose="score"`) {
			kept = append(kept, h)
		}
	}
	out.hints = tools.ClampHints(kept)
}

// hasScoreForRequest says that a score with the exact same ledger dedup key is already running or
// judged, so asking for it reuses the existing submission instead of starting a new one.
func (o *openCampaign) hasScoreForRequest(ctx context.Context, sha, parentSHA string, cases []int, gateSig string) bool {
	wantKey, _, err := campaign.SubmissionDedupKey(campaign.PurposeScore, sha, parentSHA, cases, gateSig)
	if err != nil {
		return false
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return false
	}
	for _, s := range subs {
		if s.Purpose == campaign.PurposeScore && s.DedupKey == wantKey && (!s.Terminal() || s.State == store.SubmissionDone && !s.Retryable) {
			return true
		}
	}
	return false
}

// shouldUpgradeTailQuickToDirectScore detects the tight tail window where remaining time budget
// can fit one score evaluation (>= fastestScore) but cannot fit both an intermediate quick screen
// and a follow-up score (< fastestScore + fastestQuick). Upgrading auto_promote quick directly to
// score saves the duplicate quick GPU pass and prevents tail score truncation.
func (o *openCampaign) shouldUpgradeTailQuickToDirectScore(ctx context.Context) (string, bool) {
	if o == nil || o.DB == nil {
		return "", false
	}
	left, bounded, err := o.TimeLeft(ctx, o.contract, campaign.PurposeScore)
	if err != nil || !bounded || left <= 0 {
		return "", false
	}
	subs, err := o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone)
	if err != nil {
		return "", false
	}
	fastScore := fastestAcceptedScore(subs)
	if fastScore <= 0 {
		for _, s := range subs {
			if s.Purpose == campaign.PurposeScore && !s.ZeroGPUT0 {
				if d := evalDuration(s); d > 0 && (fastScore == 0 || d < fastScore) {
					fastScore = d
				}
			}
		}
	}
	if fastScore <= 0 {
		return "", false
	}
	var fastQuick time.Duration
	for _, s := range subs {
		if s.Purpose == campaign.PurposeQuick && !s.ZeroGPUT0 && (s.CasesJSON == "" || s.CasesJSON == "[]") {
			if d := evalDuration(s); d > 0 && (fastQuick == 0 || d < fastQuick) {
				fastQuick = d
			}
		}
	}
	if fastQuick <= 0 {
		fastQuick = max(8*time.Second, fastScore/3)
	}
	if left >= fastScore && left < fastScore+fastQuick {
		return fmt.Sprintf("tail-budget direct-score upgrade: %.1fs remaining fits score (%.1fs) without an intermediate quick (%.1fs)",
			left.Seconds(), fastScore.Seconds(), fastQuick.Seconds()), true
	}
	return "", false
}
