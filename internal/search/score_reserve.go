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
	start, err := time.Parse(time.RFC3339Nano, s.StartedAt)
	if err != nil {
		return 0
	}
	end, err := time.Parse(time.RFC3339Nano, s.FinishedAt)
	if err != nil {
		return 0
	}
	return max(0, end.Sub(start)-time.Duration(s.GPULockWaitMillis)*time.Millisecond)
}

// fastestEval returns the shortest time an accepted score and a timed quick took in this campaign, or 0 without
// one. Scores that lost do not count: they also re-time the parent, which takes about 20 s more.
func fastestEval(subs []store.Submission) (score, quick time.Duration) {
	shorter := func(best *time.Duration, d time.Duration) {
		if d > 0 && (*best == 0 || d < *best) {
			*best = d
		}
	}
	for _, s := range subs {
		if s.State != store.SubmissionDone {
			continue
		}
		var res struct {
			Accepted bool `json:"accepted"`
		}
		switch {
		case s.Purpose == campaign.PurposeScore && json.Unmarshal([]byte(s.ResultJSON), &res) == nil && res.Accepted:
			shorter(&score, evalDuration(s))
		case s.Purpose == campaign.PurposeQuick && submissionPassedCorrectness(s):
			shorter(&quick, evalDuration(s))
		}
	}
	return score, quick
}

// scoreReserve compares the time left in a campaign with the time a score needs. The zero value reserves nothing.
type scoreReserve struct{ left, score, quick time.Duration }

// tooLate says that even the fastest accepted score of this campaign would not finish. The bound is low on purpose:
// a score that is refused by mistake loses a champion, and one that is started in vain costs seconds of GPU time.
func (b scoreReserve) tooLate() bool { return b.score > 0 && b.left < b.score }

// skipQuick says that a score still fits, but not after a quick run.
func (b scoreReserve) skipQuick() bool {
	return b.score > 0 && b.quick > 0 && !b.tooLate() && b.left < b.score+b.quick
}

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
	b := scoreReserve{left: left}
	b.score, b.quick = fastestEval(subs)
	return b, nil
}

// tooLateStep tells the agent to stop, because a new kernel cannot be scored in time.
func (o *openCampaign) tooLateStep(b scoreReserve) string {
	end := "Call campaign_finish."
	if o.launcherFinishes {
		end = "End your session; the launcher re-tests the best candidate and closes the campaign."
	}
	return "Too late for another score: " + b.String() + ". Without a score no kernel can become the best candidate. " + end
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

// hasScoreFor says that a score of this source is already running or judged, so asking for it starts nothing.
func (o *openCampaign) hasScoreFor(ctx context.Context, sha string) bool {
	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil {
		return false
	}
	for _, s := range subs {
		if s.Purpose == campaign.PurposeScore && s.SourceSHA256 == sha && (!s.Terminal() || s.State == store.SubmissionDone && !s.Retryable) {
			return true
		}
	}
	return false
}
