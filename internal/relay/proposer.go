package relay

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

// PlanProposer wraps the weak model's proposer: it injects the current external hypothesis card,
// rejects proposals that break the guardrails (with one bounded re-ask carrying the reasons), and
// tags candidate families with the card ID so results can be joined back by `sync`.
type PlanProposer struct {
	Inner        search.Proposer
	Queue        Queue
	Guard        GuardConfig
	GuardRetries int    // re-asks after a guard rejection, default 1
	LogPath      string // optional JSONL audit log of every proposal decision
}

// Propose implements search.Proposer.
func (p *PlanProposer) Propose(ctx context.Context, req search.ProposalRequest) (search.ProposalResponse, error) {
	if p.Inner == nil {
		return search.ProposalResponse{}, fmt.Errorf("PlanProposer.Inner is nil")
	}
	var card *Card
	if p.Queue.Path != "" {
		c, err := p.Queue.Reserve(req.RepairAttempt > 0)
		if err != nil {
			return search.ProposalResponse{}, err
		}
		card = c
	}
	r := req
	if card != nil {
		r.Brief = card.PromptText() + "\n" + r.Brief
		if card.Family != "" {
			r.RecommendedFamily = card.Family
		}
		if len(card.TargetCases) > 0 {
			r.TargetCases = card.TargetCases
		}
	}
	retries := p.GuardRetries
	if retries <= 0 {
		retries = 1
	}
	var resp search.ProposalResponse
	var violations []string
	for try := 0; try <= retries; try++ {
		var err error
		resp, err = p.Inner.Propose(ctx, r)
		if err != nil {
			// An unusable answer is still a try; a refund would keep this card at the head forever.
			if card != nil && req.RepairAttempt == 0 && !errors.Is(err, search.ErrUnusableReply) {
				if rerr := p.Queue.Release(card.ID); rerr != nil {
					err = errors.Join(err, rerr)
				}
			}
			p.log(card, req, nil, err)
			return resp, err
		}
		violations = CheckProposal(req.ParentSource, resp, p.Guard)
		if len(violations) == 0 {
			break
		}
		p.log(card, req, violations, fmt.Errorf("guard rejected attempt %d", try+1))
		r.ErrorWindow = "GUARDRAIL REJECTED your previous proposal:\n- " + strings.Join(violations, "\n- ") +
			"\nResend a compliant proposal." + optionalSuffix(req.ErrorWindow)
	}
	if len(violations) > 0 {
		err := fmt.Errorf("%w: guard rejected proposal: %s", search.ErrUnusableReply, strings.Join(violations, "; "))
		p.log(card, req, violations, err)
		return search.ProposalResponse{}, err
	}
	if card != nil {
		tag(&resp, card)
	}
	p.log(card, req, nil, nil)
	return resp, nil
}

func tag(r *search.ProposalResponse, c *Card) {
	fam := r.Family
	if fam == "" {
		fam = c.Family
	}
	if CardIDFromFamily(fam) == "" {
		r.Family = FamilyTag(c.ID, fam)
	}
	if !strings.HasPrefix(r.Hypothesis, c.ID+":") {
		r.Hypothesis = c.ID + ": " + firstNonEmpty(r.Hypothesis, c.Title)
	}
	for i := range r.Batch {
		tag(&r.Batch[i], c)
	}
}

func optionalSuffix(s string) string {
	if strings.TrimSpace(s) == "" {
		return ""
	}
	return "\n\nEarlier error:\n" + s
}

func (p *PlanProposer) log(card *Card, req search.ProposalRequest, violations []string, err error) {
	if p.LogPath == "" {
		return
	}
	rec := map[string]any{
		"ts":        time.Now().UTC().Format(time.RFC3339),
		"iteration": req.Iteration,
		"repair":    req.RepairAttempt,
		"parent_id": req.ParentID,
	}
	if card != nil {
		rec["card"] = card.ID
	}
	if len(violations) > 0 {
		rec["violations"] = violations
	}
	if err != nil {
		rec["error"] = err.Error()
	}
	raw, _ := json.Marshal(rec)
	f, ferr := os.OpenFile(p.LogPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if ferr != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(raw, '\n'))
}
