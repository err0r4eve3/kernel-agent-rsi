package search

import (
	"context"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/orchestrate"
)

// orchestrateProposer adapts the canonical L3 orchestrate.Orchestrator into search.Proposer.
type orchestrateProposer struct {
	orch *orchestrate.Orchestrator
}

func (p *orchestrateProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	res, err := p.orch.RunStep(ctx, orchestrate.StepInput{
		ParentSource:   req.ParentSource,
		Brief:          req.Brief,
		MaxSourceBytes: req.MaxSourceBytes,
		SystemPrompt:   buildSystemPrompt(req.StaticPrefix),
	}, func(_ context.Context, candSrc string) (bool, string, error) {
		return strings.TrimSpace(candSrc) != "", "", nil
	})
	if err != nil {
		return ProposalResponse{}, err
	}
	if !res.Accepted || strings.TrimSpace(res.FinalSource) == "" {
		return ProposalResponse{}, fmt.Errorf("%w: orchestrate micro-loop did not produce an accepted candidate (%s)", ErrUnusableReply, res.StopReason)
	}
	return ProposalResponse{
		CandidateSource: res.FinalSource,
		Family:          req.RecommendedFamily,
		Hypothesis:      "orchestrate:" + res.StopReason,
	}, nil
}
