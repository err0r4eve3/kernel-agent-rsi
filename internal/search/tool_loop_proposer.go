package search

import (
	"context"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/orchestrate"
)

// orchestrateProposer adapts the canonical L3 orchestrate.Orchestrator into search.Proposer.
type orchestrateProposer struct {
	orch         orchestrate.Orchestrator
	seenSnapshot func() map[string]bool
}

func (p *orchestrateProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	// RunStep records drafts before checkNovelty admits them to the search.
	// Keep repair history local to this call, including concurrent proposals.
	orch := p.orch
	if p.seenSnapshot != nil {
		orch.Seen = p.seenSnapshot()
	} else {
		orch.Seen = make(map[string]bool)
	}
	res, err := orch.RunStep(ctx, orchestrate.StepInput{
		ParentSource:   req.ParentSource,
		Brief:          req.Brief,
		MaxSourceBytes: req.MaxSourceBytes,
		SystemPrompt:   buildSystemPrompt(req.StaticPrefix) + "\n\nWhen a KB index entry is shown, call `kb_get(id)` to read the full untruncated hardware/kernel constraints before applying.",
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
