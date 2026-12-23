package search

import (
	"context"
	"fmt"
	"math"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/orchestrate"
)

// orchestrateProposer adapts the canonical L3 orchestrate.Orchestrator into search.Proposer.
type orchestrateProposer struct {
	orch         orchestrate.Orchestrator
	ext          string
	seenSnapshot func() map[string]bool
	recordTrial  func(text string) // optional; receives the measured drafts that were not submitted
}

// buildToolLoopSystemPrompt creates a dedicated system prompt for interactive native tool-loop runs
// without rigid single-turn JSON or single-variable constraints.
func buildToolLoopSystemPrompt(staticPrefix string) string {
	sys := "You are an expert GPU kernel optimization engineer working inside an interactive tool loop. Use the provided tools (`read_hashlines`, `lint_and_check_patch`, `quick_eval`, `profile_kernel`, `kb_search`, `kb_get`, `submit_candidate`) iteratively to inspect, edit or rewrite the kernel, benchmark across shapes, and profile bottlenecks. You are free to pick your own optimization strategy, optimize the stated objective over all cases, and rewrite the full kernel body via `candidate_source` in `lint_and_check_patch` when warranted. Never weaken correctness, numerical tolerances, or protected timing/harness checks. When a KB index entry is shown, call `kb_get(id)` to read the full card before applying it."
	if strings.TrimSpace(staticPrefix) != "" {
		sys += "\n\n" + strings.TrimSpace(staticPrefix)
	}
	return sys
}

func (p *orchestrateProposer) Propose(ctx context.Context, req ProposalRequest) (ProposalResponse, error) {
	filePath := "candidate.cu"
	if p.ext != "" {
		filePath = "candidate" + p.ext
	}
	brief := req.Brief
	if strings.TrimSpace(req.LastOutcome) != "" {
		brief += "\n\n## Last Outcome\n" + strings.TrimSpace(req.LastOutcome)
	}
	if strings.TrimSpace(req.GuardrailLine) != "" {
		brief += "\n\n## Guardrail\n" + strings.TrimSpace(req.GuardrailLine)
	}
	if strings.TrimSpace(req.ActiveLessons) != "" {
		brief += "\n\n## Active Lessons\n" + strings.TrimSpace(req.ActiveLessons)
	}
	if req.RepairAttempt == 0 && strings.TrimSpace(req.RecentFeedback) != "" {
		brief += "\n\n## Recent Evaluation Feedback\n" + strings.TrimSpace(req.RecentFeedback)
	}
	if req.RepairAttempt > 0 {
		brief += renderRepairBase(req.ParentID, req.ParentSource, req.BrokenSource, true)
	}
	if strings.TrimSpace(req.ErrorWindow) != "" {
		brief += "\n\n## Error Window\n```\n" + req.ErrorWindow + "\n```"
	}
	if strings.TrimSpace(req.DiagnosticTrace) != "" {
		brief += "\n\n## Diagnostic\n```\n" + req.DiagnosticTrace + "\n```"
	}
	hypCard := ""
	if strings.TrimSpace(req.PlanStepInstruction) != "" {
		hypCard = "## Plan Step Instruction\n" + strings.TrimSpace(req.PlanStepInstruction)
	}
	// RunStep records drafts before checkNovelty admits them to the search.
	// Keep repair history local to this call, including concurrent proposals.
	orch := p.orch
	if p.seenSnapshot != nil {
		orch.Seen = p.seenSnapshot()
	} else {
		orch.Seen = make(map[string]bool)
	}
	var trials trialLog
	orch.Loop.QuickEvalFn = trials.wrap(orch.Loop.QuickEvalFn)
	stepCtx := withQuickEvalParent(ctx, req.ParentID, req.ParentSource)
	res, err := orch.RunStep(stepCtx, orchestrate.StepInput{
		ParentSource:   req.ParentSource,
		BrokenSource:   req.BrokenSource,
		IsRepair:       req.RepairAttempt > 0,
		FilePath:       filePath,
		Brief:          brief,
		HypothesisCard: hypCard,
		MaxSourceBytes: req.MaxSourceBytes,
		SystemPrompt:   buildToolLoopSystemPrompt(req.StaticPrefix),
	}, func(_ context.Context, candSrc string) (bool, string, error) {
		return strings.TrimSpace(candSrc) != "", "", nil
	})
	if p.recordTrial != nil {
		for _, ln := range trials.lines(req.ParentID, req.ParentSource, res.FinalSource) {
			p.recordTrial(ln)
		}
	}
	var out ProposalResponse
	aggregateLoopCalls(&out, orchestrate.LoopResult{Calls: res.Calls})
	out.LLMCallCount = len(res.Calls)
	for _, a := range res.Attempts {
		if !a.LoopOK && !a.IsNoopRevert && a.DiagTrace != "" {
			if strings.Contains(a.DiagTrace, "llm") || strings.Contains(a.DiagTrace, "HTTP") || strings.Contains(a.DiagTrace, "timeout") || strings.Contains(a.DiagTrace, "connection") || strings.Contains(a.DiagTrace, "context") {
				out.FailedLLMCallCount++
			}
		}
	}
	if err != nil {
		if out.FailedLLMCallCount == 0 {
			out.FailedLLMCallCount = 1
		}
		return out, err
	}
	if !res.Accepted || strings.TrimSpace(res.FinalSource) == "" {
		return out, fmt.Errorf("%w: orchestrate micro-loop did not produce an accepted candidate (%s)", ErrUnusableReply, res.StopReason)
	}
	fam := strings.TrimSpace(res.FinalFamily)
	if fam == "" {
		fam = req.RecommendedFamily
	}
	hyp := strings.TrimSpace(res.FinalHypothesis)
	if hyp == "" {
		hyp = "orchestrate:" + res.StopReason
	}
	out.CandidateSource = res.FinalSource
	out.Family = fam
	out.Hypothesis = hyp
	out.AutofixCount = res.AutofixCount
	out.precheckedDraft = true
	for _, a := range res.Attempts {
		if a.Model != "" && a.LoopOK && out.FinishReason == "" {
			out.FinishReason = "stop"
		}
	}
	return out, nil
}

// aggregateLoopCalls adds LLM usage from raw orchestrate calls when attached.
func aggregateLoopCalls(out *ProposalResponse, lr orchestrate.LoopResult) {
	if out == nil {
		return
	}
	for _, c := range lr.Calls {
		out.InputTokens += c.Usage.PromptTokens
		out.CachedPromptTokens += c.Usage.CachedTokens
		out.OutputTokens += c.Usage.CompletionTokens
		out.ReasoningTokens += c.Usage.ReasoningTokens
		out.LengthTruncations += c.LengthTruncations
		out.TotalMs += c.TotalMs
		if c.FinishReason != "" {
			out.FinishReason = c.FinishReason
		}
		if c.RetriedWithoutThinking {
			out.RetriedNoThinking = true
		}
	}
	if out.TotalMs > 0 && out.OutputTokens > 0 {
		out.TokensPerSec = math.Round((float64(out.OutputTokens)/(float64(out.TotalMs)/1000.0))*100) / 100
	}
}
