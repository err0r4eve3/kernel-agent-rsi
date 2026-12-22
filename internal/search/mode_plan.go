package search

import (
	"context"
	"fmt"
	"strings"
	"time"
)

// prefetchedExec is the result of an executor call that ran ahead of its plan step.
type prefetchedExec struct {
	turn *PreparedTurn
	prop ProposalResponse
	err  error
	dur  time.Duration
}

// execPrefetch is at most one executor call for the next plan step.
type execPrefetch struct {
	stepID string
	ch     chan prefetchedExec
	cancel context.CancelFunc // nil once the result has been received
}

// planExecutor runs plan-execute mode: the planner fills a queue of steps, the executor writes code
// for each one, and a breakthrough or repeated failures trigger a new plan.
type planExecutor struct {
	*optimizeRun

	queue           []PlanStep
	history         []string
	replanReason    string
	consecFails     int
	consecPlanFails int
	planCooldown    int
	prevBestGainPct float64
	evalsCompleted  int
	pending         *execPrefetch
}

func newPlanExecutor(r *optimizeRun) *planExecutor {
	return &planExecutor{optimizeRun: r, replanReason: "initial plan"}
}

func (p *planExecutor) run(ctx context.Context) error {
	maxAttempts := p.cfg.Budget * 3
	for attempt := 0; attempt < maxAttempts && p.evalsCompleted < p.cfg.Budget; attempt++ {
		if ctx.Err() != nil {
			break
		}
		if len(p.queue) == 0 && p.planCooldown == 0 && !p.refillQueue(ctx) {
			continue
		}
		if err := p.runStep(ctx, p.nextStep()); err != nil {
			return err
		}
	}
	if p.pending != nil {
		p.stopPrefetch()
		p.countDiscarded(p.receivePrefetch())
	}
	return nil
}

// refillQueue asks the planner for the next steps; false means there is nothing to run yet.
func (p *planExecutor) refillQueue(ctx context.Context) bool {
	p.mu.Lock()
	snap := p.buildSnapshotLocked(p.evalsCompleted)
	p.mu.Unlock()
	req, turn := p.buildTurn(p.planSession, turnSpec{iter: p.evalsCompleted, snap: snap, plan: true, replanReason: p.replanReason})
	p.sum.Telemetry.LLMCalls++
	p.sum.Telemetry.PlannerCalls++
	if p.evalsCompleted > 0 {
		p.sum.Telemetry.ReplanCount++
	}
	plan, err := p.cfg.Planner.Plan(ctx, req, p.cfg.PlanHorizon, p.replanReason, p.history)
	p.recordPlanTokens(plan)
	if err != nil {
		p.sum.Telemetry.FailedLLMCalls++
		// Back off 1, 2, 4, then 8 direct executor steps before the planner is called again.
		p.planCooldown = 1 << min(p.consecPlanFails, 3)
		p.consecPlanFails++
		p.recordFailureDigest("planner error: " + err.Error())
		p.replanReason = "previous planner call failed"
		return false
	}
	p.consecPlanFails = 0
	if p.planSession != nil {
		p.planSession.CommitPrepared(turn, CompactPlanJSON(plan))
	}
	p.queue = append(p.queue, plan.Steps...)
	p.replanReason = "plan horizon exhausted"
	p.consecFails = 0
	return len(p.queue) > 0
}

// nextStep pops the queue, or falls back to a direct executor step while the planner cools down.
func (p *planExecutor) nextStep() PlanStep {
	if len(p.queue) > 0 {
		step := p.queue[0]
		p.queue = p.queue[1:]
		return step
	}
	if p.planCooldown > 0 {
		p.planCooldown--
	}
	return PlanStep{StepID: fmt.Sprintf("fb%d", p.evalsCompleted+1), Hypothesis: "direct executor fallback"}
}

// needsNoLLM reports whether the step is a pure parameter sweep.
func (s PlanStep) needsNoLLM() bool {
	return s.ParamSpace != nil && len(s.ParamSpace.Params) > 0 && (s.ZeroLLM || strings.TrimSpace(s.Instruction) == "")
}

func (p *planExecutor) runStep(ctx context.Context, step PlanStep) error {
	p.mu.Lock()
	snap := p.buildSnapshotLocked(p.evalsCompleted)
	p.mu.Unlock()
	req := evalRequest{
		snap:       snap,
		stepInstr:  FormatStepInstruction(step),
		stagingTTL: step.StagingTTL,
		expectRes:  step.ExpectResourceDelta,
	}
	if step.needsNoLLM() {
		return p.runSweepStep(ctx, step, req)
	}

	prop, turn, err := p.obtainProposal(ctx, step, req)
	if err != nil {
		p.sum.Telemetry.FailedLLMCalls++
		p.recordFailureDigest("executor error: " + err.Error())
		p.history = append(p.history, fmt.Sprintf("%s: executor error (%s)", step.StepID, err.Error()))
		p.noteFailure("%d consecutive failures")
		return nil
	}
	if p.execSession != nil {
		p.execSession.CommitPrepared(turn, CompactAssistantJSON(prop))
	}
	req.prop = applyStepDefaults(prop, step)

	p.startPrefetch(ctx)
	evalStart := time.Now()
	out := p.evalProposal(ctx, req)
	evalDur := time.Since(evalStart)
	if out.err != nil {
		if p.pending != nil {
			p.cancelPrefetch()
			p.receivePrefetch()
		}
		return out.err
	}
	replan := p.observe(step, out)
	p.settlePrefetch(replan, evalDur)
	return nil
}

// runSweepStep evaluates a parameter sweep with 0 executor LLM calls.
func (p *planExecutor) runSweepStep(ctx context.Context, step PlanStep, req evalRequest) error {
	p.sum.Telemetry.ZeroLLMSteps++
	req.prop = ProposalResponse{
		Family:      step.Family,
		Hypothesis:  step.Hypothesis,
		TargetCases: step.TargetCases,
		TuneSpace:   step.ParamSpace,
	}
	if req.prop.Family == "" {
		req.prop.Family = req.snap.rec.Family
	}
	if len(req.prop.TargetCases) == 0 {
		req.prop.TargetCases = req.snap.rec.TargetCases
	}
	out := p.evalProposal(ctx, req)
	if out.err != nil {
		return out.err
	}
	p.observe(step, out)
	return nil
}

// applyStepDefaults fills what the executor left open with the plan step's own values.
func applyStepDefaults(prop ProposalResponse, step PlanStep) ProposalResponse {
	if prop.Family == "" && step.Family != "" {
		prop.Family = step.Family
	}
	if len(prop.TargetCases) == 0 && len(step.TargetCases) > 0 {
		prop.TargetCases = step.TargetCases
	}
	if prop.TuneSpace == nil && step.ParamSpace != nil && len(step.ParamSpace.Params) > 0 {
		prop.TuneSpace = step.ParamSpace
	}
	return prop
}

// observe records a finished step and reports whether the rest of the plan was dropped.
func (p *planExecutor) observe(step PlanStep, out evalOutcome) bool {
	p.evalsCompleted++
	p.sum.IterationsRun++
	if out.summary != "" {
		p.history = append(p.history, fmt.Sprintf("%s -> %s", step.StepID, out.summary))
	}
	if out.hadValid && out.bestGainPct > 0 {
		p.consecFails = 0
		deltaGain := out.bestGainPct - p.prevBestGainPct
		if out.bestGainPct > p.prevBestGainPct {
			p.prevBestGainPct = out.bestGainPct
		}
		if deltaGain < p.cfg.ReplanOnGainPct {
			return false
		}
		p.queue = nil
		p.replanReason = fmt.Sprintf("breakthrough +%.2f%% delta (%.2f%% total) on %s; re-plan from new winner", deltaGain, out.bestGainPct, step.StepID)
		return true
	}
	if out.staged {
		p.consecFails = 0
		return false
	}
	return p.noteFailure("%d consecutive non-gain/duplicate steps")
}

// noteFailure drops the plan after ReplanAfterFailures failures in a row.
func (p *planExecutor) noteFailure(reasonFormat string) bool {
	p.consecFails++
	if p.consecFails < p.cfg.ReplanAfterFailures {
		return false
	}
	p.queue = nil
	p.replanReason = fmt.Sprintf(reasonFormat, p.consecFails)
	return true
}

func (p *planExecutor) executorTurn(iter int, snap loopSnapshot, step PlanStep) (ProposalRequest, *PreparedTurn) {
	return p.buildTurn(p.execSession, turnSpec{
		iter:      iter,
		snap:      snap,
		cases:     step.TargetCases,
		family:    step.Family,
		stepInstr: FormatStepInstruction(step),
	})
}

// obtainProposal uses the prefetched answer when it belongs to this step, else calls the executor.
func (p *planExecutor) obtainProposal(ctx context.Context, step PlanStep, req evalRequest) (ProposalResponse, *PreparedTurn, error) {
	if p.pending != nil && p.pending.stepID == step.StepID {
		pf := p.receivePrefetch()
		return pf.prop, pf.turn, pf.err
	}
	if p.pending != nil {
		p.cancelPrefetch()
		p.countDiscarded(p.receivePrefetch())
	}
	preq, turn := p.executorTurn(p.evalsCompleted, req.snap, step)
	p.sum.Telemetry.LLMCalls++
	p.sum.Telemetry.ExecutorCalls++
	prop, err := p.cfg.Proposer.Propose(ctx, preq)
	p.recordPromptTokens(prop)
	return prop, turn, err
}

// startPrefetch asks the executor for the next step while the current one is on the GPU.
func (p *planExecutor) startPrefetch(ctx context.Context) {
	if p.cfg.PrefetchDepth < 1 || p.evalsCompleted+1 >= p.cfg.Budget || len(p.queue) == 0 {
		return
	}
	next := p.queue[0]
	if next.needsNoLLM() {
		return
	}
	p.mu.Lock()
	snap := p.buildSnapshotLocked(p.evalsCompleted + 1)
	p.mu.Unlock()
	req, turn := p.executorTurn(p.evalsCompleted+1, snap, next)
	ch := make(chan prefetchedExec, 1)
	pfCtx, cancel := context.WithCancel(ctx)
	p.pending = &execPrefetch{stepID: next.StepID, ch: ch, cancel: cancel}
	go func() {
		start := time.Now()
		prop, err := p.cfg.Proposer.Propose(pfCtx, req)
		ch <- prefetchedExec{turn: turn, prop: prop, err: err, dur: time.Since(start)}
	}()
}

// settlePrefetch keeps the prefetched answer for the next step, or cancels it when the plan was
// dropped, so that a slow LLM never blocks a re-plan.
func (p *planExecutor) settlePrefetch(replan bool, evalDur time.Duration) {
	if p.pending == nil {
		return
	}
	if replan {
		p.cancelPrefetch()
		p.countDiscarded(p.receivePrefetch())
		return
	}
	stepID := p.pending.stepID
	pf := p.receivePrefetch()
	p.sum.Telemetry.LLMCalls++
	p.sum.Telemetry.ExecutorCalls++
	p.recordPromptTokens(pf.prop)
	p.sum.Telemetry.OverlapSavedMs += min(pf.dur, evalDur).Milliseconds()
	ready := make(chan prefetchedExec, 1)
	ready <- pf
	p.pending = &execPrefetch{stepID: stepID, ch: ready}
}

// receivePrefetch waits for the pending answer, releases its context, and clears the slot.
func (p *planExecutor) receivePrefetch() prefetchedExec {
	pf := <-p.pending.ch
	p.stopPrefetch()
	p.pending = nil
	return pf
}

func (p *planExecutor) stopPrefetch() {
	if p.pending.cancel != nil {
		p.pending.cancel()
		p.pending.cancel = nil
	}
}

// cancelPrefetch aborts a call that is still in flight and counts it as wasted speculation.
func (p *planExecutor) cancelPrefetch() {
	if p.pending.cancel != nil {
		p.stopPrefetch()
		p.sum.Telemetry.SpeculativeCancels++
	}
}

func (p *planExecutor) countDiscarded(pf prefetchedExec) {
	p.sum.Telemetry.LLMCalls++
	p.sum.Telemetry.ExecutorCalls++
	p.recordPromptTokens(pf.prop)
	if pf.err != nil {
		p.sum.Telemetry.FailedLLMCalls++
	}
}
