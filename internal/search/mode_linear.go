package search

import (
	"context"
	"sync"
	"time"
)

// runSequential alternates one LLM call with one evaluation.
func (r *optimizeRun) runSequential(ctx context.Context) error {
	for iter := 0; iter < r.cfg.Budget; iter++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if r.wallBudgetReached() {
			return errWallBudgetReached
		}
		r.mu.Lock()
		snap := r.reserveSnapshotLocked(iter)
		r.mu.Unlock()
		req, turn := r.buildTurn(r.execSession, turnSpec{iter: iter, snap: snap})
		r.sum.Telemetry.LLMCalls++
		r.sum.Telemetry.ExecutorCalls++
		prop, perr := r.cfg.Proposer.Propose(ctx, req)
		r.recordPromptTokens(prop)
		if perr != nil {
			r.sum.Telemetry.FailedLLMCalls++
			if isParseFailureError(perr) {
				r.sum.Telemetry.ParseFailures++
			}
			r.recordFailureDigest("proposer error: " + perr.Error())
			r.releaseSnapshot(snap)
			if err := r.noteLLMResult(ctx, perr); err != nil {
				return err
			}
			continue
		}
		r.llmFailures = 0
		if r.execSession != nil {
			r.execSession.CommitPrepared(turn, CompactAssistantJSON(prop))
		}
		if out := r.evalProposal(ctx, evalRequest{snap: snap, prop: prop}); out.err != nil {
			return out.err
		}
		r.sum.IterationsRun++
	}
	return nil
}

// runPipelined generates proposal N+1 while proposal N is on the GPU.
func (r *optimizeRun) runPipelined(ctx context.Context) error {
	// Exact-1-step overlap: cap=PrefetchDepth-1 keeps LLM N+1 overlapping eval N
	// while blocking LLM N+2 until eval N updates the archive.
	depth := r.cfg.PrefetchDepth
	if depth < 1 {
		depth = 1
	}
	type pfItem struct {
		snap loopSnapshot
		prop ProposalResponse
		err  error
		dur  time.Duration
		turn *PreparedTurn
	}
	ch := make(chan pfItem, maxInt(0, depth-1))
	pctx, pcancel := context.WithCancel(ctx)
	defer pcancel()
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer close(ch)
		for iter := 0; iter < r.cfg.Budget; iter++ {
			if pctx.Err() != nil {
				return
			}
			if r.wallBudgetReached() {
				return
			}
			r.mu.Lock()
			snap := r.reserveSnapshotLocked(iter)
			r.mu.Unlock()
			req, turn := r.buildTurn(r.execSession, turnSpec{iter: iter, snap: snap})
			t0 := time.Now()
			prop, perr := r.cfg.Proposer.Propose(pctx, req)
			dur := time.Since(t0)
			select {
			case ch <- pfItem{snap: snap, prop: prop, err: perr, dur: dur, turn: turn}:
			case <-pctx.Done():
				return
			}
		}
	}()

	prevEvalDone := false
	for {
		waitStart := time.Now()
		item, ok := <-ch
		waited := time.Since(waitStart)
		if !ok {
			break
		}
		r.sum.Telemetry.LLMCalls++
		r.sum.Telemetry.ExecutorCalls++
		r.recordPromptTokens(item.prop)
		if item.err != nil {
			r.sum.Telemetry.FailedLLMCalls++
			if isParseFailureError(item.err) {
				r.sum.Telemetry.ParseFailures++
			}
			r.recordFailureDigest("proposer error: " + item.err.Error())
			r.releaseSnapshot(item.snap)
			if err := r.noteLLMResult(ctx, item.err); err != nil {
				pcancel()
				wg.Wait()
				return err
			}
			continue
		}
		r.llmFailures = 0
		if r.execSession != nil {
			r.execSession.CommitPrepared(item.turn, CompactAssistantJSON(item.prop))
		}
		if prevEvalDone && item.dur > waited {
			r.sum.Telemetry.OverlapSavedMs += (item.dur - waited).Milliseconds()
		}
		if out := r.evalProposal(ctx, evalRequest{snap: item.snap, prop: item.prop}); out.err != nil {
			pcancel()
			wg.Wait()
			return out.err
		}
		prevEvalDone = true
		r.sum.IterationsRun++
	}
	wg.Wait()
	if err := ctx.Err(); err != nil {
		return err
	}
	if r.wallBudgetReached() {
		return errWallBudgetReached
	}
	return nil
}
