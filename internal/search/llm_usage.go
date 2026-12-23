package search

// llmUsage accumulates token and latency totals. "Warm" excludes the first call of the run,
// which can never hit the prefix cache.
type llmUsage struct {
	totalPromptTok, totalCachedTok, totalOutputTok int
	totalReasoningTok                              int
	lengthTruncations, starvationRetries           int
	warmPromptTok, warmCachedTok                   int
	execWarmPromptTok, execWarmCachedTok           int
	firstCallRecorded, firstExecRecorded           bool
	totalLLMMs                                     int64
	tpsSum                                         float64
	tpsCnt                                         int
}

func (r *optimizeRun) recordLLMCallCounts(prop ProposalResponse, err error, isExecutor bool) {
	succeeded := prop.LLMCallCount
	failed := prop.FailedLLMCallCount
	if succeeded == 0 && failed == 0 {
		if err == nil {
			succeeded = 1
		} else {
			failed = 1
		}
	}
	total := succeeded + failed
	r.mu.Lock()
	defer r.mu.Unlock()
	r.sum.Telemetry.LLMCalls += total
	if isExecutor {
		r.sum.Telemetry.ExecutorCalls += total
	}
	if failed > 0 {
		r.sum.Telemetry.FailedLLMCalls += failed
	} else if err != nil {
		r.sum.Telemetry.FailedLLMCalls++
	}
}

func (r *optimizeRun) recordPromptTokens(p ProposalResponse) {
	r.mu.Lock()
	defer r.mu.Unlock()
	u := &r.usage
	if p.InputTokens > 0 {
		u.totalPromptTok += p.InputTokens
		if u.firstCallRecorded {
			u.warmPromptTok += p.InputTokens
			if p.CachedPromptTokens > 0 {
				u.warmCachedTok += p.CachedPromptTokens
			}
		}
		u.firstCallRecorded = true
		if u.firstExecRecorded {
			u.execWarmPromptTok += p.InputTokens
			if p.CachedPromptTokens > 0 {
				u.execWarmCachedTok += p.CachedPromptTokens
			}
		}
		u.firstExecRecorded = true
	}
	if p.CachedPromptTokens > 0 {
		u.totalCachedTok += p.CachedPromptTokens
	}
	if p.OutputTokens > 0 {
		u.totalOutputTok += p.OutputTokens
	}
	if p.ReasoningTokens > 0 {
		u.totalReasoningTok += p.ReasoningTokens
	}
	n := p.LengthTruncations
	if n == 0 && p.FinishReason == "length" {
		n = 1
	}
	u.lengthTruncations += n
	if p.RetriedNoThinking {
		u.starvationRetries++
	}
	if p.TotalMs > 0 {
		u.totalLLMMs += p.TotalMs
	}
	if p.TokensPerSec > 0 {
		u.tpsSum += p.TokensPerSec
		u.tpsCnt++
	}
}

func (r *optimizeRun) recordPlanTokens(pl ExecutionPlan) {
	r.mu.Lock()
	defer r.mu.Unlock()
	u := &r.usage
	if pl.InputTokens > 0 {
		u.totalPromptTok += pl.InputTokens
		if u.firstCallRecorded {
			u.warmPromptTok += pl.InputTokens
			if pl.CachedPromptTokens > 0 {
				u.warmCachedTok += pl.CachedPromptTokens
			}
		}
		u.firstCallRecorded = true
	}
	if pl.CachedPromptTokens > 0 {
		u.totalCachedTok += pl.CachedPromptTokens
	}
	if pl.OutputTokens > 0 {
		u.totalOutputTok += pl.OutputTokens
	}
	if pl.ReasoningTokens > 0 {
		u.totalReasoningTok += pl.ReasoningTokens
	}
	n := pl.LengthTruncations
	if n == 0 && pl.FinishReason == "length" {
		n = 1
	}
	u.lengthTruncations += n
	if pl.RetriedNoThinking {
		u.starvationRetries++
	}
	if pl.TotalMs > 0 {
		u.totalLLMMs += pl.TotalMs
	}
	if pl.TokensPerSec > 0 {
		u.tpsSum += pl.TokensPerSec
		u.tpsCnt++
	}
}
