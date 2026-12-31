package harness

import (
	"fmt"
	"math"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
)

const (
	DefaultScreenCostCeilingRatio = 1.03
	DefaultSelectionCostRatio     = 1.00
)

// HarnessCaseMetric records quality and whole-trajectory token accounting (arXiv:2612.22689 §3.2 Eq. 1)
// plus cache-aware / GPU-time fields (arXiv:2612.36303 §4.2) for a single task under one harness candidate.
type HarnessCaseMetric struct {
	Score               float64 `json:"score"`
	Speedup             float64 `json:"speedup,omitempty"`
	InputTokens         int     `json:"input_tokens,omitempty"`
	UncachedInputTokens int     `json:"uncached_input_tokens,omitempty"`
	CacheCreationTokens int     `json:"cache_creation_tokens,omitempty"`
	CachedInputTokens   int     `json:"cached_input_tokens,omitempty"`
	OutputTokens        int     `json:"output_tokens,omitempty"`
	Calls               int     `json:"calls,omitempty"`
	Candidates          int     `json:"candidates,omitempty"`
	GPUSeconds          float64 `json:"gpu_seconds,omitempty"`
	ZeroTokensVerified  bool    `json:"zero_tokens_verified,omitempty"`
}

// normalized is the one rule for token totals: input_tokens is the sum of its cache split when only
// the split is reported. Codex and OpenAI count the cached part inside input_tokens and send no uncached
// part, so that part is the remainder. Contradictory accounting is an error.
func (m HarnessCaseMetric) normalized() (HarnessCaseMetric, error) {
	if min(m.InputTokens, m.UncachedInputTokens, m.CacheCreationTokens, m.CachedInputTokens, m.OutputTokens, m.Calls) < 0 {
		return m, fmt.Errorf("negative token or call count")
	}
	if parts := m.CacheCreationTokens + m.CachedInputTokens; m.UncachedInputTokens == 0 && parts > 0 && m.InputTokens > parts {
		m.UncachedInputTokens = m.InputTokens - parts
	}
	if split := m.UncachedInputTokens + m.CacheCreationTokens + m.CachedInputTokens; split > 0 {
		if m.InputTokens > 0 && m.InputTokens != split {
			return m, fmt.Errorf("input_tokens %d disagrees with its cache split %d", m.InputTokens, split)
		}
		m.InputTokens = split
	}
	if m.ZeroTokensVerified && (m.InputTokens > 0 || m.OutputTokens > 0) {
		return m, fmt.Errorf("zero_tokens_verified with %d input and %d output tokens", m.InputTokens, m.OutputTokens)
	}
	return m, nil
}

// TotalTokens returns whole-episode input + output tokens across all calls of this task.
func (m HarnessCaseMetric) TotalTokens() int {
	// best-effort: contradictory counts are kept as reported, and HasTokenAccounting tells the caller
	n, _ := m.normalized()
	return n.InputTokens + n.OutputTokens
}

// HasTokenAccounting reports whether token usage was explicitly recorded for this task
// (either positive token counts or ZeroTokensVerified). Contradictory accounting does not count.
func (m HarnessCaseMetric) HasTokenAccounting() bool {
	n, err := m.normalized()
	return err == nil && (n.ZeroTokensVerified || n.InputTokens+n.OutputTokens > 0)
}

// CacheWeightedTokenUnits returns billed-equivalent token units delegating to datarsi.BilledEquivalentTokens.
func (m HarnessCaseMetric) CacheWeightedTokenUnits() float64 {
	// best-effort: contradictory counts are kept as reported, and HasTokenAccounting tells the caller
	n, _ := m.normalized()
	if n.UncachedInputTokens > 0 || n.CacheCreationTokens > 0 || n.CachedInputTokens > 0 {
		return datarsi.BilledEquivalentTokens(n.UncachedInputTokens, n.CacheCreationTokens, n.CachedInputTokens, n.OutputTokens)
	}
	return datarsi.BilledEquivalentTokens(n.InputTokens, 0, 0, n.OutputTokens)
}

// SummarizeCaseMetrics populates scores, passed counts, and mean token/call statistics on an outcome.
func SummarizeCaseMetrics(label string, metrics map[int]HarnessCaseMetric, nTasks int) HarnessArmOutcome {
	scores := make(map[int]float64, len(metrics))
	passed := 0
	var totIn, totOut, totCalls, missingTok int
	var sumScore, totCacheWeighted, sumLogSpeedup float64
	var speedupCount int
	for idx, m := range metrics {
		scores[idx] = m.Score
		sumScore += m.Score
		if m.Score >= 1.0 {
			passed++
		}
		if m.Speedup > 0 {
			sumLogSpeedup += math.Log(m.Speedup)
			speedupCount++
		}
		n, err := m.normalized()
		if err != nil || (!n.ZeroTokensVerified && n.InputTokens+n.OutputTokens <= 0) {
			missingTok++
		}
		totIn += n.InputTokens
		totOut += n.OutputTokens
		totCalls += n.Calls
		totCacheWeighted += n.CacheWeightedTokenUnits()
	}
	if nTasks > len(metrics) {
		missingTok += nTasks - len(metrics)
	}
	totTok := totIn + totOut
	var meanTok, meanCalls, outPerCall, geomeanSpeedup float64
	if speedupCount > 0 {
		geomeanSpeedup = math.Exp(sumLogSpeedup / float64(speedupCount))
	}
	if nTasks > 0 {
		meanTok = float64(totTok) / float64(nTasks)
		meanCalls = float64(totCalls) / float64(nTasks)
	}
	if totCalls > 0 {
		outPerCall = float64(totOut) / float64(totCalls)
	}
	return HarnessArmOutcome{
		Label:                    label,
		CaseScores:               scores,
		CaseMetrics:              metrics,
		Passed:                   passed,
		TotalScore:               sumScore,
		GeomeanSpeedup:           geomeanSpeedup,
		TotalInputTokens:         totIn,
		TotalOutputTokens:        totOut,
		TotalTokens:              totTok,
		TotalCacheWeightedTokens: totCacheWeighted,
		TotalCalls:               totCalls,
		MeanTokens:               meanTok,
		MeanCalls:                meanCalls,
		OutputPerCall:            outPerCall,
		MissingTokenTasks:        missingTok,
		TokenAccountingComplete:  nTasks > 0 && missingTok == 0,
	}
}

func combineArmOutcomes(label string, screen HarnessArmOutcome, nScreen int, expand HarnessArmOutcome, nExpand int) HarnessArmOutcome {
	merged := make(map[int]HarnessCaseMetric, nScreen+nExpand)
	for i := 0; i < nScreen; i++ {
		if m, ok := screen.CaseMetrics[i]; ok {
			merged[i] = m
		} else {
			merged[i] = HarnessCaseMetric{Score: screen.CaseScores[i]}
		}
	}
	for j := 0; j < nExpand; j++ {
		if m, ok := expand.CaseMetrics[j]; ok {
			merged[nScreen+j] = m
		} else {
			merged[nScreen+j] = HarnessCaseMetric{Score: expand.CaseScores[j]}
		}
	}
	return SummarizeCaseMetrics(label, merged, nScreen+nExpand)
}

// JointSolvedEfficiency compares candidate vs baseline token cost strictly on tasks solved by BOTH
// policies (score >= 1.0), exposing AppWorld-style "fail-faster fake token savings" (arXiv:2612.22689 §5.4 & App. H.2).
type JointSolvedEfficiency struct {
	JointSolvedTasks       int     `json:"joint_solved_tasks"`
	MissingTokenJointTasks int     `json:"missing_token_joint_tasks,omitempty"`
	BaselineTokens         int     `json:"baseline_tokens"`
	CandidateTokens        int     `json:"candidate_tokens"`
	TokenRatio             float64 `json:"token_ratio"`
}

func ComputeJointSolvedEfficiency(base, cand HarnessArmOutcome, nTasks int) JointSolvedEfficiency {
	var res JointSolvedEfficiency
	for i := 0; i < nTasks; i++ {
		bm, bok := base.CaseMetrics[i]
		cm, cok := cand.CaseMetrics[i]
		if !bok || !cok {
			continue
		}
		if bm.Score >= 1.0 && cm.Score >= 1.0 {
			res.JointSolvedTasks++
			if !bm.HasTokenAccounting() || !cm.HasTokenAccounting() {
				res.MissingTokenJointTasks++
			}
			res.BaselineTokens += bm.TotalTokens()
			res.CandidateTokens += cm.TotalTokens()
		}
	}
	if res.BaselineTokens > 0 && res.MissingTokenJointTasks == 0 {
		res.TokenRatio = float64(res.CandidateTokens) / float64(res.BaselineTokens)
	} else if res.JointSolvedTasks > 0 && res.CandidateTokens == 0 && res.MissingTokenJointTasks == 0 {
		res.TokenRatio = 1.0
	}
	return res
}

// DetectCavemanParadox returns a non-empty reason when a candidate shortened per-call output
// yet triggered more calls and increased whole-task token cost (arXiv:2612.22689 Fig. 1).
func DetectCavemanParadox(base, cand HarnessArmOutcome) string {
	if base.TotalTokens <= 0 || base.TotalCalls <= 0 || cand.TotalCalls <= 0 {
		return ""
	}
	if cand.OutputPerCall < base.OutputPerCall && cand.TotalCalls > base.TotalCalls && cand.TotalTokens > base.TotalTokens {
		return fmt.Sprintf(
			"caveman_paradox: output/call fell (%.1f -> %.1f) while calls rose (%d -> %d) and whole-task tokens increased (%d -> %d)",
			base.OutputPerCall, cand.OutputPerCall, base.TotalCalls, cand.TotalCalls, base.TotalTokens, cand.TotalTokens,
		)
	}
	return ""
}

// CheckCandidateEfficiencyGate evaluates cost ceiling, Caveman paradox, and jointly-solved net savings.
func CheckCandidateEfficiencyGate(
	label string,
	base, cand HarnessArmOutcome,
	nTasks int,
	maxCostRatio float64,
	requireJointSavings bool,
) (ok bool, joint JointSolvedEfficiency, reason string) {
	joint = ComputeJointSolvedEfficiency(base, cand, nTasks)
	if requireJointSavings && (!base.TokenAccountingComplete || !cand.TokenAccountingComplete || joint.MissingTokenJointTasks > 0) {
		return false, joint, fmt.Sprintf(
			"candidate %s missing token accounting for net-savings check (base_missing=%d cand_missing=%d joint_missing=%d)",
			label, base.MissingTokenTasks, cand.MissingTokenTasks, joint.MissingTokenJointTasks,
		)
	}
	if maxCostRatio > 0 && (base.TotalTokens > 0 || base.TokenAccountingComplete) && !cand.TokenAccountingComplete {
		return false, joint, fmt.Sprintf(
			"candidate %s missing token accounting (%d unbilled task(s)) against billed baseline",
			label, cand.MissingTokenTasks,
		)
	}
	if paradox := DetectCavemanParadox(base, cand); paradox != "" {
		if maxCostRatio > 0 && float64(cand.TotalTokens) > maxCostRatio*float64(base.TotalTokens)+1e-9 {
			return false, joint, fmt.Sprintf("candidate %s rejected (%s)", label, paradox)
		}
	}
	if maxCostRatio > 0 {
		if base.TotalTokens > 0 {
			ratio := float64(cand.TotalTokens) / float64(base.TotalTokens)
			if ratio > maxCostRatio+1e-9 {
				return false, joint, fmt.Sprintf(
					"candidate %s exceeded token cost ceiling (ratio=%.3f > %.3f; %d vs %d tokens)",
					label, ratio, maxCostRatio, cand.TotalTokens, base.TotalTokens,
				)
			}
		} else if base.TokenAccountingComplete && cand.TotalTokens > 0 {
			return false, joint, fmt.Sprintf(
				"candidate %s exceeded token cost ceiling (%d vs 0 verified baseline tokens)",
				label, cand.TotalTokens,
			)
		}
	}
	if requireJointSavings {
		if joint.JointSolvedTasks == 0 {
			return false, joint, fmt.Sprintf("candidate %s has 0 jointly-solved tasks with baseline for net-savings check", label)
		}
		if joint.CandidateTokens >= joint.BaselineTokens {
			if cand.TotalTokens < base.TotalTokens {
				return false, joint, fmt.Sprintf(
					"candidate %s rejected (fail_fast_illusion: overall tokens %d < %d only from failed tasks; jointly-solved ratio=%.3f on %d tasks)",
					label, cand.TotalTokens, base.TotalTokens, joint.TokenRatio, joint.JointSolvedTasks,
				)
			}
			return false, joint, fmt.Sprintf(
				"candidate %s did not reduce tokens on jointly-solved tasks (ratio=%.3f, %d vs %d tokens)",
				label, joint.TokenRatio, joint.CandidateTokens, joint.BaselineTokens,
			)
		}
	}
	return true, joint, ""
}

// ComputeBreakEvenTasks computes ceil(searchTotalTokens / meanTokensSavedPerTask) (arXiv:2612.22689 §5.5).
// Returns (breakEvenTasks, hasSavings). When meanTokensSavedPerTask <= 0, hasSavings is false.
func ComputeBreakEvenTasks(searchTotalTokens int, baseMeanTokens, candMeanTokens float64) (int, bool) {
	saved := baseMeanTokens - candMeanTokens
	if saved <= 1e-9 {
		return 0, false
	}
	if searchTotalTokens <= 0 {
		return 0, true
	}
	return int(math.Ceil(float64(searchTotalTokens) / saved)), true
}
