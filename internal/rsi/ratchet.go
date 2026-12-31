package rsi

import (
	"cmp"
	"fmt"
	"slices"
)

// Default Ratchet controller parameters (arXiv:2605.19576, arXiv:2605.22148).
const (
	DefaultRatchetCapacity    = 24
	DefaultRatchetMinTrials   = 20
	DefaultRatchetEvictMargin = 0.10
)

// RatchetItem tracks online attribution statistics for one active skill, note, or rubric rule.
type RatchetItem struct {
	ID          string `json:"id"`
	Trials      int    `json:"trials"`
	Passes      int    `json:"passes"`
	LastUpdated string `json:"last_updated,omitempty"`
	EvictReason string `json:"evict_reason,omitempty"` // set by RatchetEvict on evicted items
	// Deliveries names the outcomes that are already counted, and EvictedBy the one that caused the eviction.
	Deliveries []string `json:"deliveries,omitempty"`
	EvictedBy  string   `json:"evicted_by,omitempty"`
	// Outcomes holds one character per counted trial in order, "1" for a pass. See RatchetShadow.
	Outcomes string         `json:"outcomes,omitempty"`
	Shadow   *RatchetShadow `json:"shadow,omitempty"`
	fresh    bool           // written or changed by the gated run
}

// EmpiricalContribution returns \hat{c}(s) = 2*\hat{p}(s) - 1 in [-1, 1], or 0 when untested.
func (it RatchetItem) EmpiricalContribution() float64 {
	if it.Trials <= 0 {
		return 0
	}
	p := float64(it.Passes) / float64(it.Trials)
	if p < 0 {
		p = 0
	} else if p > 1 {
		p = 1
	}
	return 2*p - 1
}

// RatchetConfig configures the two non-divergence levers required to prevent library drift:
// (1) hard active capacity cap C, and (2) negative-contribution eviction threshold -\tau after N_min trials.
type RatchetConfig struct {
	Capacity    int     `json:"capacity"`
	MinTrials   int     `json:"min_trials"`
	EvictMargin float64 `json:"evict_margin"`
}

func (c RatchetConfig) withDefaults() RatchetConfig {
	if c.Capacity <= 0 {
		c.Capacity = DefaultRatchetCapacity
	}
	if c.MinTrials <= 0 {
		c.MinTrials = DefaultRatchetMinTrials
	}
	if c.EvictMargin <= 0 {
		c.EvictMargin = DefaultRatchetEvictMargin
	}
	return c
}

// MaxJudgeFalsePositiveRate returns the Curator Dead Region boundary \pi_\tau = (1 - \tau) / 2.
// Once an open-ended evaluator's false-positive rate \rho_{F->P} reaches or exceeds \pi_\tau,
// harmful items have their empirical pass rate padded above the eviction cutoff regardless of sample size.
func MaxJudgeFalsePositiveRate(tau float64) float64 {
	if tau <= 0 {
		tau = DefaultRatchetEvictMargin
	}
	if tau >= 1 {
		return 0
	}
	return (1.0 - tau) / 2.0
}

// ValidateJudgeCalibration verifies that an evaluator's measured false-positive rate lies strictly
// below the Curator Dead Region threshold \pi_\tau = (1 - \tau) / 2.
func ValidateJudgeCalibration(falsePositiveRate, tau float64) error {
	if falsePositiveRate < 0 || falsePositiveRate > 1 {
		return fmt.Errorf("judge false-positive rate %.4f must lie in [0, 1]", falsePositiveRate)
	}
	limit := MaxJudgeFalsePositiveRate(tau)
	if falsePositiveRate >= limit {
		return fmt.Errorf("judge false-positive rate %.4f >= curator dead-region limit %.4f for tau=%.3f", falsePositiveRate, limit, tau)
	}
	return nil
}

// Eviction reasons. A capacity eviction without trials ranks by recency only and says nothing about
// the item's contribution.
const (
	evictDuplicate    = "duplicate_id"
	evictNegative     = "negative_contribution"
	evictNoTrials     = "capacity_without_trials"
	evictLowPlacement = "capacity_low_contribution"
)

// RatchetEvict validates judge calibration (\rho_{F->P} < (1-\tau)/2) and enforces non-divergence
// on an active pool by (1) deduplicating repeated IDs and evicting items with >= MinTrials whose
// empirical contribution \hat{c}(s) <= -EvictMargin (protecting under-sampled items from Hoeffding
// small-sample collapse), and (2) capping the surviving pool to Capacity by evicting lowest contributors.
func RatchetEvict(items []RatchetItem, cfg RatchetConfig, judgeFalsePositiveRate float64) (kept, evicted []RatchetItem, err error) {
	cfg = cfg.withDefaults()
	if err := ValidateJudgeCalibration(judgeFalsePositiveRate, cfg.EvictMargin); err != nil {
		return nil, nil, err
	}
	type indexedItem struct {
		idx int
		it  RatchetItem
	}
	seenID := make(map[string]bool, len(items))
	survivors := make([]indexedItem, 0, len(items))
	for idx, it := range items {
		if it.ID != "" && seenID[it.ID] {
			it.EvictReason = evictDuplicate
			evicted = append(evicted, it)
			continue
		}
		if it.ID != "" {
			seenID[it.ID] = true
		}
		if it.Trials >= cfg.MinTrials && it.EmpiricalContribution() <= -cfg.EvictMargin+1e-12 {
			it.EvictReason = evictNegative
			evicted = append(evicted, it)
			continue
		}
		survivors = append(survivors, indexedItem{idx: idx, it: it})
	}
	if len(survivors) <= cfg.Capacity {
		kept = make([]RatchetItem, 0, len(survivors))
		for _, s := range survivors {
			kept = append(kept, s.it)
		}
		return kept, evicted, nil
	}
	ranked := slices.Clone(survivors)
	slices.SortFunc(ranked, func(a, b indexedItem) int {
		return cmp.Or(
			cmp.Compare(b.it.EmpiricalContribution(), a.it.EmpiricalContribution()),
			compareBool(b.it.fresh, a.it.fresh),
			cmp.Compare(b.it.LastUpdated, a.it.LastUpdated),
			cmp.Compare(a.it.ID, b.it.ID),
			cmp.Compare(a.idx, b.idx),
		)
	})
	keepIdx := make(map[int]bool, cfg.Capacity)
	for _, s := range ranked[:cfg.Capacity] {
		keepIdx[s.idx] = true
	}
	for _, s := range survivors {
		if keepIdx[s.idx] {
			kept = append(kept, s.it)
		} else {
			s.it.EvictReason = evictLowPlacement
			if s.it.Trials <= 0 {
				s.it.EvictReason = evictNoTrials
			}
			evicted = append(evicted, s.it)
		}
	}
	return kept, evicted, nil
}

// compareBool orders false before true.
func compareBool(a, b bool) int {
	switch {
	case a == b:
		return 0
	case a:
		return 1
	}
	return -1
}
