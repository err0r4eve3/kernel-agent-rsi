package harness

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// CaseScoreCandidate pairs a harness candidate tree with per-instance evaluation scores
// for GEPA-style Genetic-Pareto selection (avoiding average-only collapse).
type CaseScoreCandidate struct {
	ID         string
	CaseScores map[int]float64
	Tree       Tree
}

// SelectParetoCandidates retains every candidate that is not strictly dominated
// across all evaluated cases.
func SelectParetoCandidates(cands []CaseScoreCandidate) []CaseScoreCandidate {
	var out []CaseScoreCandidate
	for i, a := range cands {
		if len(a.CaseScores) == 0 {
			continue
		}
		dominated := false
		for j, b := range cands {
			if i == j || len(b.CaseScores) == 0 {
				continue
			}
			if strictlyDominatesScores(b.CaseScores, a.CaseScores) {
				dominated = true
				break
			}
		}
		if !dominated {
			out = append(out, a)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func strictlyDominatesScores(b, a map[int]float64) bool {
	strict := false
	for cid, va := range a {
		vb, ok := b[cid]
		if !ok || vb < va {
			return false
		}
		if vb > va {
			strict = true
		}
	}
	return strict
}

// VerifierRule represents one declarative CAKE-style evolving static check rule.
type VerifierRule struct {
	ID               string   `json:"id"`
	Description      string   `json:"description"`
	Pattern          string   `json:"pattern"`
	Severity         string   `json:"severity"` // "error" | "warning"
	SourceEpisodeIDs []string `json:"source_episode_ids,omitempty"`
}

// RuleReplayCase is a labeled positive/negative fixture for two-sided rule promotion gating.
type RuleReplayCase struct {
	Name      string
	Source    string
	ExpectHit bool // true = known-bad sample that should be caught; false = legal kernel (must NOT trigger)
}

// RuleGateResult reports whether a proposed verifier rule update passed two-sided replay gating.
type RuleGateResult struct {
	Approved       bool
	BaseHits       int
	CandidateHits  int
	FalsePositives []string
	Errors         []string
	MergedRules    []VerifierRule
}

func compileRules(rules []VerifierRule) ([]*regexp.Regexp, []string) {
	compiled := make([]*regexp.Regexp, 0, len(rules))
	var errs []string
	for i, r := range rules {
		if strings.TrimSpace(r.ID) == "" || strings.TrimSpace(r.Pattern) == "" {
			errs = append(errs, fmt.Sprintf("rule[%d]: id and pattern are required", i))
			continue
		}
		re, err := regexp.Compile(r.Pattern)
		if err != nil {
			errs = append(errs, fmt.Sprintf("rule %q: invalid regex: %v", r.ID, err))
			continue
		}
		compiled = append(compiled, re)
	}
	return compiled, errs
}

func countHits(compiled []*regexp.Regexp, replay []RuleReplayCase) (badHits int, fps []string) {
	for _, tc := range replay {
		hit := false
		for _, re := range compiled {
			if re.MatchString(tc.Source) {
				hit = true
				break
			}
		}
		if tc.ExpectHit && hit {
			badHits++
		} else if !tc.ExpectHit && hit {
			fps = append(fps, tc.Name)
		}
	}
	return badHits, fps
}

// ValidateAndPromoteRules enforces fail-closed CAKE-style verifier evolution:
// proposed rules must compile cleanly, cause zero false positives on legal samples,
// and strictly improve detection on known-bad replay cases (or cover all of them).
func ValidateAndPromoteRules(existing, proposed []VerifierRule, replaySuite []RuleReplayCase) (RuleGateResult, error) {
	res := RuleGateResult{}
	baseCompiled, baseErrs := compileRules(existing)
	if len(baseErrs) > 0 {
		res.Errors = baseErrs
		return res, fmt.Errorf("existing rules invalid: %s", strings.Join(baseErrs, "; "))
	}
	propCompiled, propErrs := compileRules(proposed)
	if len(propErrs) > 0 {
		res.Errors = propErrs
		return res, nil
	}

	// Merge by rule ID (proposed overrides existing with same ID).
	merged := make([]VerifierRule, 0, len(existing)+len(proposed))
	byID := make(map[string]int)
	for _, r := range existing {
		byID[r.ID] = len(merged)
		merged = append(merged, r)
	}
	for _, r := range proposed {
		if idx, ok := byID[r.ID]; ok {
			merged[idx] = r
		} else {
			byID[r.ID] = len(merged)
			merged = append(merged, r)
		}
	}
	mergedCompiled := make([]*regexp.Regexp, 0, len(baseCompiled)+len(propCompiled))
	mergedCompiled, _ = compileRules(merged)

	totalBad := 0
	for _, tc := range replaySuite {
		if tc.ExpectHit {
			totalBad++
		}
	}
	baseHits, _ := countHits(baseCompiled, replaySuite)
	candHits, candFPs := countHits(mergedCompiled, replaySuite)
	res.BaseHits = baseHits
	res.CandidateHits = candHits
	res.FalsePositives = candFPs

	if len(candFPs) > 0 {
		res.Errors = append(res.Errors, fmt.Sprintf("false positives on legal samples: %v", candFPs))
		return res, nil
	}
	if totalBad == 0 {
		res.Errors = append(res.Errors, "no negative replay cases to validate recall gain")
		return res, nil
	}
	if candHits <= baseHits {
		res.Errors = append(res.Errors, fmt.Sprintf("proposed rules do not improve recall (%d -> %d / %d)", baseHits, candHits, totalBad))
		return res, nil
	}
	// Prevent any override from weakening an existing rule's recall on bad cases.
	for _, r := range proposed {
		if idx, ok := byID[r.ID]; ok && idx < len(existing) {
			oldHits, _ := countHits(baseCompiled[idx:idx+1], replaySuite)
			newHits, _ := countHits(mergedCompiled[idx:idx+1], replaySuite)
			if newHits < oldHits {
				res.Errors = append(res.Errors, fmt.Sprintf("override for rule %q weakens recall (%d -> %d)", r.ID, oldHits, newHits))
				return res, nil
			}
		}
	}
	res.Approved = true
	res.MergedRules = merged
	return res, nil
}
