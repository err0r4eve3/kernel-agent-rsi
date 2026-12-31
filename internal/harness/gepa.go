package harness

import (
	"fmt"
	"maps"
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
	// Backends and WaveWidths limit the rule to the hardware it is about; empty means all hardware.
	// On an unknown target a limited rule only warns.
	Backends   []string `json:"backends,omitempty"`
	WaveWidths []int    `json:"wave_widths,omitempty"`
	// APIName is the name that a name rule is about, as apiNames writes it. It decides instead of Pattern, which
	// also matches comments and names that the kernel defines itself.
	APIName string `json:"api_name,omitempty"`
}

// RuleReplayCase is a labeled positive/negative fixture for two-sided rule promotion gating.
type RuleReplayCase struct {
	Name      string
	Source    string
	Arch      string     // hardware name; "" when unknown
	ExpectHit bool       // true = known-bad sample that should be caught; false = legal kernel (must NOT trigger)
	Target    RuleTarget // overrides Arch when it is set
}

// RuleGateResult reports whether a proposed verifier rule update passed two-sided replay gating.
type RuleGateResult struct {
	Approved       bool
	BaseHits       int
	CandidateHits  int
	FalsePositives []string
	PrunedRuleIDs  []string
	Errors         []string
	MergedRules    []VerifierRule
}

func isVacuousRulePattern(pat string) bool {
	p := strings.TrimSpace(pat)
	switch p {
	case ".*", ".+", "^.*$", "^.+$", `\s*`, `\S*`, `(?s).*`, `(?s).+`:
		return true
	}
	// Bare unanchored short alphanumeric strings (< 3 runes) match arbitrary identifiers.
	if len([]rune(p)) < 3 {
		allAlnum := true
		for _, r := range p {
			if !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_') {
				allAlnum = false
				break
			}
		}
		if allAlnum {
			return true
		}
	}
	return false
}

func compileRules(rules, live []VerifierRule) ([]scopedRegexp, []string) {
	compiled := make([]scopedRegexp, 0, len(rules))
	seenID := make(map[string]bool, len(rules))
	var errs []string
	for i, r := range rules {
		pat := strings.TrimSpace(r.Pattern)
		if strings.TrimSpace(r.ID) == "" || pat == "" {
			errs = append(errs, fmt.Sprintf("rule[%d]: id and pattern are required", i))
			continue
		}
		if seenID[r.ID] {
			errs = append(errs, fmt.Sprintf("rule %q: duplicate rule id", r.ID))
			continue
		}
		seenID[r.ID] = true
		re, err := regexp.Compile(pat)
		if err != nil {
			errs = append(errs, fmt.Sprintf("rule %q: invalid regex: %v", r.ID, err))
			continue
		}
		compiled = append(compiled, scopedRegexp{re, r, isLiveRule(r, live)})
	}
	return compiled, errs
}

func countHits(compiled []scopedRegexp, replay []RuleReplayCase) (badHits int, fps []string) {
	for _, tc := range replay {
		hit := false
		for _, re := range compiled {
			if re.hits(tc) {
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
	baseCompiled, baseErrs := compileRules(existing, existing)
	if len(baseErrs) > 0 {
		res.Errors = baseErrs
		return res, fmt.Errorf("existing rules invalid: %s", strings.Join(baseErrs, "; "))
	}
	propCompiled, propErrs := compileRules(proposed, existing)
	if len(propErrs) > 0 {
		res.Errors = propErrs
		return res, nil
	}
	for _, r := range proposed {
		if isVacuousRulePattern(r.Pattern) {
			res.Errors = append(res.Errors, fmt.Sprintf("rule %q rejected: vacuous or degenerate pattern %q", r.ID, r.Pattern))
			return res, nil
		}
	}

	totalBad := 0
	totalLegal := 0
	for _, tc := range replaySuite {
		if tc.ExpectHit {
			totalBad++
		} else {
			totalLegal++
		}
	}
	if totalLegal == 0 {
		res.Errors = append(res.Errors, "anchor guard requires >=1 legal sample (ExpectHit=false) to prevent vacuous always-reject verifier collapse")
		return res, nil
	}

	// Build unpruned merged set first so any proposed rule causing a false positive fails closed.
	existingIdx := make(map[string]int, len(existing))
	fullMerged := make([]VerifierRule, 0, len(existing)+len(proposed))
	for i, r := range existing {
		existingIdx[r.ID] = i
		fullMerged = append(fullMerged, r)
	}
	fullByID := maps.Clone(existingIdx)
	for _, r := range proposed {
		if idx, ok := fullByID[r.ID]; ok {
			fullMerged[idx] = r
		} else {
			fullByID[r.ID] = len(fullMerged)
			fullMerged = append(fullMerged, r)
		}
	}
	fullCompiled, _ := compileRules(fullMerged, existing)
	baseHits, _ := countHits(baseCompiled, replaySuite)
	_, candFPs := countHits(fullCompiled, replaySuite)
	res.BaseHits = baseHits
	res.FalsePositives = candFPs

	if len(candFPs) > 0 {
		res.Errors = append(res.Errors, fmt.Sprintf("false positives on legal samples: %v", candFPs))
		return res, nil
	}
	if totalBad == 0 {
		res.Errors = append(res.Errors, "no negative replay cases to validate recall gain")
		return res, nil
	}

	// Separate same-ID overrides of existing rules from net-new proposed rules.
	merged := make([]VerifierRule, len(existing))
	copy(merged, existing)
	keptOverrides := 0
	var netNew []VerifierRule
	var netNewCompiled []scopedRegexp
	for i, r := range proposed {
		if idx, isOverride := existingIdx[r.ID]; isOverride {
			oldHits, _ := countHits(baseCompiled[idx:idx+1], replaySuite)
			newHits, _ := countHits(propCompiled[i:i+1], replaySuite)
			if newHits < oldHits {
				res.Errors = append(res.Errors, fmt.Sprintf("override for rule %q weakens recall (%d -> %d)", r.ID, oldHits, newHits))
				return res, nil
			}
			merged[idx] = r
			keptOverrides++
		} else {
			netNew = append(netNew, r)
			netNewCompiled = append(netNewCompiled, propCompiled[i])
		}
	}

	// Greedy marginal-recall detector pruning (arXiv:2610.11464): keep only net-new rules
	// that catch >=1 previously uncovered negative replay case.
	mergedBaseCompiled, _ := compileRules(merged, existing)
	coveredBad := make([]bool, len(replaySuite))
	for idx, tc := range replaySuite {
		if !tc.ExpectHit {
			continue
		}
		for _, re := range mergedBaseCompiled {
			if re.hits(tc) {
				coveredBad[idx] = true
				break
			}
		}
	}
	seenNewID := make(map[string]bool, len(netNew))
	for i, r := range netNew {
		if seenNewID[r.ID] {
			continue
		}
		seenNewID[r.ID] = true
		re := netNewCompiled[i]
		var newlyCovered []int
		for idx, tc := range replaySuite {
			if tc.ExpectHit && !coveredBad[idx] && re.hits(tc) {
				newlyCovered = append(newlyCovered, idx)
			}
		}
		if len(newlyCovered) > 0 {
			merged = append(merged, r)
			for _, idx := range newlyCovered {
				coveredBad[idx] = true
			}
		} else {
			res.PrunedRuleIDs = append(res.PrunedRuleIDs, r.ID)
		}
	}

	mergedCompiled, mergeErrs := compileRules(merged, existing)
	if len(mergeErrs) > 0 {
		res.Errors = mergeErrs
		return res, nil
	}
	candHits, finalFPs := countHits(mergedCompiled, replaySuite)
	if len(finalFPs) > 0 {
		res.FalsePositives = finalFPs
		res.Errors = append(res.Errors, fmt.Sprintf("false positives on legal samples: %v", finalFPs))
		return res, nil
	}
	res.CandidateHits = candHits
	if candHits <= baseHits && !(totalBad > 0 && candHits == totalBad && keptOverrides > 0) {
		res.Errors = append(res.Errors, fmt.Sprintf("proposed rules do not improve recall (%d -> %d / %d)", baseHits, candHits, totalBad))
		return res, nil
	}
	res.Approved = true
	res.MergedRules = merged
	return res, nil
}
