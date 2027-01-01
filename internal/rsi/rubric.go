package rsi

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// BehavioralRubric captures an implementation-agnostic operational requirement for an agent
// driving kernel campaigns: (desired behavior, applicable context, non-applicable boundary, evidence IDs).
// Unlike CandidateCard (which encodes GPU kernel techniques), a BehavioralRubric governs how the
// external coding agent uses campaign operations and can be realized as either Structural engine hints
// (in campaign_next) or Guidance lines (for compact skill refinement).
type BehavioralRubric struct {
	ID            string   `json:"id"`
	Behavior      string   `json:"behavior"`
	Applicability string   `json:"applicability,omitempty"`
	Boundary      string   `json:"boundary"`
	WhenGuard     string   `json:"when_guard,omitempty"`
	BoundaryGuard string   `json:"boundary_guard,omitempty"`
	ActionKey     string   `json:"action_key,omitempty"`
	Polarity      string   `json:"polarity,omitempty"`
	EvidenceIDs   []string `json:"evidence_ids"`
}

var rubricImplCoupledRe = regexp.MustCompile(`(?i)(?:CLAUDE|AGENTS|SKILL|STATUS)\.md\b|\b[\w./-]+\.(?:go|rs|py|sh|cu|hip|json)\b`)

// ValidateBehavioralRubric ensures a rubric is implementation-independent, specifies non-trivial
// applicability and counter-condition boundary clauses, and cites concrete execution evidence.
func ValidateBehavioralRubric(r BehavioralRubric) error {
	if strings.TrimSpace(r.ID) == "" {
		return errors.New("rubric id is required")
	}
	beh := strings.TrimSpace(r.Behavior)
	app := strings.TrimSpace(r.Applicability)
	bnd := strings.TrimSpace(r.Boundary)
	if len([]rune(beh)) < 12 {
		return errors.New("behavior must be at least 12 characters")
	}
	if rubricImplCoupledRe.MatchString(beh) {
		return errors.New("behavior must remain independent of concrete source or prompt file names")
	}
	if len([]rune(app)) < 12 {
		return errors.New("applicability must be at least 12 characters")
	}
	if len([]rune(bnd)) < 12 {
		return errors.New("boundary must be at least 12 characters stating when NOT to apply")
	}
	if strings.EqualFold(app, bnd) {
		return errors.New("boundary must not duplicate applicability")
	}
	hasEv := false
	for _, e := range r.EvidenceIDs {
		if strings.TrimSpace(e) != "" {
			hasEv = true
			break
		}
	}
	if !hasEv {
		return errors.New("evidence_ids must cite at least one submission or episode")
	}
	return validateRubricFormalGuard(r)
}

type parsedSubOutcome struct {
	Verdict    string  `json:"verdict"`
	ErrorStage string  `json:"error_stage"`
	Accepted   bool    `json:"accepted"`
	GainVsPar  float64 `json:"gain_vs_parent_pct"`
	GainVsBas  float64 `json:"gain_vs_baseline_pct"`
}

func parseSubOutcome(raw string) parsedSubOutcome {
	var o parsedSubOutcome
	_ = json.Unmarshal([]byte(raw), &o)
	o.Verdict = verify.CanonicalVerdict(o.Verdict, o.ErrorStage)
	return o
}

func isHardFailureVerdict(v string) bool {
	if verify.IsBrokenSource(v, "") {
		return true
	}
	switch verify.CanonicalVerdict(v, "") {
	case "RUNTIME_ERROR", "TIMEOUT", "EVALUATION_ERROR":
		return true
	}
	return false
}

func isLocalArithmeticFamily(fam string) bool {
	f := strings.ToLower(strings.TrimSpace(fam))
	for _, kw := range []string{"unroll", "register", "fma", "math", "knob", "sweep", "flag"} {
		if strings.Contains(f, kw) {
			return true
		}
	}
	return false
}

func isSlowerThanParentVerdict(o parsedSubOutcome) bool {
	return !o.Accepted && verify.IsSlowerVerdict(o.Verdict)
}

// TrailingSlowerStreak returns the IDs of consecutive trailing valid submissions that were
// slower than their parent or produced no speedup. Noisy/inconclusive verdicts are skipped;
// hard compile/correctness failures or any accepted/faster submission reset the streak.
func TrailingSlowerStreak(subs []store.Submission) []string {
	var streak []string
	for _, s := range subs {
		if !s.Terminal() || s.State == store.SubmissionInfra || s.State == store.SubmissionVoid {
			continue
		}
		if s.Purpose == "ablate" || s.Purpose == store.PurposeConfirm {
			continue
		}
		o := parseSubOutcome(s.ResultJSON)
		switch o.Verdict {
		case "NOISY", "INCONCLUSIVE", "CHECK_MEASUREMENT", "CONTROL_ONLY", "":
			continue
		}
		if isSlowerThanParentVerdict(o) {
			streak = append(streak, s.ID)
			continue
		}
		if o.Accepted || o.Verdict == "PASS_FASTER" || o.Verdict == "GAIN" || isHardFailureVerdict(o.Verdict) {
			streak = streak[:0]
		}
	}
	return streak
}

// DiagnoseCampaignSubmissions inspects finished campaign submissions and workload tags to surface
// up to 3 active, evidence-grounded behavioral rubrics whose applicability holds and boundary is not triggered.
func DiagnoseCampaignSubmissions(subs []store.Submission, workloadTags []string) []BehavioralRubric {
	return DiagnoseCampaignSubmissionsWithPolicy(subs, workloadTags, 3)
}

// DiagnoseCampaignSubmissionsWithPolicy evaluates behavioral rubrics using a configurable
// maxFailedRepairs streak threshold (driven by live SurfaceSpec HintPolicy.MaxFailedRepairs).
func DiagnoseCampaignSubmissionsWithPolicy(subs []store.Submission, workloadTags []string, maxFailedRepairs int) []BehavioralRubric {
	if maxFailedRepairs <= 0 {
		maxFailedRepairs = 3
	}
	if len(subs) == 0 {
		return nil
	}
	var finished []store.Submission
	scoredSHAs := make(map[string]bool)
	ablateCount := 0
	for _, s := range subs {
		if !s.Terminal() || s.State == store.SubmissionInfra || s.State == store.SubmissionVoid {
			continue
		}
		if s.Purpose == "ablate" {
			ablateCount++
		}
		if s.Purpose == "score" {
			scoredSHAs[s.SourceSHA256] = true
		}
		finished = append(finished, s)
	}
	if len(finished) == 0 {
		return nil
	}

	// Build deterministic formal guard state from submission history and workload tags.
	slowerStreak := TrailingSlowerStreak(finished)
	type dirKey struct{ parent, family string }
	failStreak := make(map[dirKey][]string)
	for _, s := range finished {
		if s.Purpose == "ablate" {
			continue
		}
		k := dirKey{parent: s.ParentSHA256, family: strings.ToLower(strings.TrimSpace(s.Family))}
		if k.family == "" {
			continue
		}
		o := parseSubOutcome(s.ResultJSON)
		if isHardFailureVerdict(o.Verdict) {
			failStreak[k] = append(failStreak[k], s.ID)
			continue
		}
		switch verify.OutcomeOf(o.Verdict, "") {
		case verify.OutcomeFaster, verify.OutcomeSlower, verify.OutcomeMixed, verify.OutcomeUndecided, verify.OutcomeUntimed:
			delete(failStreak, k) // the kernel was correct, also when it was slow
		}
	}
	var worstStreak []string
	for _, ids := range failStreak {
		if len(ids) >= maxFailedRepairs && len(ids) > len(worstStreak) {
			worstStreak = ids
		}
	}
	slowerN := int64(len(slowerStreak))
	failN := int64(len(worstStreak))
	ablateN := int64(ablateCount)
	guardState := verify.ProjectGuardState(verify.GuardProjectionInput{
		WorkloadTags: workloadTags,
		SlowerStreak: &slowerN,
		FailStreak:   &failN,
		AblateCount:  &ablateN,
	})

	var out []BehavioralRubric
	var guardPool []verify.GuardedActionItem
	addIfValid := func(r BehavioralRubric) {
		if len(out) >= 3 {
			return
		}
		if !admitRubricWithFormalGuard(r, guardState, &guardPool) {
			return
		}
		out = append(out, r)
	}

	// 1. Quick winner never promoted via score submission.
	var unscoredQuickIDs []string
	for _, s := range finished {
		if s.Purpose != "quick" || scoredSHAs[s.SourceSHA256] {
			continue
		}
		o := parseSubOutcome(s.ResultJSON)
		if o.Verdict == "PASS_FASTER" || (o.Verdict == "GAIN" && o.GainVsPar > 0) {
			unscoredQuickIDs = append(unscoredQuickIDs, s.ID)
		}
	}
	if len(unscoredQuickIDs) > 0 {
		addIfValid(BehavioralRubric{
			ID:            "promote-verified-quick-winner",
			Behavior:      "Submit a quick-verified faster candidate unchanged for full scoring before exploring new edits.",
			Applicability: "When a quick evaluation beats both parent and baseline without a matching full-score submission.",
			Boundary:      "Do not promote quick evaluations whose verdict is noisy, inconclusive, slower, or already scored.",
			ActionKey:     "promote_quick_winner",
			Polarity:      "positive",
			EvidenceIDs:   unscoredQuickIDs,
		})
	}

	// 2. Repeated hard failures (>= maxFailedRepairs) on the same (parent_sha, family) tunnel vision.
	if len(worstStreak) >= maxFailedRepairs {
		addIfValid(BehavioralRubric{
			ID:            "pivot-after-three-failed-repairs",
			Behavior:      "Abandon a failing edit approach or switch parent after three consecutive compile or correctness failures in the same direction.",
			Applicability: "When three submissions on the same parent and family fail compilation, lint, or correctness checks.",
			Boundary:      "Exclude transient infrastructure errors, voided runs, or directions retried on a structurally new parent.",
			WhenGuard:     fmt.Sprintf("fail_streak >= %d", maxFailedRepairs),
			ActionKey:     "local_repair_retry",
			Polarity:      "negative",
			EvidenceIDs:   worstStreak[len(worstStreak)-maxFailedRepairs:],
		})
	}

	// 2b. Repeated valid-but-slower submissions (>= 3 in a row): force structural pivot beyond knob retuning.
	if len(slowerStreak) >= 3 {
		addIfValid(BehavioralRubric{
			ID:            "pivot-structure-after-three-slower",
			Behavior:      "Stop retuning tile sizes or knobs on the current kernel layout after three consecutive slower results; change parallelization axis, loop reduction structure, or kernel split-fusion decomposition.",
			Applicability: "When three or more consecutive valid candidate evaluations are slower than the parent or yield no speedup.",
			Boundary:      "Do not trigger when candidates fail compilation or correctness checks, or immediately after an edit beats the parent.",
			WhenGuard:     "slower_streak >= 3",
			ActionKey:     "knob_micro_retune",
			Polarity:      "negative",
			EvidenceIDs:   slices.Clone(slowerStreak),
		})
	}

	// 3. Input sparsity / non-unit stride ignored while local arithmetic tweaks stall.
	tagSet := make(map[string]bool, len(workloadTags))
	for _, wt := range workloadTags {
		tagSet[strings.ToLower(strings.TrimSpace(wt))] = true
	}
	hasIrregularInput := tagSet["sparse_valid"] || tagSet["non_unit_stride"] || tagSet["scattered_access"]
	if hasIrregularInput {
		var stalledLocal []string
		for _, s := range finished {
			if s.Purpose == "ablate" || !isLocalArithmeticFamily(s.Family) {
				continue
			}
			o := parseSubOutcome(s.ResultJSON)
			if !o.Accepted && o.Verdict != "PASS_FASTER" && o.Verdict != "GAIN" {
				stalledLocal = append(stalledLocal, s.ID)
			}
		}
		if len(stalledLocal) >= 2 {
			addIfValid(BehavioralRubric{
				ID:            "target-irregular-input-traffic",
				Behavior:      "Restructure memory coalescing or skip invalid tiles when input statistics show sparse validity or non-unit strides.",
				Applicability: "When real workload tensors exhibit sparse valid fractions or non-contiguous strides and arithmetic micro-tuning stalls.",
				Boundary:      "Do not apply when input tensors are dense and unit-stride or when profiler confirms pure compute saturation.",
				WhenGuard:     "stride_regime in ['ragged_paged', 'outer_strided', 'inner_strided']",
				BoundaryGuard: "bottleneck == 'compute_mma'",
				ActionKey:     "coalesce_or_skip_invalid",
				Polarity:      "positive",
				EvidenceIDs:   stalledLocal[len(stalledLocal)-2:],
			})
		}
	}

	// 4. Multiple unrewarded candidate edits without measuring stage upper bounds via ablate.
	if ablateCount == 0 {
		var unrewarded []string
		for _, s := range finished {
			o := parseSubOutcome(s.ResultJSON)
			// A kernel that never ran correctly says nothing about how fast a stage can get.
			if !o.Accepted && o.Verdict != "PASS_FASTER" && o.Verdict != "GAIN" && !isHardFailureVerdict(o.Verdict) {
				unrewarded = append(unrewarded, s.ID)
			}
		}
		if len(unrewarded) >= 2 {
			addIfValid(BehavioralRubric{
				ID:            "ablate-stage-ceiling-before-rewrite",
				Behavior:      "Measure a stage's maximum latency headroom with an ablation submission before investing in multi-step rewrites.",
				Applicability: "When two or more correct candidates bring no speedup and no stage ablation has been measured yet.",
				Boundary:      "Skip ablation for trivial single-loop kernels or stages whose latency ceiling was already measured.",
				WhenGuard:     "ablate_count == 0",
				BoundaryGuard: "ablate_count >= 1",
				ActionKey:     "stage_ablation",
				Polarity:      "positive",
				EvidenceIDs:   unrewarded[len(unrewarded)-2:],
			})
		}
	}

	slices.SortFunc(out, func(a, b BehavioralRubric) int { return strings.Compare(a.ID, b.ID) })
	return out
}

// RenderRubricGuidance formats behavioral rubrics into concise single-line guidance items
// suitable for compact skill or prompt review, keeping applicability and boundary explicit.
func RenderRubricGuidance(rubrics []BehavioralRubric) []string {
	if len(rubrics) == 0 {
		return nil
	}
	lines := make([]string, 0, len(rubrics))
	for _, r := range rubrics {
		lines = append(lines, fmt.Sprintf("[%s] %s (When: %s | Not when: %s)", r.ID, r.Behavior, r.Applicability, r.Boundary))
	}
	return lines
}
