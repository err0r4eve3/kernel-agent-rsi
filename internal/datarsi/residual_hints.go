package datarsi

import (
	"errors"
	"fmt"
	"regexp"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	hintMaxHypothesisChars         = 320
	hintMaxOverlookedEvidenceChars = 240
	hintMaxNextDirectionChars      = 320
	hintMaxSuccessCheckChars       = 200
)

var (
	validHintFailureTypes = map[string]bool{
		"localization":   true,
		"planning":       true,
		"implementation": true,
		"verification":   true,
	}
	hintLeakPatternRe = regexp.MustCompile(`(?i)(EXACT_SHAPE_ROUTE|seed\s*[=:]\s*\d+|/testbed/|private_verifier|expected_output\s*=|@triton\.jit|def\s+forward\()`)
	hintSeedPathRe    = regexp.MustCompile(`(?i)\bseed\s*[=:]\s*\d+`)
	hintCodeFenceRe   = regexp.MustCompile("(?s)```.*?```")
	hintAbsPathRe     = regexp.MustCompile(`(?:/[A-Za-z0-9._\-]+){2,}(?:\.[A-Za-z0-9]+)?`)
	hintFloatLitRe    = regexp.MustCompile(`\b[-+]?[0-9]+\.[0-9]{4,}(?:[eE][-+]?[0-9]+)?\b`)
)

// ValidateHintNoLeak enforces the InScribe teacher-diagnosis output contract (arXiv:2612.30546 App. D.3):
// bounded concept-level text only, with zero code blocks, hidden test seeds, exact-shape dicts, or secrets.
func ValidateHintNoLeak(d TeacherDiagnosis) error {
	if !validHintFailureTypes[d.FailureType] {
		return fmt.Errorf("invalid failure_type %q", d.FailureType)
	}
	fields := []struct {
		name  string
		val   string
		limit int
	}{
		{"hypothesis", d.Hypothesis, hintMaxHypothesisChars},
		{"overlooked_evidence", d.OverlookedEvidence, hintMaxOverlookedEvidenceChars},
		{"next_direction", d.NextDirection, hintMaxNextDirectionChars},
		{"success_check", d.SuccessCheck, hintMaxSuccessCheckChars},
	}
	for _, f := range fields {
		if strings.TrimSpace(f.val) == "" {
			return fmt.Errorf("hint field %s must not be empty", f.name)
		}
		if len([]rune(f.val)) > f.limit {
			return fmt.Errorf("hint field %s exceeds %d chars (%d)", f.name, f.limit, len([]rune(f.val)))
		}
		if strings.Contains(f.val, "```") {
			return fmt.Errorf("hint field %s must not contain code fences", f.name)
		}
		if m := hintLeakPatternRe.FindString(f.val); m != "" {
			return fmt.Errorf("hint field %s contains forbidden leak pattern %q", f.name, m)
		}
		if secretKeyRe.MatchString(f.val) || secretBearerRe.MatchString(f.val) {
			return fmt.Errorf("hint field %s contains secret-like material", f.name)
		}
	}
	return nil
}

// SynthesizeResidualDiagnosis builds a concept-level TeacherDiagnosis for an all-failure zero-variance
// residual group while strictly excluding infrastructure-masked attempts (arXiv:2612.30546 §3.1 & §3.3).
func SynthesizeResidualDiagnosis(items []Trajectory, verifier *verify.Client) (TeacherDiagnosis, error) {
	var rep *Trajectory
	for i := range items {
		if items[i].MaskSample || strings.EqualFold(items[i].Verdict, "CONTROL_ONLY") || strings.HasSuffix(items[i].EpisodeID, ":root") {
			continue
		}
		if strings.EqualFold(items[i].Verdict, "GAIN") || strings.EqualFold(items[i].Verdict, "CONFIRMED") {
			return TeacherDiagnosis{}, errors.New("residual group already contains a GAIN/CONFIRMED trajectory")
		}
		if rep == nil {
			rep = &items[i]
		}
	}
	if rep == nil {
		return TeacherDiagnosis{}, errors.New("no valid non-infrastructure failure trajectories in residual group")
	}

	ft, hyp, nextDir, check := mapFailureToDiagnosis(rep.FailClass, rep.Verdict, rep.BottleneckTag)
	rawEv := firstNonEmpty(rep.TraceExcerpt, rep.Summary, rep.FailClass, rep.Verdict)
	cleanEv, err := sanitizeHintEvidence(rawEv, verifier)
	if err != nil {
		return TeacherDiagnosis{}, err
	}
	if cleanEv == "" {
		cleanEv = fmt.Sprintf("Previous valid attempt ended with %s (%s) under %s bottleneck.",
			rep.Verdict, firstNonEmpty(rep.FailClass, "unspecified"), firstNonEmpty(rep.BottleneckTag, "general"))
	}

	diag := TeacherDiagnosis{
		FailureType:        ft,
		Hypothesis:         truncateRunes(hyp, hintMaxHypothesisChars),
		OverlookedEvidence: truncateRunes(cleanEv, hintMaxOverlookedEvidenceChars),
		NextDirection:      truncateRunes(nextDir, hintMaxNextDirectionChars),
		SuccessCheck:       truncateRunes(check, hintMaxSuccessCheckChars),
		Confidence:         "medium",
	}
	if err := ValidateHintNoLeak(diag); err != nil {
		return TeacherDiagnosis{}, err
	}
	return diag, nil
}

func mapFailureToDiagnosis(failClass, verdict, bottleneck string) (ft, hyp, nextDir, check string) {
	fc := strings.ToLower(strings.TrimSpace(failClass))
	vd := verify.CanonicalVerdict(verdict, "")
	bn := firstNonEmpty(strings.TrimSpace(bottleneck), "general")

	switch {
	case strings.Contains(vd, "COMPILE") || strings.Contains(fc, "compile") || strings.Contains(fc, "lint") || strings.Contains(vd, "REJECTED_T0"):
		return "implementation",
			"Kernel failed static checks or compilation before timing could measure execution.",
			"Fix DSL type annotations, module-level constants, and API signatures using minimal single-variable edits before tuning.",
			"Candidate passes T0 static lint and compiles cleanly for the target architecture."
	case strings.Contains(vd, "ORACLE") || strings.Contains(vd, "INCORRECT") || strings.Contains(fc, "precision") || strings.Contains(fc, "numerics"):
		return "verification",
			"Kernel output diverged from the reference beyond numerical or dtype tolerance.",
			"Inspect accumulation precision, reduction ordering, mask boundaries, and output rounding order against the reference semantics.",
			"All shapes and corner cases pass correctness checks within tolerance on fresh inputs."
	case strings.Contains(fc, "spill") || strings.Contains(fc, "register") || strings.Contains(fc, "vgpr") || strings.Contains(fc, "reg_pressure") || strings.Contains(bn, "occupancy"):
		return "localization",
			"Register pressure or local memory spilling is limiting wave residency and memory latency hiding.",
			"Reduce live tensor state inside inner loops, lower block tile dimensions, or split fused stages to eliminate spills.",
			"Compiled resource report shows zero register spills and improved paired latency."
	default:
		return "planning",
			fmt.Sprintf("Current implementation failed to beat the parent baseline on the %s bottleneck.", bn),
			"Pivot away from constant micro-tweaks and test a distinct memory access layout, vector width, or fusion strategy.",
			"Paired timing achieves a repeatable latency reduction without per-shape regression."
	}
}

func sanitizeHintEvidence(s string, verifier *verify.Client) (string, error) {
	s, err := redactText(s, verifier)
	if err != nil {
		return "", err
	}
	s = hintCodeFenceRe.ReplaceAllString(s, " ")
	s = hintAbsPathRe.ReplaceAllString(s, "[path]")
	s = hintSeedPathRe.ReplaceAllString(s, "seed=[REDACTED]")
	s = hintFloatLitRe.ReplaceAllString(s, "[num]")
	s = hintLeakPatternRe.ReplaceAllString(s, "[REDACTED]")
	s = strings.Join(strings.Fields(s), " ")
	return truncateRunes(s, hintMaxOverlookedEvidenceChars), nil
}

func truncateRunes(s string, limit int) string {
	r := []rune(strings.TrimSpace(s))
	if len(r) <= limit {
		return string(r)
	}
	return string(r[:limit])
}
