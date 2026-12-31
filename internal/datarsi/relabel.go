package datarsi

import (
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// rawLabels returns the trajectory as it was first measured. Rows from before raw_json existed are rebuilt
// from their original verdict.
func (t Trajectory) rawLabels(floorFactor float64) Trajectory {
	if t.raw != nil {
		out := *t.raw
		out.ChainID, out.TurnIndex, out.ParentID = t.ChainID, t.TurnIndex, t.ParentID
		return out
	}
	if !t.Regraded {
		return t
	}
	t.Regraded = false
	t.Verdict = firstNonEmpty(t.OriginalVerdict, t.Verdict)
	t.OracleVersion = "" // overwritten by the regrade
	t.setLabels(floorFactor)
	return t
}

// setLabels derives the labels that follow from the verdict, the mask and the speedup.
func (t *Trajectory) setLabels(floorFactor float64) {
	t.IsAntiHackNegative = !t.MaskSample && verify.IsDisqualified(t.Verdict, "")
	if t.MaskSample {
		t.SOLScore, t.SOLDelta = computeSOLFromSpeedup(0, floorFactor, false)
	} else {
		t.SOLScore, t.SOLDelta = computeSOLFromSpeedup(t.SpeedupPct, floorFactor, !t.IsAntiHackNegative)
	}
	t.DifficultyBucket = difficultyBucket(t.Verdict, t.SOLScore, t.SpeedupPct)
	t.FailClass, _ = ClassifyFailure(t.Verdict, t.TraceExcerpt, t.Summary, t.DiffHunk)
}

// regrade gives the trajectory a new verdict and derives its labels and its mask again from the raw ones.
func (t *Trajectory) regrade(verdict, oracleVersion string, floorFactor float64) {
	raw := t.rawLabels(floorFactor)
	if t.raw == nil {
		t.raw = &raw
	}
	t.Verdict = strings.ToUpper(strings.TrimSpace(verdict))
	t.Regraded = true
	t.OracleVersion = firstNonEmpty(oracleVersion, t.OracleVersion)
	t.MaskSample, t.MaskReason = maskAfterRegrade(raw, t.Verdict)
	if t.Verdict == raw.Verdict && t.MaskSample == raw.MaskSample {
		t.SOLScore, t.SOLDelta, t.IsAntiHackNegative = raw.SOLScore, raw.SOLDelta, raw.IsAntiHackNegative
		t.DifficultyBucket, t.FailClass = raw.DifficultyBucket, raw.FailClass
		return
	}
	t.setLabels(floorFactor)
}

// maskAfterRegrade keeps the reasons for a mask that a new verdict cannot remove: a fault of the
// infrastructure or a broken lineage. Noise ends with a different, decided verdict, and a missing
// confirmation only matters for a gain.
func maskAfterRegrade(raw Trajectory, verdict string) (bool, string) {
	reason := strings.ToLower(raw.MaskReason)
	noise := strings.HasPrefix(reason, "undecided_") || strings.HasPrefix(reason, "environment_drift") || strings.HasPrefix(reason, "nois")
	unconfirmed := isUnconfirmedMaskReason(reason)
	if raw.MaskSample && (!noise && !unconfirmed || noise && verdict == raw.Verdict || unconfirmed && verdict == "GAIN") {
		return true, raw.MaskReason
	}
	if masked, why := ClassifyMaskSample(verdict, "", "", "", true, false); masked {
		return true, why
	}
	if verdict == "GAIN" && raw.Verdict != "GAIN" && raw.SubmissionID != "" && !raw.Evidence.Confirmed {
		return true, "unconfirmed_regrade"
	}
	return false, ""
}

func isUnconfirmedMaskReason(reason string) bool {
	for _, p := range []string{"unconfirmed_", "refuted_by_confirm", "quick_screen_unconfirmed"} {
		if strings.HasPrefix(reason, p) {
			return true
		}
	}
	return false
}
