package memory

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// An episode times its candidate against the root control. These metadata keys relate it to the
// candidate that it was edited from, because only that step belongs to the episode's family.
const (
	ParentEpisodeKey = "parent_episode"
	StepGainKey      = "step_gain_pct"
)

// StepGainPct converts two latency reductions relative to the root into the reduction of the candidate
// relative to its parent. A parent that is not faster than the root counts as the root.
func StepGainPct(parentGainPct, candGainPct float64) float64 {
	if parentGainPct <= 0 {
		return candGainPct
	}
	if parentGainPct < 100 {
		return 100 * (1 - (100-candGainPct)/(100-parentGainPct))
	}
	return candGainPct - parentGainPct
}

// StepGainPct returns the recorded gain relative to the parent candidate. Without one, the episode was
// edited from the root, or it is older than the record.
func (ep Episode) StepGainPct() (float64, bool) {
	v, err := strconv.ParseFloat(ep.Metadata[StepGainKey], 64)
	return v, err == nil
}

// StepVerdict is the verdict of the step: a candidate that beats the root but not its parent is no gain
// of its family.
func (ep Episode) StepVerdict() string {
	if g, ok := ep.StepGainPct(); ok && g <= 0 && ep.Verdict == "GAIN" {
		return "REGRESSION_VS_PARENT"
	}
	return ep.Verdict
}

// Metadata keys that tell where and on what an episode was measured.
const (
	MetaArch         = "arch"          // hardware name; compare with verify.SameArch
	MetaSubmissionID = "submission_id" // candidate or submission that the episode belongs to
	MetaBottleneck   = "bottleneck"    // from InferBottleneckTag
	MetaResourceDiff = "resource_diff" // compiler resources against the control
	MetaTask         = "task"          // canonical operator task name (aligned with kb.TaskName)
	MetaCampaignID   = "campaign_id"   // owning campaign ID when recorded inside a campaign
	MetaConfirmed    = "confirmed"     // "true" after fresh-seed confirm or explicit endorsement; "false" for mid-campaign score
	MetaNRegs        = "n_regs"        // compiler register count when known
	MetaNSpills      = "n_spills"      // compiler spill byte/slot count when known
	MetaSharedBytes  = "shared_bytes"  // shared/LDS bytes per CTA when known
	MetaNoteOrigin   = "note_origin"   // "ad_hoc" for append-only user notes pending Dream consolidation
)

// FamilySweep is the family of the trials of a parameter sweep. A trial is one of many tries, so its gain is
// not confirmed before the winner passes a screen of its own.
const FamilySweep = "autotune"

// IsUndecidedVerdict reports whether a measurement ended without a decisive result, so it neither
// supports nor refutes the candidate's family or recalled advice.
func IsUndecidedVerdict(verdict string) bool {
	switch strings.ToUpper(strings.TrimSpace(verdict)) {
	case "CONTROL_ONLY", "INCONCLUSIVE", "NOISY", "CHECK_MEASUREMENT":
		return true
	default:
		return false
	}
}

var (
	errorLineRe = regexp.MustCompile(`(?i)error\s*:|\bKP\d+: `)
	slipLineRe  = regexp.MustCompile(`(?i)undeclared|was not declared|unknown type name|identifier "[^"]*" is undefined|error\s*:\s*expected\b|(syntax|name|indentation|tab)error\s*:|syntax error|` +
		`undefined-name|is not defined|cannot access global variable|triton-(non-constexpr-global|module-constexpr-annotation|chained-assignment)`)
	// Triton prints this line, then an excerpt of the source, then the reason.
	tritonPlaceRe = regexp.MustCompile(`CompilationError: at \d+:\d+:\s*$`)
)

// IsSourceSlip reports whether a kernel was refused only for a name that the compiler does not know or for broken
// syntax. Such a failure says nothing about the strategy that the source was meant to try, nor about the advice that it
// followed.
func IsSourceSlip(verdict, diag string) bool {
	if v := verify.CanonicalVerdict(verdict, ""); v != "COMPILE_ERROR" && v != "REJECTED_T0" {
		return false
	}
	slip := false
	for line := range strings.Lines(strings.ReplaceAll(diag, "; line ", "\nline ")) { // T0 writes "line 3 KP21: ...; line 9 KP39: ..."
		if slipLineRe.MatchString(line) {
			slip = true
		} else if errorLineRe.MatchString(line) && !tritonPlaceRe.MatchString(line) {
			return false
		}
	}
	return slip
}

// SpeedupFromReductionPct turns a latency reduction in percent (speedup_pct, gain_*_pct) into a speedup
// ratio: 50 % less time is 2x. It reports false for a reduction of 100 % or more, which has no ratio.
func SpeedupFromReductionPct(pct float64) (float64, bool) {
	if pct >= 100 {
		return 0, false
	}
	return 100 / (100 - pct), true
}

// ReductionPctFromSpeedup is the inverse of SpeedupFromReductionPct.
func ReductionPctFromSpeedup(ratio float64) float64 {
	if ratio <= 0 {
		return 0
	}
	return 100 * (1 - 1/ratio)
}

// InferBottleneckTag names the resource that a change works on, from its family, summary and failure class.
func InferBottleneckTag(family, summary, failClass string) string {
	hay := strings.ToLower(family + " " + summary + " " + failClass)
	switch {
	case strings.Contains(hay, "tiling") || strings.Contains(hay, "smem") || strings.Contains(hay, "lds") || strings.Contains(hay, "shared"):
		return "lds_residency"
	case strings.Contains(hay, "load-width") || strings.Contains(hay, "vec") || strings.Contains(hay, "bandwidth") || strings.Contains(hay, "coalesc"):
		return "memory_bandwidth"
	case strings.Contains(hay, "warp") || strings.Contains(hay, "shuffle") || strings.Contains(hay, "wave64"):
		return "warp_reduction"
	case strings.Contains(hay, "async") || strings.Contains(hay, "pipeline") || strings.Contains(hay, "prefetch"):
		return "latency_hiding"
	case strings.Contains(hay, "register") || strings.Contains(hay, "spill") || strings.Contains(hay, "occupancy"):
		return "register_pressure"
	case strings.Contains(hay, "split-kv") || strings.Contains(hay, "decode") || strings.Contains(hay, "mla"):
		return "mla_decode"
	default:
		if strings.TrimSpace(family) != "" {
			return strings.ToLower(strings.TrimSpace(family))
		}
		return "general"
	}
}
