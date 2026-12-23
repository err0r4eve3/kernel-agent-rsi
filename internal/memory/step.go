package memory

import "strconv"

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
