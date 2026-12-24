package funnel

import "github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"

const StatefulIntegrityStage = "stateful_integrity"

// checkStatefulIntegrity returns a non-empty diagnostic message when a candidate violated
// read-only history canaries, restored-replay idempotence, or multi-step continuous chaining.
func checkStatefulIntegrity(res adapter.MeasureResult) string {
	if v := res.StatefulIntegrityViolation(); v != "" {
		return v
	}
	if !res.Correct && res.ErrorStage == StatefulIntegrityStage {
		if res.CheckStderr != "" {
			return res.CheckStderr
		}
		return "stateful_integrity: stateful/paged verification failed"
	}
	return ""
}
