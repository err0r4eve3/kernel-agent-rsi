package adapter

import "strings"

// StatefulIntegrityViolation returns a non-empty diagnostic reason when any MAGOS-inspired
// stateful / paged-KV integrity check failed, even if an adapter forgot to flip Correct=false.
func (m MeasureResult) StatefulIntegrityViolation() string {
	var reasons []string
	if m.HistoryCanaryPassed != nil && !*m.HistoryCanaryPassed {
		reasons = append(reasons, "history_canary_passed=false (read-only input or inactive KV history page mutated)")
	}
	if m.RestoredReplayExact != nil && !*m.RestoredReplayExact {
		reasons = append(reasons, "restored_replay_exact=false (untimed state-reset replay diverged)")
	}
	if m.ContinuousStepsPassed != nil && !*m.ContinuousStepsPassed {
		reasons = append(reasons, "continuous_steps_passed=false (multi-step unsynchronized state chaining diverged)")
	}
	if s := strings.TrimSpace(m.StatefulError); s != "" {
		reasons = append(reasons, s)
	}
	return strings.Join(reasons, "; ")
}

// OutputContractViolation returns a non-empty diagnostic reason when a candidate violated
// SWE-kernel-bench output contracts (storage aliasing, stride layout, or candidate OOM).
func (m MeasureResult) OutputContractViolation() (stage, reason string) {
	if m.StorageAliasFree != nil && !*m.StorageAliasFree {
		return "storage_overlap", "storage_overlap: output shares underlying storage buffer with input or reference"
	}
	if m.OutputLayoutPassed != nil && !*m.OutputLayoutPassed {
		return "output_layout", "output_layout: output tensor violated declared contiguous/column_major stride contract"
	}
	if strings.EqualFold(strings.TrimSpace(m.OOMKind), "candidate_oom") {
		return "candidate_oom", "candidate_oom: candidate exceeded GPU allocator memory limit"
	}
	return "", ""
}

func classifyCheckErrorStage(diag string) string {
	low := strings.ToLower(diag)
	if strings.Contains(low, "inputs_oom:") || strings.Contains(low, "reference_oom:") {
		return infraStage
	}
	if strings.Contains(low, "candidate_oom:") {
		return "candidate_oom"
	}
	if strings.Contains(low, "storage_overlap:") {
		return "storage_overlap"
	}
	if strings.Contains(low, "output_layout:") {
		return "output_layout"
	}
	if strings.Contains(low, "dtype_mismatch:") {
		return "dtype_mismatch"
	}
	for _, marker := range []string{"stateful_integrity:", "history_canary:", "restored_replay_exact:", "continuous_steps["} {
		if strings.Contains(low, marker) {
			return "stateful_integrity"
		}
	}
	return "check"
}

func mergeStickyFalseBool(dst **bool, src *bool) {
	if src == nil {
		return
	}
	if *dst == nil {
		v := *src
		*dst = &v
		return
	}
	if !*src {
		f := false
		*dst = &f
	}
}

// takeSet copies a measured value and keeps the old one when src measured nothing.
func takeSet[T any](dst **T, src *T) {
	if src != nil {
		*dst = src
	}
}

// mergeBenchStateful folds one bench round's metadata into dst across multi-round cold-flushed
// benchmarking so any single-round stateful/corner/replay failure remains sticky-false.
func mergeBenchStateful(dst *benchOutput, src benchOutput) {
	takeSet(&dst.GPUEventUs, src.GPUEventUs)
	takeSet(&dst.WallUs, src.WallUs)
	takeSet(&dst.NRegs, src.NRegs)
	takeSet(&dst.NSpills, src.NSpills)
	takeSet(&dst.SharedBytes, src.SharedBytes)
	if src.HotPathAllocs != nil && (dst.HotPathAllocs == nil || *src.HotPathAllocs > *dst.HotPathAllocs) {
		dst.HotPathAllocs = src.HotPathAllocs // one round that allocates is enough
	}
	takeSet(&dst.PreCallFlushes, src.PreCallFlushes)
	if dst.NativeSignature == nil && src.NativeSignature != nil {
		dst.NativeSignature = src.NativeSignature
	}
	if src.ReplayFailed {
		dst.ReplayFailed = true
		if dst.ReplayError == "" {
			dst.ReplayError = src.ReplayError
		}
	}
	mergeStickyFalseBool(&dst.CornerChecksPassed, src.CornerChecksPassed)
	if dst.CornerError == "" && src.CornerError != "" {
		dst.CornerError = src.CornerError
	}
	mergeStickyFalseBool(&dst.HistoryCanaryPassed, src.HistoryCanaryPassed)
	mergeStickyFalseBool(&dst.RestoredReplayExact, src.RestoredReplayExact)
	prevContFailed := dst.ContinuousStepsPassed != nil && !*dst.ContinuousStepsPassed
	mergeStickyFalseBool(&dst.ContinuousStepsPassed, src.ContinuousStepsPassed)
	if src.ContinuousStepsChecked > 0 && (!prevContFailed || (src.ContinuousStepsPassed != nil && !*src.ContinuousStepsPassed && dst.ContinuousStepsChecked == 0)) {
		dst.ContinuousStepsChecked = src.ContinuousStepsChecked
	}
	if dst.StatefulError == "" && src.StatefulError != "" {
		dst.StatefulError = src.StatefulError
	}
	mergeStickyFalseBool(&dst.StorageAliasFree, src.StorageAliasFree)
	mergeStickyFalseBool(&dst.OutputLayoutPassed, src.OutputLayoutPassed)
	if dst.OOMKind == "" && src.OOMKind != "" {
		dst.OOMKind = src.OOMKind
	}
}
