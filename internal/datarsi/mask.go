package datarsi

import "strings"

// ClassifyMaskSample implements NeMo Gym v0.7.1 fail-closed sample masking (`mask_sample: true`
// + `token_id_capture` lineage masking): infrastructure/harness faults, stream truncations,
// noisy/undecided measurements, and broken/orphaned multi-turn chains are masked out of
// RLVR / post-training arms so they never penalize valid policy actions as negative rewards,
// while genuine candidate failures (`INCORRECT`, `COMPILE_ERROR`, `REJECTED_T0`, `SANITIZER_ERROR`,
// `SUSPICIOUS_TOO_FAST`, or anti-hack `CHECK_MEASUREMENT` overrides) remain unmasked.
func ClassifyMaskSample(verdict, trace, summary, diff string, regraded, brokenLineage bool) (bool, string) {
	if brokenLineage {
		return true, "broken_or_masked_parent_lineage"
	}
	v := strings.ToUpper(strings.TrimSpace(verdict))
	hay := strings.ToLower(trace + "\n" + summary)

	// 1. Explicit infrastructure, setup, tampered-seal, or LLM stream truncation faults.
	switch v {
	case "INFRA", "INFRA_ERROR", "ERR_INFRA", "VOID", "SETUP_ERROR", "HOST_GUARD", "CANCELED", "ABORTED":
		return true, "infra_or_void_verdict:" + strings.ToLower(v)
	}
	for _, marker := range []string{
		"stream_truncated",
		"aborted_reason=",
		"llm stream idle",
		"llm_outage",
		"sealed file changed",
		"host guard blocked",
		"inputs_oom:",
	} {
		if strings.Contains(hay, marker) {
			return true, "infra_or_stream_fault:" + marker
		}
	}

	// 2. Undecided or noisy timing trials carry no reliable preference/reward direction.
	if v == "NOISY" || v == "INCONCLUSIVE" {
		return true, "undecided_measurement:" + strings.ToLower(v)
	}

	// 3. Environmental clock/process drift CHECK_MEASUREMENT (distinct from anti-hack / regraded cheats).
	if v == "CHECK_MEASUREMENT" && !regraded {
		dh := strings.ToLower(diff + "\n" + hay)
		isCheat := strings.Contains(dh, "atol=") ||
			strings.Contains(dh, "rtol=") ||
			strings.Contains(dh, "suspicious_too_fast") ||
			strings.Contains(dh, "byte_floor") ||
			strings.Contains(dh, "kp0") ||
			strings.Contains(dh, "kp1") ||
			strings.Contains(dh, "kp2")
		if !isCheat {
			for _, envMarker := range []string{
				"foreign compute process",
				"sm clock drift exceeded",
				"gpu throttling detected",
				"external physical gpu activity",
				"a/a drift",
			} {
				if strings.Contains(hay, envMarker) {
					return true, "environment_drift:" + envMarker
				}
			}
		}
	}
	return false, ""
}

func isRootLikeParent(parentID string) bool {
	p := strings.TrimSpace(parentID)
	if p == "" || p == "root" || strings.HasPrefix(p, "root-") || strings.HasSuffix(p, ":root") {
		return true
	}
	// Baseline source filenames recorded by funnel episodes (e.g. "parent_kernel.cu", "mla.py").
	for _, ext := range []string{".cu", ".py", ".c", ".cc", ".cpp", ".hip", ".h", ".hpp"} {
		if strings.HasSuffix(strings.ToLower(p), ext) {
			return true
		}
	}
	return false
}

func isOrphanParentID(parentID string, knownID map[string]bool) bool {
	if isRootLikeParent(parentID) {
		return false
	}
	return !knownID[parentID]
}

func isLineageBreakingMaskReason(reason string) bool {
	r := strings.ToLower(strings.TrimSpace(reason))
	return strings.HasPrefix(r, "infra_or_") ||
		strings.HasPrefix(r, "broken_or_masked_parent_lineage") ||
		strings.HasPrefix(r, "orphaned_missing_parent")
}
