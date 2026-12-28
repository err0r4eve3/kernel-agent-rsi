package profiler

import (
	"strings"
	"testing"
)

func TestDeterministicHardFailureAndPrescription(t *testing.T) {
	for _, msg := range []string{"rocprofv3 failed: error 38", "worker died with SIGABRT", "invalid counter group"} {
		if !isDeterministicProfilerHardFailure(msg) {
			t.Fatalf("expected deterministic circuit-breaker trip for %q", msg)
		}
	}
	if p := PrependBottleneckRatioPrescription("spill_bytes: 64\nfoo", "xcore1500"); !strings.HasPrefix(p, "[prescription: SPILL_CLIFF]") || !strings.Contains(p, "tl.static_range") || strings.Contains(strings.ToLower(p), "unroll double-buffers") {
		t.Fatalf("expected updated SPILL_CLIFF prescription, got %q", p)
	}
	if p := PrependBottleneckRatioPrescription("compute_pct=80.0%, memory_pct=20.0%", "xcore1500"); !strings.HasPrefix(p, "[prescription: COMPUTE_BOUND") {
		t.Fatalf("expected COMPUTE_BOUND prescription, got %q", p)
	}
	if p := PrependBottleneckRatioPrescription("compute_pct=15.0%, memory_pct=75.0%", "xcore1500"); !strings.HasPrefix(p, "[prescription: MEMORY_BOUND") {
		t.Fatalf("expected MEMORY_BOUND prescription, got %q", p)
	}
	if p := PrependBottleneckRatioPrescription("c600_onchip_l2_wsm_bound detected", "xcore1500"); !strings.HasPrefix(p, "[prescription: ONCHIP_WSM_L2") {
		t.Fatalf("expected ONCHIP_WSM_L2 prescription, got %q", p)
	}
}
