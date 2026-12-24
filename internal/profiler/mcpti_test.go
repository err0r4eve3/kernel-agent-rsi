package profiler

import (
	"strings"
	"testing"
)

func TestParseMcProfilerJSON_MxProfMCPTIConservationWarnings(t *testing.T) {
	raw := []byte(`{
  "case": "oproj-T2048",
  "counters": {
    "domain_b": {
      "elapsed_cycles_pm": 5879020,
      "tensor_pipe_active_cycles_s0": 0,
      "tensor_pipe_active_cycles_s1": 0,
      "tensor_pipe_active_cycles_s2": 0,
      "tensor_pipe_active_cycles_s3": 0
    },
    "domain_c": {
      "active_warps": 50,
      "inst_executed": 2064384,
      "shared_ld_transactions": 22119168,
      "shared_st_transactions": 26283648
    },
    "domain_g": {
      "fb_subp0_read_sectors": 7069270,
      "fb_subp0_write_sectors": 0,
      "fb_subp1_read_sectors": 196609,
      "fb_subp1_write_sectors": 0,
      "l2_subp0_total_write_sector_queries": 0,
      "l2_subp1_total_write_sector_queries": 1151035844
    }
  },
  "derived": {
    "dram_bytes_per_iter": 58127032,
    "dram_read_sectors": 7265879,
    "dram_write_sectors": 0,
    "l2_write_sector_queries": 1151035844,
    "tensor_pipe_active_cycles_sum": 0
  },
  "elapsed_us_per_iter": 6091.456,
  "iters": 4,
  "schema": "mxprof-report/v1"
}`)
	prof, err := ParseMcProfilerJSON(raw)
	if err != nil {
		t.Fatalf("ParseMcProfilerJSON failed: %v", err)
	}
	if len(prof.Kernels) != 1 {
		t.Fatalf("expected 1 kernel, got %d", len(prof.Kernels))
	}
	k := prof.Kernels[0]
	if k.Name != "oproj-T2048" {
		t.Fatalf("expected kernel name oproj-T2048, got %q", k.Name)
	}
	if k.DeviceTimeUs == nil || *k.DeviceTimeUs < 6090 || *k.DeviceTimeUs > 6093 {
		t.Fatalf("unexpected device_time_us: %v", k.DeviceTimeUs)
	}
	if k.DRAMBytes == nil || *k.DRAMBytes != 58127032 {
		t.Fatalf("unexpected dram_bytes: %v", k.DRAMBytes)
	}
	joined := strings.Join(prof.Warnings, "\n")
	if !strings.Contains(joined, "mcpti_unmapped_or_skewed_l2_write") {
		t.Fatalf("expected skewed L2 write warning, got warnings=%v", prof.Warnings)
	}
	if !strings.Contains(joined, "mcpti_zero_tensor_pipe_counters") {
		t.Fatalf("expected zero tensor pipe warning, got warnings=%v", prof.Warnings)
	}
}
