package profiler

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestProfilerStageTraceAlignmentAndZeroOverheadHeader(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer vc.Close()

	tmp := t.TempDir()
	profPath := filepath.Join(tmp, "custom_prof.json")
	if err := os.WriteFile(profPath, []byte(`{
		"backend": "custom",
		"kernels": [{
			"name": "persistent_mla_decode",
			"device_time_us": 100.0,
			"threads_per_block": 640,
			"registers_per_thread": 64,
			"shared_mem_bytes": 32768
		}]
	}`), 0o644); err != nil {
		t.Fatal(err)
	}

	tracePath := filepath.Join(tmp, "stage_trace.json")
	if err := os.WriteFile(tracePath, []byte(`{
		"origin_globaltimer_ns": 5000000,
		"software_span_ns": 100000,
		"hw_start_ns": 5001000,
		"hw_end_ns": 5105000,
		"replay_passes": 1,
		"dropped_samples": 0,
		"pm_samples": [
			{"timestamp_ns": 5015000, "dram_read_bytes": 16000000},
			{"timestamp_ns": 5055000, "dram_read_bytes": 800000},
			{"timestamp_ns": 5090000, "dram_read_bytes": 16000000}
		],
		"events": [
			{"task_id": 4, "worker_id": 0, "queue_index": 0, "opcode": 7, "controller_dispatch_ns": 22000, "signal_publish_ns": 62000},
			{"task_id": 9, "worker_id": 1, "queue_index": 0, "opcode": 8, "dep_wait_begin_ns": 15000, "dep_ready_ns": 63000, "signal_publish_ns": 94000, "parents": [4]}
		]
	}`), 0o644); err != nil {
		t.Fatal(err)
	}

	rep, err := Run(RunConfig{
		Backend:        BackendCustom,
		ParseFile:      profPath,
		StageTracePath: tracePath,
		Verifier:       vc,
	})
	if err != nil {
		t.Fatalf("profiler.Run with StageTracePath: %v", err)
	}
	if rep.StageTrace == nil || len(rep.StageTrace.TopBlockers) == 0 {
		t.Fatalf("expected attached StageTrace with top blockers, got %+v", rep.StageTrace)
	}
	if rep.StageTrace.TopBlockers[0].ProducerTaskID != 4 || rep.StageTrace.TopBlockers[0].RecommendedGOSAxis != "S" {
		t.Fatalf("unexpected blocker attribution: %+v", rep.StageTrace.TopBlockers[0])
	}
	levers := strings.Join(rep.Kernels[0].RecommendedLevers, "\n")
	if !strings.Contains(levers, "GOS axis S") {
		t.Fatalf("expected GOS axis S lever injected into kernel diagnosis, got %q", levers)
	}

	// Verify karsi_stage_trace.h exists, compiles out to zero-overhead no-ops when disabled,
	// and passes T0 lint kernel without warnings or errors.
	hdrBytes, err := os.ReadFile(filepath.Join("..", "..", "examples", "profilers", "karsi_stage_trace.h"))
	if err != nil {
		t.Fatalf("read karsi_stage_trace.h: %v", err)
	}
	hdr := string(hdrBytes)
	if !strings.Contains(hdr, "#ifdef KARSI_ENABLE_STAGE_TRACE") || !strings.Contains(hdr, "((void)0)") {
		t.Fatalf("karsi_stage_trace.h missing zero-overhead compile-out guard")
	}
	lrep, err := vc.LintKernel(hdr, nil)
	if err != nil {
		t.Fatalf("LintKernel on karsi_stage_trace.h: %v", err)
	}
	if !lrep.Passed || len(lrep.Diagnostics) != 0 {
		t.Fatalf("karsi_stage_trace.h failed T0 lint or emitted warnings: %+v", lrep)
	}
}
