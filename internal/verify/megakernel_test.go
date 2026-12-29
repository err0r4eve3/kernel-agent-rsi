package verify

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestMegakernelScheduleAndStageTraceIPC(t *testing.T) {
	c, err := NewClient("")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer c.Close()

	layer0 := uint32(0)
	graph := TaskGraphSpec{
		Workers: 2,
		Tasks: []TaskNode{
			{ID: 0, Opcode: 1, Layer: &layer0, NominalBytes: 4_000_000},
			{ID: 1, Opcode: 2, Layer: &layer0, NominalBytes: 1_000_000},
			{ID: 2, Opcode: 3, Layer: &layer0, NominalBytes: 2_000_000, Parents: []int{0}},
			{ID: 3, Opcode: 3, Layer: &layer0, NominalBytes: 2_000_000, Parents: []int{1}},
		},
	}

	// 1. Cross-worker deadlock cycle witness.
	bw := 1000.0
	bad, err := c.ValidateSchedule(graph, [][]int{{2, 1}, {3, 0}}, &bw)
	if err != nil {
		t.Fatalf("ValidateSchedule: %v", err)
	}
	if bad.Valid || !strings.Contains(bad.CycleWitness, "DAG + FIFO cycle") {
		t.Fatalf("expected DAG+FIFO cycle witness, got %+v", bad)
	}

	// 2. Deduplicated cost-grid search & rebasing.
	grid, err := c.PlanScheduleGrid(graph, [][]int{{0, 1}, {2, 3}}, CostTableSpec{
		Base: "bytes",
		Global: map[string][]float64{
			"2": {1.0, 4.0},
			"3": {1.0, 1.0}, // intentional duplicate multiplier to verify dedup
		},
	}, &bw)
	if err != nil {
		t.Fatalf("PlanScheduleGrid: %v", err)
	}
	if grid.DuplicatesSkipped < 2 || grid.UniquePlans < 1 {
		t.Fatalf("expected duplicate queue collapse, got %+v", grid)
	}

	splitGraph := TaskGraphSpec{
		Workers: 2,
		Tasks: []TaskNode{
			{ID: 0, Opcode: 1, Layer: &layer0, NominalBytes: 2_000_000},
			{ID: 1, Opcode: 1, Layer: &layer0, NominalBytes: 2_000_000},
		},
	}
	rebased, err := c.RebaseScheduleCosts(graph, ScalarCostTable{
		Base:   "unit",
		Global: map[string]float64{"1": 6.0},
	}, splitGraph)
	if err != nil {
		t.Fatalf("RebaseScheduleCosts: %v", err)
	}
	if got := rebased.Global["1"]; got < 2.99 || got > 3.01 {
		t.Fatalf("expected rebased cost ~3.0 after 2x byte split, got %v", got)
	}

	// 3. Causal clock-offset envelope & stall localization.
	hwStart := uint64(1_002_000)
	hwEnd := uint64(1_106_000)
	span := uint64(100_000)
	disp0 := uint64(30_000)
	sig0 := uint64(70_000)
	wb1 := uint64(20_000)
	wr1 := uint64(71_000)
	sig1 := uint64(96_000)
	pg := uint32(0)
	aligned, err := c.AlignStageTrace(StageTraceAlignRequest{
		OriginGlobaltimerNs: 1_000_000,
		SoftwareSpanNs:      &span,
		HWStartNs:           &hwStart,
		HWEndNs:             &hwEnd,
		PMSamples: []PMSampleInput{
			{TimestampNs: 1_015_000, DRAMReadBytes: 20_000_000},
			{TimestampNs: 1_055_000, DRAMReadBytes: 500_000},
			{TimestampNs: 1_090_000, DRAMReadBytes: 20_000_000},
		},
		Events: []StageTraceEvent{
			{TaskID: 0, WorkerID: 0, QueueIndex: 0, Opcode: 1, ControllerDispatchNs: &disp0, SignalPublishNs: &sig0, PhysicalPage: &pg, PageReleaseEndNs: &sig0},
			{TaskID: 1, WorkerID: 1, QueueIndex: 0, Opcode: 2, DepWaitBeginNs: &wb1, DepReadyNs: &wr1, SignalPublishNs: &sig1, Parents: []int{0}},
		},
	})
	if err != nil {
		t.Fatalf("AlignStageTrace: %v", err)
	}
	if aligned.ClockHalfwidthUs == nil || *aligned.ClockHalfwidthUs != 2.0 {
		t.Fatalf("expected clock_halfwidth_us=2.0, got %+v", aligned.ClockHalfwidthUs)
	}
	if len(aligned.TopBlockers) == 0 || aligned.TopBlockers[0].ProducerTaskID != 0 || aligned.TopBlockers[0].RecommendedGOSAxis != "S" {
		t.Fatalf("unexpected top blockers: %+v", aligned.TopBlockers)
	}
}

func TestTaskGraphSpecInterWorkerHandoffRoundTrip(t *testing.T) {
	in := TaskGraphSpec{
		Tasks: []TaskNode{
			{ID: 0, Opcode: 1, NominalBytes: 1024},
			{ID: 1, Opcode: 2, NominalBytes: 1024, Parents: []int{0}},
		},
		Workers:              2,
		InterWorkerHandoffUs: 3.5,
	}
	b, err := json.Marshal(in)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var raw map[string]any
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatalf("unmarshal raw map: %v", err)
	}
	if v, ok := raw["inter_worker_handoff_us"].(float64); !ok || v != 3.5 {
		t.Fatalf("expected wire JSON key inter_worker_handoff_us=3.5, got %v (raw=%s)", raw["inter_worker_handoff_us"], b)
	}
	var out TaskGraphSpec
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if out.InterWorkerHandoffUs != 3.5 {
		t.Fatalf("InterWorkerHandoffUs=%v want 3.5 (raw=%s)", out.InterWorkerHandoffUs, b)
	}

	c, err := NewClient("")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer c.Close()

	bw := 1000.0
	sameWorker, err := c.ValidateSchedule(in, [][]int{{0, 1}, {}}, &bw)
	if err != nil {
		t.Fatalf("ValidateSchedule(sameWorker): %v", err)
	}
	crossWorker, err := c.ValidateSchedule(in, [][]int{{0}, {1}}, &bw)
	if err != nil {
		t.Fatalf("ValidateSchedule(crossWorker): %v", err)
	}
	if !sameWorker.Valid || !crossWorker.Valid {
		t.Fatalf("expected valid schedules: same=%+v cross=%+v", sameWorker, crossWorker)
	}
	if sameWorker.EstimatedMakespanUs == nil || crossWorker.EstimatedMakespanUs == nil {
		t.Fatalf("expected estimated_makespan_us on both reports: same=%+v cross=%+v", sameWorker, crossWorker)
	}
	diff := *crossWorker.EstimatedMakespanUs - *sameWorker.EstimatedMakespanUs
	if diff < 3.49 || diff > 3.51 {
		t.Fatalf("expected cross-worker handoff penalty ~3.5us, got diff=%.6f (same=%.6f cross=%.6f)",
			diff, *sameWorker.EstimatedMakespanUs, *crossWorker.EstimatedMakespanUs)
	}
}
