package profiler

import (
	"reflect"
	"testing"
)

func TestSelectProfileCentroidsDeterministicK3(t *testing.T) {
	pts := []ClusterBehavior5D{
		// Cluster A: low regs, low smem, high occupancy
		{ID: "a1", NormLatency: 1.0, RegsPerThread: 32, OnchipSRAMBytes: 8192, ThreadsPerBlock: 256, TheoreticalOccupancy: 0.90},
		{ID: "a2", NormLatency: 1.02, RegsPerThread: 32, OnchipSRAMBytes: 8192, ThreadsPerBlock: 256, TheoreticalOccupancy: 0.88},
		{ID: "a3", NormLatency: 0.98, RegsPerThread: 32, OnchipSRAMBytes: 8192, ThreadsPerBlock: 256, TheoreticalOccupancy: 0.92},
		// Cluster B: medium regs, medium smem
		{ID: "b1", NormLatency: 0.72, RegsPerThread: 64, OnchipSRAMBytes: 32768, ThreadsPerBlock: 128, TheoreticalOccupancy: 0.50},
		{ID: "b2", NormLatency: 0.74, RegsPerThread: 64, OnchipSRAMBytes: 32768, ThreadsPerBlock: 128, TheoreticalOccupancy: 0.48},
		{ID: "b3", NormLatency: 0.70, RegsPerThread: 64, OnchipSRAMBytes: 32768, ThreadsPerBlock: 128, TheoreticalOccupancy: 0.52},
		{ID: "b4", NormLatency: 0.71, RegsPerThread: 64, OnchipSRAMBytes: 32768, ThreadsPerBlock: 128, TheoreticalOccupancy: 0.51},
		// Cluster C: heavy regs, high smem, low occupancy
		{ID: "c1", NormLatency: 0.55, RegsPerThread: 128, OnchipSRAMBytes: 98304, ThreadsPerBlock: 256, TheoreticalOccupancy: 0.20},
		{ID: "c2", NormLatency: 0.53, RegsPerThread: 128, OnchipSRAMBytes: 98304, ThreadsPerBlock: 256, TheoreticalOccupancy: 0.18},
		{ID: "c3", NormLatency: 0.57, RegsPerThread: 128, OnchipSRAMBytes: 98304, ThreadsPerBlock: 256, TheoreticalOccupancy: 0.22},
	}

	c1, assign1 := SelectProfileCentroids(pts, 3)
	c2, _ := SelectProfileCentroids(pts, 3)
	if len(c1) != 3 {
		t.Fatalf("expected 3 centroids, got %v", c1)
	}
	if !reflect.DeepEqual(c1, c2) {
		t.Fatalf("expected deterministic centroids, got %v vs %v", c1, c2)
	}
	if assign1["a1"] != assign1["a2"] || assign1["b1"] != assign1["b3"] || assign1["c1"] != assign1["c2"] {
		t.Fatalf("expected same-behavior points in same cluster: %v", assign1)
	}
	if assign1["a1"] == assign1["b1"] || assign1["b1"] == assign1["c1"] || assign1["a1"] == assign1["c1"] {
		t.Fatalf("expected 3 distinct clusters: %v", assign1)
	}
}
