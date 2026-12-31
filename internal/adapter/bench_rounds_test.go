package adapter

import "testing"

// A cold run measures in many rounds. An allocation in the hot path in one of them counts.
func TestBenchRoundsKeepTheHotPathAllocations(t *testing.T) {
	var all benchOutput
	for _, n := range []int{0, 2, 0} {
		mergeBenchStateful(&all, benchOutput{HotPathAllocs: &n})
	}
	if all.HotPathAllocs == nil || *all.HotPathAllocs != 2 {
		t.Fatalf("hot path allocations = %v, want 2", all.HotPathAllocs)
	}
}
