package queue

import "testing"

func TestPoolStatusAggregatesSlots(t *testing.T) {
	p, err := OpenPool(t.TempDir(), []string{"gpu0", "gpu1"})
	if err != nil {
		t.Fatal(err)
	}
	for slot, q := range p.Queues {
		if _, err := q.Enqueue(EnqueueRequest{ID: "job-" + slot, Command: []string{"/bin/sh", "-c", "true"}}); err != nil {
			t.Fatal(err)
		}
	}
	st, err := p.Status()
	if err != nil {
		t.Fatal(err)
	}
	if st.TotalQueued != 2 || st.Slots["gpu0"].QueuedCount != 1 || st.Slots["gpu1"].QueuedCount != 1 {
		t.Fatalf("expected 1 queued job per slot, got %+v", st)
	}
}
