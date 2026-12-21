package queue

import (
	"testing"
	"time"
)

func TestPoolMultiSlotSingleWriterDispatch(t *testing.T) {
	p, err := OpenPool(t.TempDir(), []string{"gpu0", "gpu1"})
	if err != nil {
		t.Fatal(err)
	}
	s1, _, err := p.EnqueueLeastLoaded(EnqueueRequest{ID: "j1", Command: []string{"/bin/sh", "-c", "sleep 0.15"}})
	if err != nil {
		t.Fatal(err)
	}
	s2, _, err := p.EnqueueLeastLoaded(EnqueueRequest{ID: "j2", Command: []string{"/bin/sh", "-c", "sleep 0.15"}})
	if err != nil {
		t.Fatal(err)
	}
	if s1 == s2 {
		t.Fatalf("expected least-loaded spread across gpu0/gpu1, both went to %s", s1)
	}
	st, err := p.TickAll()
	if err != nil {
		t.Fatal(err)
	}
	if st.TotalRunning != 2 || st.Slots["gpu0"].RunningCount != 1 || st.Slots["gpu1"].RunningCount != 1 {
		t.Fatalf("expected 1 running per slot, got %+v", st)
	}
	done, err := p.DrainAll(5*time.Second, 30*time.Millisecond)
	if err != nil || done.TotalDone != 2 {
		t.Fatalf("expected 2 done, got %+v err=%v", done, err)
	}
}
