package queue

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// PoolStatus aggregates queue health across all GPU slots.
type PoolStatus struct {
	Slots        map[string]StatusReport `json:"slots"`
	TotalRunning int                     `json:"total_running"`
	TotalQueued  int                     `json:"total_queued"`
	TotalDone    int                     `json:"total_done"`
}

// Pool manages N independent GPU slots, each strictly enforcing single-writer POSIX flock.
// This allows parallel T1 screening across multiple GPUs without risking cross-writer interference on any GPU.
type Pool struct {
	Root   string
	Queues map[string]*Queue
	order  []string
	mu     sync.Mutex
}

// OpenPool opens or initializes one Queue per named slot under root/<slot>.
func OpenPool(root string, slots []string) (*Pool, error) {
	if len(slots) == 0 {
		slots = []string{"slot-0"}
	}
	seen := make(map[string]bool)
	p := &Pool{
		Root:   root,
		Queues: make(map[string]*Queue, len(slots)),
	}
	for _, s := range slots {
		if s == "" || seen[s] {
			continue
		}
		if s == "." || s == ".." || strings.ContainsAny(s, `/\`) || strings.Contains(s, "..") {
			return nil, fmt.Errorf("invalid GPU slot name %q", s)
		}
		seen[s] = true
		q, err := Open(filepath.Join(root, s))
		if err != nil {
			return nil, fmt.Errorf("open slot %q: %w", s, err)
		}
		p.Queues[s] = q
		p.order = append(p.order, s)
	}
	if len(p.order) == 0 {
		return nil, fmt.Errorf("pool must contain at least one valid GPU slot")
	}
	sort.Strings(p.order)
	return p, nil
}

// EnqueueSlot submits a job explicitly to the named GPU slot.
func (p *Pool) EnqueueSlot(slot string, req EnqueueRequest) (string, Job, error) {
	q, ok := p.Queues[slot]
	if !ok {
		return "", Job{}, fmt.Errorf("unknown GPU slot %q", slot)
	}
	job, err := q.Enqueue(req)
	return slot, job, err
}

// EnqueueLeastLoaded selects the slot with the fewest active (RUNNING + QUEUED) jobs.
func (p *Pool) EnqueueLeastLoaded(req EnqueueRequest) (string, Job, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	bestSlot := ""
	bestLoad := 1 << 30
	for _, name := range p.order {
		st, err := p.Queues[name].Status()
		if err != nil {
			return "", Job{}, err
		}
		load := st.RunningCount + st.QueuedCount
		if load < bestLoad {
			bestLoad = load
			bestSlot = name
		}
	}
	if bestSlot == "" {
		return "", Job{}, fmt.Errorf("pool has no GPU slots")
	}
	job, err := p.Queues[bestSlot].Enqueue(req)
	return bestSlot, job, err
}

// TickAll advances every slot by one tick, aggregating errors without starving healthy slots.
func (p *Pool) TickAll() (PoolStatus, error) {
	out := PoolStatus{Slots: make(map[string]StatusReport, len(p.order))}
	var firstErr error
	for _, name := range p.order {
		st, err := p.Queues[name].Tick()
		if err != nil {
			if firstErr == nil {
				firstErr = fmt.Errorf("tick slot %q: %w", name, err)
			}
			continue
		}
		out.Slots[name] = st
		out.TotalRunning += st.RunningCount
		out.TotalQueued += st.QueuedCount
		out.TotalDone += st.DoneCount
	}
	return out, firstErr
}

// DrainAll ticks every slot until all queued and running jobs complete or timeout expires.
func (p *Pool) DrainAll(timeout, poll time.Duration) (PoolStatus, error) {
	if poll <= 0 {
		poll = 40 * time.Millisecond
	}
	deadline := time.Now().Add(timeout)
	for {
		st, err := p.TickAll()
		if err != nil {
			return st, err
		}
		if st.TotalRunning == 0 && st.TotalQueued == 0 {
			return st, nil
		}
		if timeout > 0 && time.Now().After(deadline) {
			return st, fmt.Errorf("pool drain timed out (running=%d queued=%d)", st.TotalRunning, st.TotalQueued)
		}
		time.Sleep(poll)
	}
}

// Status returns aggregated health across all GPU slots.
func (p *Pool) Status() (PoolStatus, error) {
	out := PoolStatus{Slots: make(map[string]StatusReport, len(p.order))}
	for _, name := range p.order {
		st, err := p.Queues[name].Status()
		if err != nil {
			return out, err
		}
		out.Slots[name] = st
		out.TotalRunning += st.RunningCount
		out.TotalQueued += st.QueuedCount
		out.TotalDone += st.DoneCount
	}
	return out, nil
}
