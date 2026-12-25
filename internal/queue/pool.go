package queue

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"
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
