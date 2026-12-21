// Package scheduler provides the unified L2 resource admission, exclusive GPU
// slot locking, automatic probe preflight gating, gateway LLM routing, and
// SQLite receipt persistence surface.
package scheduler

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// ResourceKind classifies a scheduled unit of work.
type ResourceKind string

const (
	ResourceGPU     ResourceKind = "gpu"
	ResourceLLM     ResourceKind = "llm"
	ResourceProfile ResourceKind = "profile"
)

// WorkItem describes one job submitted through the unified scheduler.
type WorkItem struct {
	ID         string
	CampaignID string
	Kind       ResourceKind
	Slot       string   // GPU/profile slot name (default "slot-0")
	Preflight  []string // probe IDs verified before execution
	Execute    func(ctx context.Context) error
}

// Receipt summarizes the completed lifecycle of one scheduled WorkItem.
type Receipt struct {
	JobID           string       `json:"job_id"`
	CampaignID      string       `json:"campaign_id,omitempty"`
	Kind            ResourceKind `json:"kind"`
	Slot            string       `json:"slot,omitempty"`
	State           string       `json:"state"`
	PreflightStatus string       `json:"preflight_status,omitempty"`
	Error           string       `json:"error,omitempty"`
	DurationMs      int64        `json:"duration_ms"`
}

// Scheduler coordinates exclusive GPU/profile slots, probe preflight gates,
// LLM gateway calls, and SQLite job receipts behind a single L2 surface.
type Scheduler struct {
	Probes  *probe.Registry
	Pool    *queue.Pool
	Gateway *gateway.LLMClient
	Store   *store.DB

	mu    sync.Mutex
	slots map[string]chan struct{}
	seq   atomic.Int64
}

// New constructs a Scheduler wired to optional probe registry, pool, gateway, and store.
func New(probes *probe.Registry, pool *queue.Pool, gw *gateway.LLMClient, db *store.DB) *Scheduler {
	if probes != nil && db != nil {
		probes.WithStore(db)
	}
	return &Scheduler{
		Probes:  probes,
		Pool:    pool,
		Gateway: gw,
		Store:   db,
		slots:   make(map[string]chan struct{}),
	}
}

func (s *Scheduler) nextID(kind ResourceKind) string {
	n := s.seq.Add(1)
	return fmt.Sprintf("%s-%d-%d", kind, time.Now().UTC().UnixNano(), n)
}

func (s *Scheduler) acquireSlot(ctx context.Context, slot string) (func(), error) {
	if slot == "" {
		slot = "slot-0"
	}
	s.mu.Lock()
	ch, ok := s.slots[slot]
	if !ok {
		ch = make(chan struct{}, 1)
		s.slots[slot] = ch
	}
	s.mu.Unlock()
	select {
	case ch <- struct{}{}:
		return func() { <-ch }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (s *Scheduler) saveJob(ctx context.Context, rec Receipt) {
	if s.Store == nil {
		return
	}
	if ctx == nil {
		ctx = context.Background()
	}
	_ = s.Store.UpsertSchedulerJob(ctx, store.SchedulerJob{
		JobID:           rec.JobID,
		CampaignID:      rec.CampaignID,
		Kind:            string(rec.Kind),
		Slot:            rec.Slot,
		State:           rec.State,
		PreflightStatus: rec.PreflightStatus,
		ErrorText:       rec.Error,
		DurationMs:      rec.DurationMs,
	})
}

// Submit runs one WorkItem through queueing, slot locking (for GPU/Profile),
// probe preflight gating, execution, and SQLite receipt persistence.
func (s *Scheduler) Submit(ctx context.Context, item WorkItem) (Receipt, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if item.Execute == nil {
		return Receipt{}, errors.New("scheduler.Submit: Execute function is required")
	}
	if item.Kind == "" {
		item.Kind = ResourceGPU
	}
	if item.ID == "" {
		item.ID = s.nextID(item.Kind)
	}
	if (item.Kind == ResourceGPU || item.Kind == ResourceProfile) && item.Slot == "" {
		item.Slot = "slot-0"
	}

	start := time.Now()
	rec := Receipt{
		JobID:      item.ID,
		CampaignID: item.CampaignID,
		Kind:       item.Kind,
		Slot:       item.Slot,
		State:      "QUEUED",
	}
	s.saveJob(ctx, rec)

	if item.Kind == ResourceGPU || item.Kind == ResourceProfile {
		release, err := s.acquireSlot(ctx, item.Slot)
		if err != nil {
			rec.State = "CANCELED"
			rec.Error = err.Error()
			rec.DurationMs = time.Since(start).Milliseconds()
			s.saveJob(context.Background(), rec)
			return rec, err
		}
		defer release()
	}

	if s.Probes != nil && len(item.Preflight) > 0 {
		if _, err := s.Probes.Preflight(ctx, item.Preflight...); err != nil {
			rec.PreflightStatus = "fail"
			rec.State = "FAILED"
			rec.Error = err.Error()
			rec.DurationMs = time.Since(start).Milliseconds()
			s.saveJob(context.Background(), rec)
			return rec, err
		}
		rec.PreflightStatus = "pass"
	} else if len(item.Preflight) == 0 {
		rec.PreflightStatus = "skipped"
	}

	rec.State = "RUNNING"
	s.saveJob(ctx, rec)

	err := item.Execute(ctx)
	rec.DurationMs = time.Since(start).Milliseconds()
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			rec.State = "CANCELED"
		} else {
			rec.State = "FAILED"
		}
		rec.Error = err.Error()
		s.saveJob(context.Background(), rec)
		return rec, err
	}
	rec.State = "SUCCEEDED"
	s.saveJob(ctx, rec)
	return rec, nil
}

// SubmitLLM routes an LLM chat request through the unified scheduler and gateway.
func (s *Scheduler) SubmitLLM(ctx context.Context, campaignID string, req gateway.ChatRequest) (gateway.ChatResponse, Receipt, error) {
	if s.Gateway == nil {
		return gateway.ChatResponse{}, Receipt{}, errors.New("scheduler.SubmitLLM: Gateway is nil")
	}
	var resp gateway.ChatResponse
	rec, err := s.Submit(ctx, WorkItem{
		CampaignID: campaignID,
		Kind:       ResourceLLM,
		Execute: func(runCtx context.Context) error {
			var cerr error
			resp, cerr = s.Gateway.Chat(runCtx, req)
			return cerr
		},
	})
	return resp, rec, err
}

// SubmitBatch executes multiple WorkItems concurrently across the provided slot names,
// enforcing strict mutual exclusion within each slot while overlapping distinct slots.
func (s *Scheduler) SubmitBatch(ctx context.Context, items []WorkItem, slots []string) ([]Receipt, []error) {
	if ctx == nil {
		ctx = context.Background()
	}
	receipts := make([]Receipt, len(items))
	errs := make([]error, len(items))
	if len(items) == 0 {
		return receipts, errs
	}
	if len(slots) == 0 {
		slots = []string{"slot-0"}
	}
	type indexedItem struct {
		idx  int
		item WorkItem
	}
	jobs := make(chan indexedItem, len(items))
	for i, it := range items {
		jobs <- indexedItem{idx: i, item: it}
	}
	close(jobs)

	var wg sync.WaitGroup
	for _, slot := range slots {
		slotName := slot
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				it := j.item
				if it.Slot == "" {
					it.Slot = slotName
				}
				rec, err := s.Submit(ctx, it)
				receipts[j.idx] = rec
				errs[j.idx] = err
			}
		}()
	}
	wg.Wait()
	return receipts, errs
}

// SubmitCompileAsync launches a non-blocking CPU precompile/preflight task that
// respects context cancellation and reports completion via a 1-buffered channel.
func (s *Scheduler) SubmitCompileAsync(ctx context.Context, fn func(context.Context) error) <-chan error {
	ch := make(chan error, 1)
	if fn == nil {
		ch <- nil
		return ch
	}
	if ctx == nil {
		ctx = context.Background()
	}
	go func() {
		select {
		case <-ctx.Done():
			ch <- ctx.Err()
		default:
			ch <- fn(ctx)
		}
	}()
	return ch
}
