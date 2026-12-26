// Package scheduler provides the unified L2 resource admission, cross-process
// POSIX flock GPU/profile slot locking, automatic probe preflight gating,
// gateway LLM routing, and SQLite receipt persistence surface.
package scheduler

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// ResourceKind classifies a scheduled unit of work.
type ResourceKind string

const (
	ResourceGPU     ResourceKind = "gpu"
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
	TraceID         string       `json:"trace_id,omitempty"`
	SpanID          string       `json:"span_id,omitempty"`
	Kind            ResourceKind `json:"kind"`
	Slot            string       `json:"slot,omitempty"`
	State           string       `json:"state"`
	PreflightStatus string       `json:"preflight_status,omitempty"`
	Error           string       `json:"error,omitempty"`
	DurationMs      int64        `json:"duration_ms"`
}

// Scheduler coordinates exclusive cross-process GPU/profile slots, probe preflight gates,
// and SQLite job receipts behind a single L2 surface.
type Scheduler struct {
	Probes *probe.Registry
	Store  *store.DB

	seq atomic.Int64
}

// New constructs a Scheduler wired to optional probe registry and store.
func New(probes *probe.Registry, db *store.DB) *Scheduler {
	if probes != nil && db != nil {
		probes.WithStore(db)
	}
	return &Scheduler{
		Probes: probes,
		Store:  db,
	}
}

func (s *Scheduler) nextID(kind ResourceKind) string {
	n := s.seq.Add(1)
	return fmt.Sprintf("%s-%d-%d", kind, time.Now().UTC().UnixNano(), n)
}

func (s *Scheduler) acquireSlot(ctx context.Context, slot string) (context.Context, func(), error) {
	if slot == "" {
		slot = "slot-0"
	}
	return proc.LockSlot(ctx, slot)
}

func (s *Scheduler) saveJob(ctx context.Context, rec Receipt) {
	if s.Store == nil {
		return
	}
	if ctx == nil {
		ctx = context.Background()
	} else {
		ctx = context.WithoutCancel(ctx)
	}
	if err := s.Store.UpsertSchedulerJob(ctx, store.SchedulerJob{
		JobID:           rec.JobID,
		CampaignID:      rec.CampaignID,
		Kind:            string(rec.Kind),
		Slot:            rec.Slot,
		State:           rec.State,
		PreflightStatus: rec.PreflightStatus,
		ErrorText:       rec.Error,
		DurationMs:      rec.DurationMs,
	}); err != nil {
		_, _, _ = s.Store.RecordFriction(ctx, store.Friction{
			CampaignID: rec.CampaignID,
			Source:     "engine",
			Kind:       "tool-failure",
			Signature:  "scheduler:upsert_job_failed",
			Tool:       "scheduler",
			Text:       fmt.Sprintf("failed to persist scheduler receipt %s: %v", rec.JobID, err),
		})
	}
}

// Submit runs one WorkItem through queueing, cross-process slot locking (for GPU/Profile),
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
	tracedCtx, sp := store.StartJobSpan(ctx, item.CampaignID, item.ID)
	rec := Receipt{
		JobID:      item.ID,
		CampaignID: item.CampaignID,
		TraceID:    sp.TraceID,
		SpanID:     sp.SpanID,
		Kind:       item.Kind,
		Slot:       item.Slot,
		State:      "QUEUED",
	}
	s.saveJob(tracedCtx, rec)

	runCtx := tracedCtx
	if item.Kind == ResourceGPU || item.Kind == ResourceProfile {
		lockedCtx, release, err := s.acquireSlot(tracedCtx, item.Slot)
		if err != nil {
			rec.State = "CANCELED"
			if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
				rec.State = "FAILED"
			}
			rec.Error = err.Error()
			rec.DurationMs = time.Since(start).Milliseconds()
			s.saveJob(context.Background(), rec)
			return rec, err
		}
		defer release()
		runCtx = lockedCtx
	}

	if s.Probes != nil && len(item.Preflight) > 0 {
		if _, err := s.Probes.Preflight(runCtx, item.Preflight...); err != nil {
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
	s.saveJob(runCtx, rec)

	err := item.Execute(runCtx)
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
	s.saveJob(runCtx, rec)
	return rec, nil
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
