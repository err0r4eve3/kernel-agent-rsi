// Package scheduler provides the unified L1 resource admission, cross-process
// POSIX flock GPU/profile slot locking, lock-wait span accounting, automatic
// probe preflight gating, bounded exclusive batch execution, and SQLite
// scheduler_jobs receipt persistence surface.
package scheduler

import (
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strings"
	"sync"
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

	// PlaceholderReadinessProbeID and AutonomyReadinessProbeID emit attributable probe_events
	// when no host or GPU preflight guard is configured; receipts record preflight_status="none"
	// so campaign audits distinguish unguarded runs from real host/GPU preflight checks.
	PlaceholderReadinessProbeID = "control-readiness"
	AutonomyReadinessProbeID    = "autonomy-readiness"
)

func allPlaceholderProbes(ids []string) bool {
	if len(ids) == 0 {
		return false
	}
	for _, id := range ids {
		if id != PlaceholderReadinessProbeID && id != AutonomyReadinessProbeID {
			return false
		}
	}
	return true
}

// ErrLockTimeout reports that WorkItem.LockTimeout expired while waiting for a busy device slot.
var ErrLockTimeout = proc.ErrSlotWaitTimeout

// PreflightError wraps a failed probe.Registry.Preflight check so callers classify host/GPU
// admission blocks via typed errors rather than fragile substring matching.
type PreflightError struct {
	Err error
}

func (e *PreflightError) Error() string { return e.Err.Error() }
func (e *PreflightError) Unwrap() error { return e.Err }

// IsPreflightError reports whether err came from a failed scheduler preflight probe.
func IsPreflightError(err error) bool {
	var pe *PreflightError
	return errors.As(err, &pe)
}

// SlotLockError wraps a non-cancellation cross-process slot lock failure.
// Setup is true when the per-user GPU lock directory itself cannot be created or validated.
type SlotLockError struct {
	Setup bool
	Err   error
}

func (e *SlotLockError) Error() string { return e.Err.Error() }
func (e *SlotLockError) Unwrap() error { return e.Err }

// IsSetupLockError reports whether err indicates an unusable GPU lock directory.
func IsSetupLockError(err error) bool {
	var se *SlotLockError
	return errors.As(err, &se) && se.Setup
}

// IsSlotLockError reports whether err came from acquiring a cross-process device slot lock.
func IsSlotLockError(err error) bool {
	var se *SlotLockError
	return errors.As(err, &se)
}

// SlotForDevice returns the canonical scheduler slot name ("slot-<device>") for a GPU index.
func SlotForDevice(device int) string {
	return fmt.Sprintf("slot-%d", device)
}

// LockDevice acquires exclusive cross-process ownership of GPU device via its canonical
// scheduler slot ("slot-<device>"), returning a re-entrant held-slot context and unlock func.
func LockDevice(ctx context.Context, device int) (context.Context, func(), error) {
	return LockDeviceWithTimeout(ctx, device, 0)
}

// LockDeviceWithTimeout acquires exclusive cross-process ownership of GPU device, bounding
// lock wait to maxWait when maxWait > 0 (returning ErrLockTimeout when the slot stays busy).
func LockDeviceWithTimeout(ctx context.Context, device int, maxWait time.Duration) (context.Context, func(), error) {
	lctx, unlock, err := proc.LockSlotWithWaitLimit(ctx, SlotForDevice(device), maxWait)
	if err != nil {
		if ctx != nil && ctx.Err() != nil {
			return ctx, nil, err
		}
		if !errors.Is(err, ErrLockTimeout) && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
			return ctx, nil, &SlotLockError{Setup: errors.Is(err, proc.ErrLockDir), Err: err}
		}
		return ctx, nil, err
	}
	return lctx, unlock, nil
}

// WorkItem describes one job submitted through the unified scheduler.
type WorkItem struct {
	ID             string
	CampaignID     string
	Kind           ResourceKind
	Slot           string        // GPU/profile slot name (default "slot-0")
	LockTimeout    time.Duration // optional max wait to acquire Slot before returning ErrLockTimeout
	LockWaitPrefix string        // optional prefix for persisting RecordGPULockWaitSpans when waited > 0
	Preflight      []string      // probe IDs verified before execution
	Execute        func(ctx context.Context) error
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
	LockWaitMs      int64        `json:"lock_wait_ms,omitempty"`
	DurationMs      int64        `json:"duration_ms"`
}

// Scheduler coordinates exclusive cross-process GPU/profile slots, lock-wait accounting,
// probe preflight gates, and SQLite job receipts behind a single L1 surface.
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

// Default returns a zero-DB Scheduler that enforces cross-process GPU/profile slot locks.
func Default() *Scheduler {
	return New(nil, nil)
}

// CampaignProbeOptions describes the host and GPU preflight probes configured for a campaign or tool job.
type CampaignProbeOptions struct {
	CampaignID       string
	DeviceIndex      int
	Monitor          string
	MinFreeMemMB     int
	MaxRunnableProcs int
	ControlPath      string
	ExcludePGIDFn    func() int
}

// BuildCampaignProbes registers real host and GPU preflight probes on base (creating a new registry when nil),
// falling back to PlaceholderReadinessProbeID only when neither host thresholds nor a GPU monitor are configured.
func BuildCampaignProbes(base *probe.Registry, db *store.DB, opts CampaignProbeOptions) (*probe.Registry, []string) {
	reg := base
	if reg == nil {
		reg = probe.NewRegistry()
	}
	if db != nil {
		reg.WithStore(db)
	}
	if opts.CampaignID != "" {
		reg.WithCampaign(opts.CampaignID, "")
	}
	var preflightIDs []string
	if opts.MinFreeMemMB > 0 || opts.MaxRunnableProcs > 0 {
		reg.Register(probe.HostProbe{Config: probe.HostConfig{
			ID:               "host",
			MinFreeMemMB:     opts.MinFreeMemMB,
			MaxRunnableProcs: opts.MaxRunnableProcs,
		}})
		preflightIDs = append(preflightIDs, "host")
	}
	if opts.Monitor != "" && opts.Monitor != "noop" {
		if gp, gerr := probe.NewGPUProbe(probe.GPUConfig{
			ID:            fmt.Sprintf("gpu-%d", opts.DeviceIndex),
			Backend:       opts.Monitor,
			DeviceIndex:   opts.DeviceIndex,
			ExcludePGIDFn: opts.ExcludePGIDFn,
		}); gerr == nil {
			reg.Register(gp)
			if !slices.Contains(preflightIDs, gp.ID()) {
				preflightIDs = append(preflightIDs, gp.ID())
			}
		}
	}
	if len(preflightIDs) == 0 {
		ctrlPath := opts.ControlPath
		dev := opts.DeviceIndex
		reg.Register(probe.NewFuncProbe(PlaceholderReadinessProbeID, probe.KindEnvironment, func(context.Context) probe.Report {
			if ctrlPath != "" {
				if st, err := os.Stat(ctrlPath); err != nil || st.Size() == 0 {
					return probe.Report{Status: probe.StatusWarn, Reasons: []string{"control source unavailable during preflight"}}
				}
			}
			return probe.Report{Status: probe.StatusPass, Metrics: map[string]any{"device_index": dev}}
		}))
		preflightIDs = append(preflightIDs, PlaceholderReadinessProbeID)
	}
	return reg, preflightIDs
}

// NewCampaignJobScheduler constructs a Store-backed Scheduler using the campaign's real host/GPU
// preflight probes when present, or PlaceholderReadinessProbeID (preflight_status="none") when unconfigured.
func NewCampaignJobScheduler(db *store.DB, opts CampaignProbeOptions) (*Scheduler, []string) {
	if db == nil && opts.MinFreeMemMB <= 0 && opts.MaxRunnableProcs <= 0 && (opts.Monitor == "" || opts.Monitor == "noop") {
		return Default(), nil
	}
	pReg, preflightIDs := BuildCampaignProbes(nil, db, opts)
	return New(pReg, db), preflightIDs
}

func (s *Scheduler) nextID(kind ResourceKind) string {
	n := s.seq.Add(1)
	return fmt.Sprintf("%s-%d-%d", kind, time.Now().UTC().UnixNano(), n)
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

func (s *Scheduler) persistLockWaitSpans(ctx context.Context, campaignID, prefix string, spans []proc.TimeSpan) {
	if s.Store == nil || campaignID == "" || prefix == "" || len(spans) == 0 || proc.MergeTimeSpansMillis(spans, time.Time{}, time.Time{}) <= 0 {
		return
	}
	cleanCtx := context.Background()
	if ctx != nil {
		cleanCtx = context.WithoutCancel(ctx)
	}
	if err := s.Store.RecordGPULockWaitSpans(cleanCtx, campaignID, prefix, "", spans); err != nil {
		// best-effort: record friction without aborting an already-settled or acquired scheduler job
		_, _, _ = s.Store.RecordFriction(cleanCtx, store.Friction{
			CampaignID: campaignID,
			Source:     "engine",
			Kind:       "tool-failure",
			Signature:  "scheduler:lock_wait_span_failed",
			Tool:       "scheduler",
			Text:       fmt.Sprintf("failed to persist lock-wait spans %s: %v", prefix, err),
		})
	}
}

// Submit runs one WorkItem through queueing, cross-process slot locking (for GPU/Profile),
// lock-wait span accounting, probe preflight gating, execution, and SQLite receipt persistence.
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
		var lockWaitMs atomic.Int64
		trackCtx := proc.WithLockWaitTracker(tracedCtx, &lockWaitMs)
		lockedCtx, release, err := proc.LockSlotWithWaitLimit(trackCtx, item.Slot, item.LockTimeout)
		rec.LockWaitMs = lockWaitMs.Load()
		if rec.LockWaitMs > 0 {
			s.persistLockWaitSpans(tracedCtx, item.CampaignID, item.LockWaitPrefix, proc.CompletedLockWaitSpans(trackCtx))
		}
		if err != nil {
			rec.State = "CANCELED"
			if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
				rec.State = "FAILED"
			}
			rec.Error = err.Error()
			rec.DurationMs = time.Since(start).Milliseconds()
			s.saveJob(context.Background(), rec)
			if !errors.Is(err, ErrLockTimeout) && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
				return rec, &SlotLockError{Setup: errors.Is(err, proc.ErrLockDir), Err: err}
			}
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
			return rec, &PreflightError{Err: err}
		}
		if allPlaceholderProbes(item.Preflight) {
			rec.PreflightStatus = "none"
		} else {
			rec.PreflightStatus = "pass"
		}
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

// RunExclusiveBatch acquires all named device slots in canonical sorted order, persists one
// ResourceCompile scheduler_jobs receipt, and runs count tasks under bounded maxParallel concurrency.
func (s *Scheduler) RunExclusiveBatch(
	ctx context.Context,
	campaignID string,
	slots []string,
	maxParallel int,
	count int,
	fn func(ctx context.Context, index int) error,
) (int, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if count <= 0 || fn == nil {
		return 0, nil
	}
	if maxParallel <= 0 {
		maxParallel = 1
	}
	normSlots := make([]string, 0, max(1, len(slots)))
	for _, sl := range slots {
		if strings.TrimSpace(sl) != "" {
			normSlots = append(normSlots, strings.TrimSpace(sl))
		}
	}
	if len(normSlots) == 0 {
		normSlots = []string{"slot-0"}
	}
	slices.Sort(normSlots)
	normSlots = slices.Compact(normSlots)

	jobID := fmt.Sprintf("batch-compile-%d-%d", time.Now().UTC().UnixNano(), s.seq.Add(1))
	start := time.Now()
	tracedCtx, sp := store.StartJobSpan(ctx, campaignID, jobID)
	rec := Receipt{
		JobID:           jobID,
		CampaignID:      campaignID,
		TraceID:         sp.TraceID,
		SpanID:          sp.SpanID,
		Kind:            ResourceGPU,
		Slot:            strings.Join(normSlots, ","),
		State:           "QUEUED",
		PreflightStatus: "none",
	}
	s.saveJob(tracedCtx, rec)

	runCtx := tracedCtx
	var releases []func()
	releaseAll := func() {
		for i := len(releases) - 1; i >= 0; i-- {
			releases[i]()
		}
	}
	for _, sl := range normSlots {
		lockedCtx, rel, err := proc.LockSlot(runCtx, sl)
		if err != nil {
			releaseAll()
			rec.State = "CANCELED"
			if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
				rec.State = "FAILED"
			}
			rec.Error = err.Error()
			rec.DurationMs = time.Since(start).Milliseconds()
			s.saveJob(context.Background(), rec)
			if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
				return 0, &SlotLockError{Setup: errors.Is(err, proc.ErrLockDir), Err: err}
			}
			return 0, err
		}
		releases = append(releases, rel)
		runCtx = lockedCtx
	}
	defer releaseAll()

	rec.State = "RUNNING"
	s.saveJob(runCtx, rec)

	sem := make(chan struct{}, maxParallel)
	var wg sync.WaitGroup
	var succeeded atomic.Int64
	for i := 0; i < count; i++ {
		if runCtx.Err() != nil {
			break
		}
		sem <- struct{}{}
		idx := i
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			if runCtx.Err() != nil {
				return
			}
			if fn(runCtx, idx) == nil {
				succeeded.Add(1)
			}
		}()
	}
	wg.Wait()

	rec.DurationMs = time.Since(start).Milliseconds()
	if err := runCtx.Err(); err != nil {
		rec.State = "CANCELED"
		rec.Error = err.Error()
		s.saveJob(context.Background(), rec)
		return int(succeeded.Load()), err
	}
	rec.State = "SUCCEEDED"
	s.saveJob(runCtx, rec)
	return int(succeeded.Load()), nil
}
