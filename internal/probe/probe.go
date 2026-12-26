// Package probe defines the single canonical probing and telemetry surface (L0)
// for host resources, GPU utilization/exclusivity, profilers, LLM endpoints, and
// local/remote job liveness.
package probe

import (
	"context"
	"fmt"
	"sort"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Kind classifies a probe domain.
type Kind string

const (
	KindHost        Kind = "host"
	KindGPU         Kind = "gpu"
	KindEnvironment Kind = "environment"
	KindProfiler    Kind = "profiler"
)

// Status reports the outcome of one probe check.
type Status string

const (
	StatusPass  Status = "pass"
	StatusWarn  Status = "warn"
	StatusFail  Status = "fail"
	StatusError Status = "error"
)

// Coverage reports whether all requested metrics were observed.
type Coverage string

const (
	CoverageComplete Coverage = "complete"
	CoveragePartial  Coverage = "partial"
)

// Report is the unified result returned by every Probe implementation.
type Report struct {
	ProbeID           string         `json:"probe_id"`
	Kind              Kind           `json:"kind"`
	Status            Status         `json:"status"`
	Coverage          Coverage       `json:"coverage"`
	Metrics           map[string]any `json:"metrics,omitempty"`
	MissingDimensions []string       `json:"missing_dimensions,omitempty"`
	Reasons           []string       `json:"reasons,omitempty"`
	ArtifactRef       string         `json:"artifact_ref,omitempty"`
	DurationMs        int64          `json:"duration_ms"`
	Timestamp         string         `json:"timestamp"`
}

// Passed returns true when the probe did not fail or error.
func (r Report) Passed() bool {
	return r.Status == StatusPass || r.Status == StatusWarn
}

// Probe is the uniform interface implemented by all health, gate, and telemetry probes.
type Probe interface {
	ID() string
	Kind() Kind
	Check(ctx context.Context) Report
}

// FuncProbe adapts a plain function into a Probe.
type FuncProbe struct {
	id   string
	kind Kind
	fn   func(ctx context.Context) Report
}

// NewFuncProbe wraps fn as a Probe with the given id and kind.
func NewFuncProbe(id string, kind Kind, fn func(ctx context.Context) Report) Probe {
	return FuncProbe{id: id, kind: kind, fn: fn}
}

func (f FuncProbe) ID() string { return f.id }
func (f FuncProbe) Kind() Kind { return f.kind }
func (f FuncProbe) Check(ctx context.Context) Report {
	start := time.Now()
	if f.fn == nil {
		return Report{
			ProbeID:    f.id,
			Kind:       f.kind,
			Status:     StatusError,
			Coverage:   CoveragePartial,
			Reasons:    []string{"probe function is nil"},
			DurationMs: time.Since(start).Milliseconds(),
			Timestamp:  time.Now().UTC().Format(time.RFC3339Nano),
		}
	}
	rep := f.fn(ctx)
	if rep.ProbeID == "" {
		rep.ProbeID = f.id
	}
	if rep.Kind == "" {
		rep.Kind = f.kind
	}
	if rep.Coverage == "" {
		rep.Coverage = CoverageComplete
	}
	if rep.Status == "" {
		rep.Status = StatusPass
	}
	if rep.DurationMs == 0 {
		rep.DurationMs = time.Since(start).Milliseconds()
	}
	if rep.Timestamp == "" {
		rep.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	}
	return rep
}

// Registry manages registered probes and optionally persists every Report to SQLite.
type Registry struct {
	mu           sync.RWMutex
	probes       map[string]Probe
	db           *store.DB
	campaignID   string
	submissionID string
	lastErr      error
}

// NewRegistry creates an empty thread-safe probe Registry.
func NewRegistry() *Registry {
	return &Registry{probes: make(map[string]Probe)}
}

// WithStore attaches a SQLite store for automatic probe_events recording.
func (r *Registry) WithStore(db *store.DB) *Registry {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.db = db
	return r
}

// WithCampaign binds subsequent probe_events rows to campaignID (and optional submissionID).
func (r *Registry) WithCampaign(campaignID, submissionID string) *Registry {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.campaignID = campaignID
	r.submissionID = submissionID
	return r
}

// LastPersistError returns the most recent probe_events persistence error, if any.
func (r *Registry) LastPersistError() error {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.lastErr
}

// Register adds or replaces a probe by ID.
func (r *Registry) Register(p Probe) {
	if r == nil || p == nil || p.ID() == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.probes[p.ID()] = p
}

// Get returns a registered probe by ID.
func (r *Registry) Get(id string) (Probe, bool) {
	if r == nil {
		return nil, false
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	p, ok := r.probes[id]
	return p, ok
}

// List returns all registered probe IDs in sorted order.
func (r *Registry) List() []string {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]string, 0, len(r.probes))
	for id := range r.probes {
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}

func (r *Registry) persist(ctx context.Context, rep Report) {
	r.mu.RLock()
	db := r.db
	campID := r.campaignID
	subID := r.submissionID
	r.mu.RUnlock()
	if db == nil {
		return
	}
	if ctx == nil {
		ctx = context.Background()
	} else {
		ctx = context.WithoutCancel(ctx)
	}
	cov := string(rep.Coverage)
	if cov != "partial" {
		cov = "complete"
	}
	st := string(rep.Status)
	switch rep.Status {
	case StatusPass, StatusWarn, StatusFail, StatusError:
	default:
		st = string(StatusError)
	}
	metrics := rep.Metrics
	if sp := store.TraceSpanFromContext(ctx); sp.TraceID != "" {
		cp := make(map[string]any, len(rep.Metrics)+2)
		for k, v := range rep.Metrics {
			cp[k] = v
		}
		cp["trace_id"] = sp.TraceID
		if sp.SpanID != "" {
			cp["parent_span_id"] = sp.SpanID
		}
		metrics = cp
	}
	_, err := db.RecordProbeEvent(ctx, store.ProbeEvent{
		CampaignID:   campID,
		SubmissionID: subID,
		ProbeID:      rep.ProbeID,
		Kind:         string(rep.Kind),
		Status:       st,
		Coverage:     cov,
		Metrics:      metrics,
		Reasons:      rep.Reasons,
		ArtifactRef:  rep.ArtifactRef,
		DurationMs:   rep.DurationMs,
		CreatedAt:    rep.Timestamp,
	})
	if err != nil {
		r.mu.Lock()
		r.lastErr = err
		r.mu.Unlock()
	}
}

// RunOne executes a single probe by ID and records its event when a store is attached.
func (r *Registry) RunOne(ctx context.Context, id string) (Report, bool) {
	p, ok := r.Get(id)
	if !ok {
		return Report{}, false
	}
	if ctx == nil {
		ctx = context.Background()
	}
	start := time.Now()
	rep := p.Check(ctx)
	if rep.ProbeID == "" {
		rep.ProbeID = p.ID()
	}
	if rep.Kind == "" {
		rep.Kind = p.Kind()
	}
	if rep.Coverage == "" {
		rep.Coverage = CoverageComplete
	}
	if rep.DurationMs == 0 {
		rep.DurationMs = time.Since(start).Milliseconds()
	}
	if rep.Timestamp == "" {
		rep.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	}
	r.persist(ctx, rep)
	return rep, true
}

// RunAll executes every registered probe in sorted ID order.
func (r *Registry) RunAll(ctx context.Context) []Report {
	ids := r.List()
	out := make([]Report, 0, len(ids))
	for _, id := range ids {
		if rep, ok := r.RunOne(ctx, id); ok {
			out = append(out, rep)
		}
	}
	return out
}

// Preflight runs the named probes (or all registered probes when ids is empty).
// Fails closed if any requested probe is unregistered or reports fail/error.
func (r *Registry) Preflight(ctx context.Context, ids ...string) ([]Report, error) {
	if r == nil {
		return nil, nil
	}
	targets := ids
	if len(targets) == 0 {
		targets = r.List()
	}
	reports := make([]Report, 0, len(targets))
	for _, id := range targets {
		rep, ok := r.RunOne(ctx, id)
		if !ok {
			return reports, fmt.Errorf("probe %q is not registered", id)
		}
		reports = append(reports, rep)
		if !rep.Passed() {
			reason := string(rep.Status)
			if len(rep.Reasons) > 0 {
				reason = rep.Reasons[0]
			}
			return reports, fmt.Errorf("preflight probe %q failed: %s", id, reason)
		}
	}
	return reports, nil
}
