package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// ProbeEvent is one persisted record emitted by internal/probe.
type ProbeEvent struct {
	ID           int64          `json:"id"`
	CampaignID   string         `json:"campaign_id,omitempty"`
	SubmissionID string         `json:"submission_id,omitempty"`
	ProbeID      string         `json:"probe_id"`
	Kind         string         `json:"kind"`
	Status       string         `json:"status"`
	Coverage     string         `json:"coverage"`
	Metrics      map[string]any `json:"metrics,omitempty"`
	Reasons      []string       `json:"reasons,omitempty"`
	ArtifactRef  string         `json:"artifact_ref,omitempty"`
	DurationMs   int64          `json:"duration_ms"`
	CreatedAt    string         `json:"created_at"`
}

// SchedulerJob is one persisted work-item receipt emitted by internal/scheduler.
type SchedulerJob struct {
	JobID           string `json:"job_id"`
	CampaignID      string `json:"campaign_id,omitempty"`
	Kind            string `json:"kind"`
	Slot            string `json:"slot,omitempty"`
	State           string `json:"state"`
	PreflightStatus string `json:"preflight_status,omitempty"`
	ErrorText       string `json:"error_text,omitempty"`
	DurationMs      int64  `json:"duration_ms"`
	CreatedAt       string `json:"created_at"`
	UpdatedAt       string `json:"updated_at"`
}

// RecordProbeEvent appends one probe result row to probe_events.
func (d *DB) RecordProbeEvent(ctx context.Context, ev ProbeEvent) (int64, error) {
	if d == nil || d.sql == nil {
		return 0, fmt.Errorf("store.RecordProbeEvent: db is nil")
	}
	cov := strings.TrimSpace(ev.Coverage)
	if cov == "" {
		cov = "complete"
	}
	metricsJSON := "{}"
	if len(ev.Metrics) > 0 {
		b, err := json.Marshal(ev.Metrics)
		if err != nil {
			return 0, fmt.Errorf("marshal probe metrics: %w", err)
		}
		metricsJSON = string(b)
	}
	reasonsJSON := "[]"
	if len(ev.Reasons) > 0 {
		b, err := json.Marshal(ev.Reasons)
		if err != nil {
			return 0, fmt.Errorf("marshal probe reasons: %w", err)
		}
		reasonsJSON = string(b)
	}
	ts := ev.CreatedAt
	if ts == "" {
		ts = nowUTC()
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
INSERT INTO probe_events (campaign_id, submission_id, probe_id, kind, status, coverage, metrics_json, reasons_json, artifact_ref, duration_ms, created_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			ev.CampaignID, ev.SubmissionID, ev.ProbeID, ev.Kind, ev.Status, cov, metricsJSON, reasonsJSON, ev.ArtifactRef, ev.DurationMs, ts,
		)
		if err != nil {
			return err
		}
		id, err = res.LastInsertId()
		return err
	})
	return id, err
}

// ListProbeEvents returns up to limit most recent probe events (optionally filtered by kind).
func (d *DB) ListProbeEvents(ctx context.Context, kind string, limit int) ([]ProbeEvent, error) {
	if d == nil || d.sql == nil {
		return nil, fmt.Errorf("store.ListProbeEvents: db is nil")
	}
	if limit <= 0 {
		limit = 20
	}
	cols, err := tableColumns(ctx, d.sql, "probe_events")
	if err != nil {
		return nil, err
	}
	cExpr, sExpr := "''", "''"
	if len(cols) == 0 || cols["campaign_id"] {
		cExpr = "campaign_id"
	}
	if len(cols) == 0 || cols["submission_id"] {
		sExpr = "submission_id"
	}
	where := ""
	args := []any{}
	if k := strings.TrimSpace(kind); k != "" {
		where = "WHERE kind = ? "
		args = append(args, k)
	}
	args = append(args, limit)
	rows, err := d.sql.QueryContext(ctx, fmt.Sprintf(`
SELECT id, %s, %s, probe_id, kind, status, coverage, metrics_json, reasons_json, artifact_ref, duration_ms, created_at
FROM probe_events %sORDER BY id DESC LIMIT ?`, cExpr, sExpr, where), args...)
	if err != nil {
		return nil, err
	}
	return scanProbeEvents(rows)
}

// HasProbeSummary reports whether a probe whose ID starts with idPrefix gave a summary for the campaign, or for
// no campaign in particular. A profiler that ended with warnings can have given one. One that captured no kernel
// gave none, whatever its status.
func (d *DB) HasProbeSummary(ctx context.Context, campaignID, idPrefix string) (bool, error) {
	if d == nil || d.sql == nil {
		return false, fmt.Errorf("store.HasProbeSummary: db is nil")
	}
	cols, err := tableColumns(ctx, d.sql, "probe_events")
	if err != nil || len(cols) == 0 {
		return false, err
	}
	scope := "campaign_id IN ('', ?2)"
	if !cols["campaign_id"] { // a ledger older than schema 12 that is open read-only
		scope = "?2 = ?2"
	}
	var ok bool
	err = d.sql.QueryRowContext(ctx, `SELECT EXISTS (SELECT 1 FROM probe_events
		WHERE substr(probe_id, 1, length(?1)) = ?1 AND lower(status) IN ('pass', 'warn') AND `+scope+`
		AND CASE WHEN json_valid(metrics_json) THEN trim(json_extract(metrics_json, '$.summary')) <> '' ELSE 0 END)`,
		idPrefix, campaignID).Scan(&ok)
	return ok, err
}

func scanProbeEvents(rows *sql.Rows) ([]ProbeEvent, error) {
	defer rows.Close()
	var out []ProbeEvent
	for rows.Next() {
		var ev ProbeEvent
		var mRaw, rRaw string
		if err := rows.Scan(&ev.ID, &ev.CampaignID, &ev.SubmissionID, &ev.ProbeID, &ev.Kind, &ev.Status, &ev.Coverage, &mRaw, &rRaw, &ev.ArtifactRef, &ev.DurationMs, &ev.CreatedAt); err != nil {
			return nil, err
		}
		if mRaw != "" && mRaw != "{}" {
			_ = json.Unmarshal([]byte(mRaw), &ev.Metrics)
		}
		if rRaw != "" && rRaw != "[]" {
			_ = json.Unmarshal([]byte(rRaw), &ev.Reasons)
		}
		out = append(out, ev)
	}
	return out, rows.Err()
}

// SweepGPUMeterSlot marks scheduler_jobs rows that meter uncached GPU time spent inside campaign_sweep.
// Keeping this on scheduler_jobs needs no table of its own while feeding GetCampaignUsage.
const SweepGPUMeterSlot = "sweep-gpu-meter"

// ProfileGPUMeterSlot marks scheduler_jobs rows that meter out-of-band hotspot profiling GPU time
// so GetCampaignUsage includes profiling work in MaxGPUMillis budgets.
const ProfileGPUMeterSlot = "profile-gpu-meter"

// GPULockWaitMeterSlot marks scheduler_jobs rows that meter cross-process GPU lock wait outside
// campaign_submissions (for example inspectOnce, warm-start profiling, and campaign_sweep).
const GPULockWaitMeterSlot = "gpu-lock-wait-meter"

// LockWaitSpanPreflight identifies scheduler_jobs rows carrying exact [created_at, updated_at]
// UTC lock-wait intervals so GetCampaignUsage deduplicates concurrent waits via interval union.
const LockWaitSpanPreflight = "lock_wait_span"

// RecordSweepGPUMillis persists one uncached sweep GPU measurement into scheduler_jobs so
// campaign GPU budgets account for sweep trials that never become submissions.
func (d *DB) RecordSweepGPUMillis(ctx context.Context, campaignID, jobID string, durationMs int64) error {
	return d.recordMeterSlotMillis(ctx, campaignID, jobID, "gpu", SweepGPUMeterSlot, durationMs)
}

// RecordProfileGPUMillis persists net GPU milliseconds spent in out-of-band hotspot profiling.
func (d *DB) RecordProfileGPUMillis(ctx context.Context, campaignID, jobID string, durationMs int64) error {
	if d == nil || durationMs <= 0 || strings.TrimSpace(campaignID) == "" {
		return nil
	}
	return d.recordMeterSlotMillis(ctx, campaignID, jobID, "profile", ProfileGPUMeterSlot, durationMs)
}

func (d *DB) recordMeterSlotMillis(ctx context.Context, campaignID, jobID, kind, slot string, durationMs int64) error {
	if durationMs <= 0 {
		durationMs = 1
	}
	return d.UpsertSchedulerJob(ctx, SchedulerJob{
		JobID:           jobID,
		CampaignID:      campaignID,
		Kind:            kind,
		Slot:            slot,
		State:           "SUCCEEDED",
		PreflightStatus: "metered",
		DurationMs:      durationMs,
	})
}

// RecordGPULockWaitSpans persists exact UTC [Start, End] lock-wait intervals into scheduler_jobs.
// When ownerSubmissionID is non-empty, ErrorText links the span to that submission so GetCampaignUsage
// merges concurrent intervals across submissions and auxiliary jobs without double-counting scalar columns.
func (d *DB) RecordGPULockWaitSpans(ctx context.Context, campaignID, jobPrefix, ownerSubmissionID string, spans []proc.TimeSpan) error {
	if d == nil || d.sql == nil || strings.TrimSpace(campaignID) == "" || len(spans) == 0 {
		return nil
	}
	for idx, sp := range spans {
		if !sp.End.After(sp.Start) {
			continue
		}
		durMs := sp.End.Sub(sp.Start).Milliseconds()
		if err := d.UpsertSchedulerJob(ctx, SchedulerJob{
			JobID:           fmt.Sprintf("%s-%d", jobPrefix, idx),
			CampaignID:      campaignID,
			Kind:            "gpu",
			Slot:            GPULockWaitMeterSlot,
			State:           "SUCCEEDED",
			PreflightStatus: LockWaitSpanPreflight,
			ErrorText:       strings.TrimSpace(ownerSubmissionID),
			DurationMs:      durMs,
			CreatedAt:       sp.Start.UTC().Format("2006-01-02T15:04:05.999999999Z07:00"),
			UpdatedAt:       sp.End.UTC().Format("2006-01-02T15:04:05.999999999Z07:00"),
		}); err != nil {
			return err
		}
	}
	return nil
}

// UpsertSchedulerJob inserts or updates a scheduler job state receipt.
func (d *DB) UpsertSchedulerJob(ctx context.Context, job SchedulerJob) error {
	if d == nil || d.sql == nil {
		return fmt.Errorf("store.UpsertSchedulerJob: db is nil")
	}
	if strings.TrimSpace(job.JobID) == "" {
		return fmt.Errorf("store.UpsertSchedulerJob: job_id is required")
	}
	now := nowUTC()
	created := job.CreatedAt
	if created == "" {
		created = now
	}
	updated := job.UpdatedAt
	if updated == "" {
		updated = now
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
INSERT INTO scheduler_jobs (job_id, campaign_id, kind, slot, state, preflight_status, error_text, duration_ms, created_at, updated_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(job_id) DO UPDATE SET
    campaign_id = excluded.campaign_id,
    kind = excluded.kind,
    slot = excluded.slot,
    state = excluded.state,
    preflight_status = excluded.preflight_status,
    error_text = excluded.error_text,
    duration_ms = excluded.duration_ms,
    updated_at = excluded.updated_at`,
			job.JobID, job.CampaignID, job.Kind, job.Slot, job.State, job.PreflightStatus, job.ErrorText, job.DurationMs, created, updated,
		)
		return err
	})
}

// ListSchedulerJobs returns up to limit most recently updated scheduler jobs.
func (d *DB) ListSchedulerJobs(ctx context.Context, campaignID string, limit int) ([]SchedulerJob, error) {
	if d == nil || d.sql == nil {
		return nil, fmt.Errorf("store.ListSchedulerJobs: db is nil")
	}
	if limit <= 0 {
		limit = 50
	}
	where := ""
	args := []any{}
	if cid := strings.TrimSpace(campaignID); cid != "" {
		where = "WHERE campaign_id = ? "
		args = append(args, cid)
	}
	args = append(args, limit)
	rows, err := d.sql.QueryContext(ctx, `
SELECT job_id, campaign_id, kind, slot, state, preflight_status, error_text, duration_ms, created_at, updated_at
FROM scheduler_jobs `+where+`ORDER BY updated_at DESC, job_id DESC LIMIT ?`, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var out []SchedulerJob
	for rows.Next() {
		var j SchedulerJob
		if err := rows.Scan(&j.JobID, &j.CampaignID, &j.Kind, &j.Slot, &j.State, &j.PreflightStatus, &j.ErrorText, &j.DurationMs, &j.CreatedAt, &j.UpdatedAt); err != nil {
			return nil, err
		}
		out = append(out, j)
	}
	return out, rows.Err()
}

// SubmissionJobState returns the state of the scheduler job of a submission that changed last, or "" when the
// submission has no job. A job ID has the submission ID as its start or its end.
func (d *DB) SubmissionJobState(ctx context.Context, campaignID, submissionID string) (string, error) {
	if d == nil || d.sql == nil {
		return "", fmt.Errorf("store.SubmissionJobState: db is nil")
	}
	var state string
	err := d.sql.QueryRowContext(ctx, `SELECT state FROM scheduler_jobs WHERE campaign_id = ?1
		AND (job_id = ?2 OR substr(job_id, 1, length(?2) + 1) = ?2 || '-' OR substr(job_id, -length(?2) - 1) = '-' || ?2)
		ORDER BY updated_at DESC, job_id DESC LIMIT 1`, campaignID, submissionID).Scan(&state)
	if errors.Is(err, sql.ErrNoRows) {
		return "", nil
	}
	return state, err
}

// CampaignReceipts counts the scheduler and probe receipts of one campaign.
type CampaignReceipts struct {
	Jobs             int // all scheduler jobs
	OpenJobs         int // QUEUED or RUNNING
	SkippedPreflight int
	NonePreflight    int
	ProbeEvents      int
	UnscopedProbes   int // rows without a campaign ID, written before schema 12
}

// CountCampaignReceipts reads every receipt of campaignID, so the numbers do not depend on how much other
// campaigns wrote. It also reads a ledger from before schema 12, whose probe rows have no campaign ID.
func (d *DB) CountCampaignReceipts(ctx context.Context, campaignID string) (CampaignReceipts, error) {
	var r CampaignReceipts
	if d == nil || d.sql == nil {
		return r, fmt.Errorf("store.CountCampaignReceipts: db is nil")
	}
	if err := d.sql.QueryRowContext(ctx, `
SELECT COUNT(*), COUNT(CASE WHEN state IN ('QUEUED', 'RUNNING') THEN 1 END), COUNT(CASE WHEN preflight_status = 'skipped' THEN 1 END), COUNT(CASE WHEN preflight_status = 'none' THEN 1 END)
FROM scheduler_jobs WHERE campaign_id = ?`, campaignID).Scan(&r.Jobs, &r.OpenJobs, &r.SkippedPreflight, &r.NonePreflight); err != nil {
		return r, fmt.Errorf("count scheduler_jobs: %w", err)
	}
	cols, err := tableColumns(ctx, d.sql, "probe_events")
	if err != nil {
		return r, fmt.Errorf("read probe_events columns: %w", err)
	}
	owner := "''"
	if cols["campaign_id"] {
		owner = "campaign_id"
	}
	if err := d.sql.QueryRowContext(ctx, `
SELECT COUNT(CASE WHEN `+owner+` = ? THEN 1 END), COUNT(CASE WHEN `+owner+` = '' THEN 1 END) FROM probe_events`,
		campaignID).Scan(&r.ProbeEvents, &r.UnscopedProbes); err != nil {
		return r, fmt.Errorf("count probe_events: %w", err)
	}
	return r, nil
}
