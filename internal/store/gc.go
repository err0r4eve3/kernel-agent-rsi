package store

import (
	"context"
	"database/sql"
	"fmt"
	"os"
	"time"
)

// GCReport summarizes telemetry pruning and SQLite compaction results.
type GCReport struct {
	RetentionDays        int    `json:"retention_days"`
	DryRun               bool   `json:"dry_run"`
	CutoffUTC            string `json:"cutoff_utc"`
	DeletedProbeEvents   int64  `json:"deleted_probe_events"`
	DeletedSchedulerJobs int64  `json:"deleted_scheduler_jobs"`
	BytesBefore          int64  `json:"bytes_before"`
	BytesAfter           int64  `json:"bytes_after"`
	ReclaimedBytes       int64  `json:"reclaimed_bytes"`
}

func sqliteFilesBytes(path string) int64 {
	if path == "" || path == ":memory:" {
		return 0
	}
	var total int64
	for _, p := range []string{path, path + "-wal", path + "-shm"} {
		if info, err := os.Stat(p); err == nil && !info.IsDir() {
			total += info.Size()
		}
	}
	return total
}

// The rows that gc removes. "campaign audit" must reach the same verdict before and after, so gc keeps the
// newest probe event of each campaign (and of the rows without one), the newest finished job of each
// campaign, and every job that skipped its preflight, because the audit reports those.
const (
	prunableProbeEvents = `FROM probe_events WHERE created_at < ?
	AND id NOT IN (SELECT MAX(id) FROM probe_events GROUP BY campaign_id)`
	prunableSchedulerJobs = `FROM scheduler_jobs WHERE state IN ('SUCCEEDED', 'FAILED', 'CANCELED') AND updated_at < ?
	AND (campaign_id = '' OR (preflight_status <> 'skipped' AND slot NOT IN ('sweep-gpu-meter', 'profile-gpu-meter', 'gpu-lock-wait-meter') AND rowid NOT IN (
		SELECT MAX(rowid) FROM scheduler_jobs WHERE state IN ('SUCCEEDED', 'FAILED', 'CANCELED') GROUP BY campaign_id) AND rowid NOT IN (
		SELECT MAX(rowid) FROM scheduler_jobs WHERE state IN ('SUCCEEDED', 'FAILED', 'CANCELED') AND preflight_status = 'none' GROUP BY campaign_id)))`
)

// VacuumAndPruneTelemetry removes probe_events and terminal scheduler_jobs older than retentionDays
// (0 ignores the age), except the receipts that an audit needs, and runs WAL checkpoint + VACUUM.
func (d *DB) VacuumAndPruneTelemetry(ctx context.Context, retentionDays int, dryRun bool) (GCReport, error) {
	if d == nil || d.sql == nil {
		return GCReport{}, fmt.Errorf("store.VacuumAndPruneTelemetry: db is nil")
	}
	if retentionDays < 0 {
		retentionDays = 0
	}
	cutoff := time.Now().UTC().Add(-time.Duration(retentionDays) * 24 * time.Hour)
	if retentionDays == 0 {
		cutoff = time.Now().UTC().Add(time.Second)
	}
	cutoffStr := cutoff.Format(time.RFC3339Nano)
	rep := GCReport{
		RetentionDays: retentionDays,
		DryRun:        dryRun,
		CutoffUTC:     cutoffStr,
		BytesBefore:   sqliteFilesBytes(d.path),
	}

	if dryRun {
		if err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) `+prunableProbeEvents, cutoffStr).Scan(&rep.DeletedProbeEvents); err != nil {
			return rep, fmt.Errorf("count stale probe_events: %w", err)
		}
		if err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) `+prunableSchedulerJobs, cutoffStr).Scan(&rep.DeletedSchedulerJobs); err != nil {
			return rep, fmt.Errorf("count stale scheduler_jobs: %w", err)
		}
		rep.BytesAfter = rep.BytesBefore
		return rep, nil
	}

	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		resP, err := conn.ExecContext(ctx, `DELETE `+prunableProbeEvents, cutoffStr)
		if err != nil {
			return fmt.Errorf("prune probe_events: %w", err)
		}
		rep.DeletedProbeEvents, _ = resP.RowsAffected()

		resJ, err := conn.ExecContext(ctx, `DELETE `+prunableSchedulerJobs, cutoffStr)
		if err != nil {
			return fmt.Errorf("prune scheduler_jobs: %w", err)
		}
		rep.DeletedSchedulerJobs, _ = resJ.RowsAffected()
		return nil
	})
	if err != nil {
		return rep, err
	}

	if d.path != "" && d.path != ":memory:" {
		// best-effort: the report measures the files, and SQLite checkpoints again on its own
		_, _ = d.sql.ExecContext(ctx, `PRAGMA wal_checkpoint(TRUNCATE);`)
	}
	if _, err := d.sql.ExecContext(ctx, `VACUUM;`); err != nil {
		return rep, fmt.Errorf("vacuum sqlite: %w", err)
	}
	if d.path != "" && d.path != ":memory:" {
		// best-effort: the report measures the files, and SQLite checkpoints again on its own
		_, _ = d.sql.ExecContext(ctx, `PRAGMA wal_checkpoint(TRUNCATE);`)
	}
	rep.BytesAfter = sqliteFilesBytes(d.path)
	if rep.BytesBefore > rep.BytesAfter {
		rep.ReclaimedBytes = rep.BytesBefore - rep.BytesAfter
	}
	return rep, nil
}
