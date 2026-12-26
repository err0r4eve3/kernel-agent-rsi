package store

import (
	"context"
	"database/sql"
	"errors"
)

// RSI layers with a recorded history. The candidate layer has none: campaign_submissions already is one.
const (
	RSILayerExperience = "experience"
	RSILayerFailure    = "failure"
	RSILayerHarness    = "harness"
	RSILayerGate       = "gate"
)

// RSIEvent is one change of an RSI layer. Triggers in schema.sql write the playbook, failure-cluster and
// harness-version events; code writes the events that leave no row behind (scans, rejections, gate results).
type RSIEvent struct {
	ID        int64   `json:"id"`
	Layer     string  `json:"layer"`
	Kind      string  `json:"kind"`
	SubjectID string  `json:"subject_id,omitempty"`
	Scope     string  `json:"scope,omitempty"`
	Delta     float64 `json:"delta"`
	Detail    string  `json:"detail,omitempty"`
	CreatedAt string  `json:"created_at"`
}

// InsertRSIEvent writes ev on conn, so callers inside WithTx keep the event in their own transaction.
func InsertRSIEvent(ctx context.Context, conn *sql.Conn, ev RSIEvent) error {
	if ev.Layer == "" || ev.Kind == "" {
		return errors.New("rsi event needs layer and kind")
	}
	if ev.CreatedAt == "" {
		ev.CreatedAt = nowUTC()
	}
	_, err := conn.ExecContext(ctx, `
		INSERT INTO rsi_events (layer, kind, subject_id, scope, delta, detail, created_at)
		VALUES (?, ?, ?, ?, ?, ?, ?)`,
		ev.Layer, ev.Kind, ev.SubjectID, ev.Scope, ev.Delta, ev.Detail, ev.CreatedAt)
	return err
}

// AppendRSIEvents records events in one transaction of their own.
func (d *DB) AppendRSIEvents(ctx context.Context, evs ...RSIEvent) error {
	if len(evs) == 0 {
		return nil
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		for _, ev := range evs {
			if err := InsertRSIEvent(ctx, conn, ev); err != nil {
				return err
			}
		}
		return nil
	})
}

// ListRSIEvents returns the full history in write order. A ledger older than schema 13 has none.
func (d *DB) ListRSIEvents(ctx context.Context) ([]RSIEvent, error) {
	if ok, err := d.hasTable(ctx, "rsi_events"); err != nil || !ok {
		return nil, err
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, layer, kind, subject_id, scope, delta, detail, created_at FROM rsi_events ORDER BY id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []RSIEvent
	for rows.Next() {
		var ev RSIEvent
		if err := rows.Scan(&ev.ID, &ev.Layer, &ev.Kind, &ev.SubjectID, &ev.Scope, &ev.Delta, &ev.Detail, &ev.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, ev)
	}
	return out, rows.Err()
}

// RSILevel is the present size of one state table for one scope. Its Kind names the rsi_events kind whose
// deltas lead to Value; whatever they do not explain happened before the history began.
type RSILevel struct {
	Layer, Kind, Scope string
	Value              float64
}

// ListRSILevels reads the present counters of the playbook, failure-cluster and harness tables.
func (d *DB) ListRSILevels(ctx context.Context) ([]RSILevel, error) {
	var out []RSILevel
	for _, q := range []struct{ table, layer, kind, sql string }{
		{"playbook_bullets", RSILayerExperience, "active", `SELECT scope, SUM(active) FROM playbook_bullets GROUP BY scope`},
		{"playbook_bullets", RSILayerExperience, "helpful", `SELECT scope, SUM(helpful_count) FROM playbook_bullets GROUP BY scope`},
		{"playbook_bullets", RSILayerExperience, "harmful", `SELECT scope, SUM(harmful_count) FROM playbook_bullets GROUP BY scope`},
		{"datarsi_failure_clusters", RSILayerFailure, "grow", `SELECT campaign_id, SUM(count) FROM datarsi_failure_clusters GROUP BY campaign_id`},
		{"datarsi_failure_clusters", RSILayerFailure, "escalate", `SELECT campaign_id, SUM(escalated) FROM datarsi_failure_clusters GROUP BY campaign_id`},
		{"harness_versions", RSILayerHarness, "adopt", `SELECT '', SUM(adopted) FROM harness_versions HAVING COUNT(*) > 0`},
	} {
		if ok, err := d.hasTable(ctx, q.table); err != nil {
			return nil, err
		} else if !ok {
			continue
		}
		rows, err := d.sql.QueryContext(ctx, q.sql)
		if err != nil {
			return nil, err
		}
		for rows.Next() {
			lv := RSILevel{Layer: q.layer, Kind: q.kind}
			if err := rows.Scan(&lv.Scope, &lv.Value); err != nil {
				_ = rows.Close()
				return nil, err
			}
			out = append(out, lv)
		}
		if err := errors.Join(rows.Err(), rows.Close()); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (d *DB) hasTable(ctx context.Context, name string) (bool, error) {
	var n int
	err := d.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?`, name).Scan(&n)
	return n > 0, err
}
