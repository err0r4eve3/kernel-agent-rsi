package store

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
)

// tableColumns inspects PRAGMA table_info(table) and returns the existing column set.
func tableColumns(ctx context.Context, q interface {
	QueryContext(ctx context.Context, query string, args ...any) (*sql.Rows, error)
}, table string) (map[string]bool, error) {
	rows, err := q.QueryContext(ctx, `PRAGMA table_info(`+table+`);`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	cols := make(map[string]bool)
	for rows.Next() {
		var cid, notnull, pk int
		var name, ctype string
		var dflt sql.NullString
		if err := rows.Scan(&cid, &name, &ctype, &notnull, &dflt, &pk); err != nil {
			return nil, err
		}
		cols[name] = true
	}
	return cols, rows.Err()
}

// migrateToV12 idempotently adds Schema 12 auditability columns to pre-existing databases.
func migrateToV12(sqlDB *sql.DB) error {
	ctx := context.Background()
	type colSpec struct {
		table string
		name  string
		ddl   string
	}
	specs := []colSpec{
		{"playbook_bullets", "last_campaign_id", "TEXT NOT NULL DEFAULT ''"},
		{"playbook_bullets", "last_submission_id", "TEXT NOT NULL DEFAULT ''"},
		{"datarsi_trajectories", "submission_id", "TEXT NOT NULL DEFAULT ''"},
		{"datarsi_trajectories", "node_id", "TEXT NOT NULL DEFAULT ''"},
		{"datarsi_trajectories", "source_sha256", "TEXT NOT NULL DEFAULT ''"},
		{"datarsi_trajectories", "mask_sample", "INTEGER NOT NULL DEFAULT 0 CHECK (mask_sample IN (0, 1))"},
		{"datarsi_trajectories", "mask_reason", "TEXT NOT NULL DEFAULT ''"},
		{"datarsi_trajectories", "process_credit", "REAL NOT NULL DEFAULT 0.0"},
		{"datarsi_trajectories", "checklist_gain", "REAL NOT NULL DEFAULT 0.0"},
		{"datarsi_trajectories", "semantic_regression", "INTEGER NOT NULL DEFAULT 0 CHECK (semantic_regression IN (0, 1))"},
		{"probe_events", "campaign_id", "TEXT NOT NULL DEFAULT ''"},
		{"probe_events", "submission_id", "TEXT NOT NULL DEFAULT ''"},
		{"campaign_contracts", "harness_version_id", "TEXT NOT NULL DEFAULT ''"},
		{"campaign_contracts", "surface_hash", "TEXT NOT NULL DEFAULT ''"},
		{"campaign_contracts", "verifier_rules_sha256", "TEXT NOT NULL DEFAULT ''"},
		{"campaign_submissions", "constituent_parents_json", "TEXT NOT NULL DEFAULT '[]'"},
		{"campaign_submissions", "pruned_source_sha256", "TEXT NOT NULL DEFAULT ''"},
		{"campaign_submissions", "injected_context_json", "TEXT NOT NULL DEFAULT '[]'"},
		{"campaign_submissions", "settled_attribution_at", "TEXT NOT NULL DEFAULT ''"},
		{"campaign_submissions", "exempt_reason", "TEXT NOT NULL DEFAULT ''"},
		{"campaign_submissions", "gpu_lock_wait_ms", "INTEGER NOT NULL DEFAULT 0"},
	}
	cache := make(map[string]map[string]bool)
	for _, sp := range specs {
		cols, ok := cache[sp.table]
		if !ok {
			var err error
			cols, err = tableColumns(ctx, sqlDB, sp.table)
			if err != nil {
				return err
			}
			cache[sp.table] = cols
		}
		if len(cols) == 0 || cols[sp.name] {
			continue
		}
		if _, err := sqlDB.Exec("ALTER TABLE " + sp.table + " ADD COLUMN " + sp.name + " " + sp.ddl + ";"); err != nil {
			return fmt.Errorf("alter %s add %s: %w", sp.table, sp.name, err)
		}
		cols[sp.name] = true
	}
	return nil
}

// CampaignSource mirrors one immutable source snapshot inside campaign_sources,
// enabling single-file offline auditability even when sources/ directory is absent.
type CampaignSource struct {
	CampaignID string `json:"campaign_id"`
	SHA256     string `json:"sha256"`
	Ext        string `json:"ext,omitempty"`
	Role       string `json:"role"`
	Content    string `json:"content"`
	CreatedAt  string `json:"created_at"`
}

// MatchesDigest checks raw bytes before a source is normalized or clipped for reuse.
func (s CampaignSource) MatchesDigest() bool {
	sum := sha256.Sum256([]byte(s.Content))
	return strings.EqualFold(s.SHA256, hex.EncodeToString(sum[:]))
}

// PutCampaignSource idempotently persists a source blob for campaignID.
func (d *DB) PutCampaignSource(ctx context.Context, src CampaignSource) error {
	if d == nil || d.sql == nil {
		return errors.New("store.PutCampaignSource: db is nil")
	}
	if strings.TrimSpace(src.CampaignID) == "" || strings.TrimSpace(src.SHA256) == "" {
		return errors.New("store.PutCampaignSource: campaign_id and sha256 are required")
	}
	role := strings.TrimSpace(src.Role)
	if role == "" {
		role = "candidate"
	}
	ts := src.CreatedAt
	if ts == "" {
		ts = nowUTC()
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO campaign_sources (campaign_id, sha256, ext, role, content, created_at)
			VALUES (?, ?, ?, ?, ?, ?)
			ON CONFLICT(campaign_id, sha256) DO NOTHING`,
			src.CampaignID, src.SHA256, src.Ext, role, src.Content, ts,
		)
		return err
	})
}

// GetCampaignSource retrieves one mirrored source snapshot by (campaignID, sha256).
func (d *DB) GetCampaignSource(ctx context.Context, campaignID, sha256Hex string) (CampaignSource, bool, error) {
	if d == nil || d.sql == nil {
		return CampaignSource{}, false, errors.New("store.GetCampaignSource: db is nil")
	}
	cols, err := tableColumns(ctx, d.sql, "campaign_sources")
	if err != nil || len(cols) == 0 {
		return CampaignSource{}, false, err
	}
	var out CampaignSource
	err = d.sql.QueryRowContext(ctx, `
		SELECT campaign_id, sha256, ext, role, content, created_at
		FROM campaign_sources WHERE campaign_id = ? AND sha256 = ?`,
		campaignID, sha256Hex,
	).Scan(&out.CampaignID, &out.SHA256, &out.Ext, &out.Role, &out.Content, &out.CreatedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return CampaignSource{}, false, nil
	}
	if err != nil {
		return CampaignSource{}, false, err
	}
	return out, true, nil
}

// ListCampaignSources lists all mirrored source snapshots (metadata + content) for campaignID.
func (d *DB) ListCampaignSources(ctx context.Context, campaignID string) ([]CampaignSource, error) {
	if d == nil || d.sql == nil {
		return nil, errors.New("store.ListCampaignSources: db is nil")
	}
	cols, err := tableColumns(ctx, d.sql, "campaign_sources")
	if err != nil || len(cols) == 0 {
		return nil, err
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT campaign_id, sha256, ext, role, content, created_at
		FROM campaign_sources WHERE campaign_id = ? ORDER BY created_at ASC, sha256 ASC`,
		campaignID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []CampaignSource
	for rows.Next() {
		var s CampaignSource
		if err := rows.Scan(&s.CampaignID, &s.SHA256, &s.Ext, &s.Role, &s.Content, &s.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, rows.Err()
}

// WorkspaceEvent records one campaign_restore_parent workspace rollback event.
type WorkspaceEvent struct {
	ID               int64  `json:"id"`
	CampaignID       string `json:"campaign_id"`
	TargetPath       string `json:"target_path"`
	PrevSHA256       string `json:"prev_sha256,omitempty"`
	RestoredParentID string `json:"restored_parent_id"`
	RestoredSHA256   string `json:"restored_sha256"`
	CreatedAt        string `json:"created_at"`
}

// RecordWorkspaceEvent appends a workspace restore event for audit lineage tracking.
func (d *DB) RecordWorkspaceEvent(ctx context.Context, ev WorkspaceEvent) (int64, error) {
	if d == nil || d.sql == nil {
		return 0, errors.New("store.RecordWorkspaceEvent: db is nil")
	}
	if strings.TrimSpace(ev.CampaignID) == "" || strings.TrimSpace(ev.RestoredParentID) == "" {
		return 0, errors.New("store.RecordWorkspaceEvent: campaign_id and restored_parent_id are required")
	}
	ts := ev.CreatedAt
	if ts == "" {
		ts = nowUTC()
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			INSERT INTO campaign_workspace_events (campaign_id, target_path, prev_sha256, restored_parent_id, restored_sha256, created_at)
			VALUES (?, ?, ?, ?, ?, ?)`,
			ev.CampaignID, ev.TargetPath, ev.PrevSHA256, ev.RestoredParentID, ev.RestoredSHA256, ts,
		)
		if err != nil {
			return err
		}
		id, err = res.LastInsertId()
		return err
	})
	return id, err
}

// ListWorkspaceEvents lists workspace restore events for campaignID in chronological order.
func (d *DB) ListWorkspaceEvents(ctx context.Context, campaignID string) ([]WorkspaceEvent, error) {
	if d == nil || d.sql == nil {
		return nil, errors.New("store.ListWorkspaceEvents: db is nil")
	}
	cols, err := tableColumns(ctx, d.sql, "campaign_workspace_events")
	if err != nil || len(cols) == 0 {
		return nil, err
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, campaign_id, target_path, prev_sha256, restored_parent_id, restored_sha256, created_at
		FROM campaign_workspace_events WHERE campaign_id = ? ORDER BY id ASC`,
		campaignID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []WorkspaceEvent
	for rows.Next() {
		var ev WorkspaceEvent
		if err := rows.Scan(&ev.ID, &ev.CampaignID, &ev.TargetPath, &ev.PrevSHA256, &ev.RestoredParentID, &ev.RestoredSHA256, &ev.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, ev)
	}
	return out, rows.Err()
}

// ListSealedManifests returns all pinned sealed_manifests rows for campaignID.
func (d *DB) ListSealedManifests(ctx context.Context, campaignID string) ([]SealedEntry, error) {
	if d == nil || d.sql == nil {
		return nil, errors.New("store.ListSealedManifests: db is nil")
	}
	cols, err := tableColumns(ctx, d.sql, "sealed_manifests")
	if err != nil || len(cols) == 0 {
		return nil, err
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT rel_path, sha256, sealed_at
		FROM sealed_manifests WHERE campaign_id = ? ORDER BY rel_path ASC`,
		campaignID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []SealedEntry
	for rows.Next() {
		var e SealedEntry
		if err := rows.Scan(&e.RelPath, &e.SHA256, &e.SealedAt); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// MarkSubmissionAttributionSettled idempotently stamps settled_attribution_at on a submission,
// returning true only on the first transition from unsettled (”) to settled.
func (d *DB) MarkSubmissionAttributionSettled(ctx context.Context, submissionID string, injectedRefs []string) (bool, error) {
	if d == nil || d.sql == nil || strings.TrimSpace(submissionID) == "" {
		return false, nil
	}
	ts := nowUTC()
	injJSON := "[]"
	if len(injectedRefs) > 0 {
		var sb strings.Builder
		sb.WriteByte('[')
		for i, r := range injectedRefs {
			if i > 0 {
				sb.WriteByte(',')
			}
			sb.WriteString(fmt.Sprintf("%q", r))
		}
		sb.WriteByte(']')
		injJSON = sb.String()
	}
	changed := false
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			UPDATE campaign_submissions
			SET settled_attribution_at = ?,
			    injected_context_json = CASE WHEN injected_context_json = '[]' OR injected_context_json = '' THEN ? ELSE injected_context_json END
			WHERE id = ? AND settled_attribution_at = ''`,
			ts, injJSON, submissionID,
		)
		if err != nil {
			return err
		}
		n, err := res.RowsAffected()
		changed = n == 1
		return err
	})
	return changed, err
}

// SetSubmissionPrunedSource records the SHA-256 of a confirm-pruned candidate source variant.
func (d *DB) SetSubmissionPrunedSource(ctx context.Context, submissionID, prunedSHA string) error {
	if d == nil || d.sql == nil || strings.TrimSpace(submissionID) == "" || strings.TrimSpace(prunedSHA) == "" {
		return nil
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			UPDATE campaign_submissions SET pruned_source_sha256 = ? WHERE id = ?`,
			prunedSHA, submissionID,
		)
		return err
	})
}

// CloseStaleSchedulerJobs transitions any non-terminal ('QUEUED' or 'RUNNING') scheduler_jobs
// rows of campaignID into 'FAILED' when a worker process dies or a campaign closes.
func (d *DB) CloseStaleSchedulerJobs(ctx context.Context, campaignID, reason string) (int64, error) {
	if d == nil || d.sql == nil || strings.TrimSpace(campaignID) == "" {
		return 0, nil
	}
	if strings.TrimSpace(reason) == "" {
		reason = "worker exited before job completion"
	}
	ts := nowUTC()
	var affected int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			UPDATE scheduler_jobs
			SET state = 'FAILED',
			    error_text = CASE WHEN error_text = '' THEN ? ELSE error_text END,
			    updated_at = ?
			WHERE campaign_id = ? AND state IN ('QUEUED', 'RUNNING')`,
			reason, ts, campaignID,
		)
		if err != nil {
			return err
		}
		affected, err = res.RowsAffected()
		return err
	})
	return affected, err
}
