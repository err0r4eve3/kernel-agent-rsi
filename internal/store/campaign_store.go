package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strings"
)

// Protocol defines multi-cell comparison parameters for critical claim reviews.
type Protocol struct {
	Direction            string // "minimize" | "maximize"
	MinReplicates        int
	MinWinPct            float64
	MaxCellRegressionPct *float64
	NoiseFloorPct        float64
}

// ProtocolCell defines one weighted workload cell inside a Protocol.
type ProtocolCell struct {
	CellIndex int
	Label     string
	Weight    float64
}

// GetCampaign fetches a single campaign row by id.
func (d *DB) GetCampaign(ctx context.Context, id string) (Campaign, error) {
	var c Campaign
	err := d.sql.QueryRowContext(ctx, `
		SELECT id, name, protocol_id, champion_node_id, state, close_reason,
		       barren_rounds, metadata_json, created_at, closed_at
		FROM campaigns WHERE id = ?`, id,
	).Scan(
		&c.ID, &c.Name, &c.ProtocolID, &c.ChampionNodeID, &c.State, &c.CloseReason,
		&c.BarrenRounds, &c.MetadataJSON, &c.CreatedAt, &c.ClosedAt,
	)
	return c, err
}

// UpdateCampaignProgress updates champion, barren streak, and state (setting closed_at when closed).
// An optional closedAtOverride freezes the persisted closed_at timestamp to match a sealed report.json.
func (d *DB) UpdateCampaignProgress(ctx context.Context, id string, championNodeID *string, barrenRounds int, state string, closeReason *string, closedAtOverride ...string) error {
	var closedAt *string
	if state == "closed" {
		ts := ""
		if len(closedAtOverride) > 0 {
			ts = strings.TrimSpace(closedAtOverride[0])
		}
		if ts == "" {
			ts = nowUTC()
		}
		closedAt = &ts
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			UPDATE campaigns
			SET champion_node_id = CASE WHEN ? = 'closed' THEN ? ELSE COALESCE(?, champion_node_id) END,
			    barren_rounds = ?,
			    state = ?,
			    close_reason = ?,
			    closed_at = COALESCE(?, closed_at)
			WHERE id = ?`,
			state, championNodeID, championNodeID, barrenRounds, state, closeReason, closedAt, id,
		)
		if err != nil {
			return err
		}
		n, _ := res.RowsAffected()
		if n == 0 {
			return fmt.Errorf("campaign %q not found", id)
		}
		return nil
	})
}

// Review mirrors a row in reviews (from critical review of claim or stop).
type Review struct {
	ID                int64  `json:"ID"`
	CampaignID        string `json:"CampaignID"`
	Kind              string `json:"Kind"` // "claim" | "stop"
	TargetID          string `json:"TargetID"`
	Reviewer          string `json:"Reviewer"`
	Verdict           string `json:"Verdict"`
	Passed            bool   `json:"Passed"`
	FindingsJSON      string `json:"FindingsJSON"`
	ContinuationsJSON string `json:"ContinuationsJSON"`
	ReportPath        string `json:"ReportPath"`
	CreatedAt         string `json:"CreatedAt"`
}

func (d *DB) InsertReview(ctx context.Context, r Review) (int64, error) {
	if r.Reviewer == "" {
		r.Reviewer = "critical-review"
	}
	if r.FindingsJSON == "" {
		r.FindingsJSON = "[]"
	}
	if r.ContinuationsJSON == "" {
		r.ContinuationsJSON = "[]"
	}
	if r.CreatedAt == "" {
		r.CreatedAt = nowUTC()
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			INSERT INTO reviews (
				campaign_id, kind, target_id, reviewer, verdict, passed,
				findings_json, continuations_json, report_path, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			r.CampaignID, r.Kind, r.TargetID, r.Reviewer, r.Verdict, boolToInt(r.Passed),
			r.FindingsJSON, r.ContinuationsJSON, r.ReportPath, r.CreatedAt,
		)
		if err != nil {
			return err
		}
		if id, err = res.LastInsertId(); err != nil {
			return err
		}
		if r.Kind == "claim" && r.Reviewer == ReviewerCloseGate && !r.Confirms(r.TargetID) {
			return revokeRejectedCampaign(ctx, conn, r.CampaignID)
		}
		return nil
	})
	return id, err
}

func (d *DB) ListReviews(ctx context.Context, campaignID string) ([]Review, error) {
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, campaign_id, kind, target_id, reviewer, verdict, passed,
		       findings_json, continuations_json, report_path, created_at
		FROM reviews WHERE (? = '' OR campaign_id = ?) ORDER BY id ASC`, campaignID, campaignID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Review
	for rows.Next() {
		var r Review
		var passed int
		if err := rows.Scan(
			&r.ID, &r.CampaignID, &r.Kind, &r.TargetID, &r.Reviewer, &r.Verdict, &passed,
			&r.FindingsJSON, &r.ContinuationsJSON, &r.ReportPath, &r.CreatedAt,
		); err != nil {
			return nil, err
		}
		r.Passed = passed != 0
		out = append(out, r)
	}
	return out, rows.Err()
}

// ReviewerCloseGate marks the claim review that closing a campaign writes. Reviews from "review claim" use the
// default reviewer and do not change what a campaign reports.
const ReviewerCloseGate = "close-gate"

// RejectedClaim returns the last close-gate review of a champion when that review did not support its claim.
// An empty championID means the champion of that last review.
func (d *DB) RejectedClaim(ctx context.Context, campaignID, championID string) (*Review, error) {
	r, err := d.LatestCloseGateClaim(ctx, campaignID, championID)
	if err != nil || r == nil || r.Confirms(r.TargetID) {
		return nil, err
	}
	return r, nil
}

// Confirms requires a consistent verdict from the closing reviewer for this exact target.
func (r *Review) Confirms(target string) bool {
	return r != nil && r.Kind == "claim" && r.Reviewer == ReviewerCloseGate && target != "" &&
		r.TargetID == target && r.Passed && r.Verdict == "CONFIRMED"
}

// LatestCloseGateClaim returns the latest closing decision. A target filter is only
// for historical lookups. Current decisions must not fall back to older champions.
func (d *DB) LatestCloseGateClaim(ctx context.Context, campaignID, championID string) (*Review, error) {
	return latestCloseGateClaim(ctx, d.sql, campaignID, championID)
}

func latestCloseGateClaim(ctx context.Context, q rowQuerier, campaignID, championID string) (*Review, error) {
	var r Review
	err := q.QueryRowContext(ctx, `SELECT id, campaign_id, kind, target_id, reviewer, verdict, passed,
 findings_json, continuations_json, report_path, created_at FROM reviews
 WHERE campaign_id=? AND kind='claim' AND reviewer=? AND (?='' OR target_id=?)
 ORDER BY id DESC LIMIT 1`, campaignID, ReviewerCloseGate, championID, championID).Scan(
		&r.ID, &r.CampaignID, &r.Kind, &r.TargetID, &r.Reviewer, &r.Verdict, &r.Passed,
		&r.FindingsJSON, &r.ContinuationsJSON, &r.ReportPath, &r.CreatedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return &r, nil
}

// HarnessVersion mirrors a row in harness_versions.
type HarnessVersion struct {
	ID          string
	ParentID    string
	SurfaceHash string
	DiffJSON    string
	Adopted     bool
	Notes       string
	CreatedAt   string
}

func (d *DB) SaveHarnessVersion(ctx context.Context, hv HarnessVersion) error {
	if hv.ID == "" || hv.SurfaceHash == "" {
		return errors.New("harness version id and surface_hash are required")
	}
	if hv.DiffJSON == "" {
		hv.DiffJSON = "{}"
	}
	if hv.CreatedAt == "" {
		hv.CreatedAt = nowUTC()
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO harness_versions (id, parent_id, surface_hash, diff_json, adopted, notes, created_at)
			VALUES (?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(id) DO UPDATE SET
				parent_id = excluded.parent_id,
				surface_hash = excluded.surface_hash,
				diff_json = excluded.diff_json,
				adopted = excluded.adopted,
				notes = excluded.notes`,
			hv.ID, hv.ParentID, hv.SurfaceHash, hv.DiffJSON, boolToInt(hv.Adopted), hv.Notes, hv.CreatedAt,
		)
		return err
	})
}

func (d *DB) GetHarnessVersion(ctx context.Context, id string) (HarnessVersion, error) {
	var hv HarnessVersion
	var adopted int
	err := d.sql.QueryRowContext(ctx, `
		SELECT id, parent_id, surface_hash, diff_json, adopted, notes, created_at
		FROM harness_versions WHERE id = ?`, id,
	).Scan(&hv.ID, &hv.ParentID, &hv.SurfaceHash, &hv.DiffJSON, &adopted, &hv.Notes, &hv.CreatedAt)
	hv.Adopted = adopted != 0
	return hv, err
}

func (d *DB) ListHarnessVersions(ctx context.Context) ([]HarnessVersion, error) {
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, parent_id, surface_hash, diff_json, adopted, notes, created_at
		FROM harness_versions ORDER BY created_at ASC`,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []HarnessVersion
	for rows.Next() {
		var hv HarnessVersion
		var adopted int
		if err := rows.Scan(&hv.ID, &hv.ParentID, &hv.SurfaceHash, &hv.DiffJSON, &adopted, &hv.Notes, &hv.CreatedAt); err != nil {
			return nil, err
		}
		hv.Adopted = adopted != 0
		out = append(out, hv)
	}
	return out, rows.Err()
}
