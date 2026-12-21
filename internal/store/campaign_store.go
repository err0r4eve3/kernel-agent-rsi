package store

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
)

// Protocol mirrors a row in protocols (distilled from TPU Agent Suite hc/schema.sql).
type Protocol struct {
	ID                   int64
	Name                 string
	WorkloadKind         string
	PrimaryMetric        string
	Direction            string // "minimize" | "maximize"
	MinReplicates        int
	MinWinPct            float64
	MaxCellRegressionPct *float64
	NoiseFloorPct        float64
	MaxRounds            *int
	MaxBarrenRounds      *int
	TargetImprovementPct *float64
	ExecConfigJSON       string
	CreatedAt            string
}

// ProtocolCell defines one weighted workload cell inside a Protocol.
type ProtocolCell struct {
	ID         int64
	ProtocolID int64
	CellIndex  int
	Label      string
	Weight     float64
	ShapeJSON  string
}

// CreateProtocol atomically inserts a protocol and all of its workload cells.
func (d *DB) CreateProtocol(ctx context.Context, p Protocol, cells []ProtocolCell) (int64, error) {
	if p.Name == "" || p.WorkloadKind == "" || p.PrimaryMetric == "" {
		return 0, errors.New("protocol name, workload_kind, and primary_metric are required")
	}
	if p.Direction != "minimize" && p.Direction != "maximize" {
		return 0, fmt.Errorf("invalid protocol direction %q (want minimize|maximize)", p.Direction)
	}
	if p.MinReplicates < 1 {
		p.MinReplicates = 1
	}
	if p.ExecConfigJSON == "" {
		p.ExecConfigJSON = "{}"
	}
	if p.CreatedAt == "" {
		p.CreatedAt = nowUTC()
	}
	if len(cells) == 0 {
		return 0, errors.New("protocol requires at least one cell")
	}
	var protoID int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			INSERT INTO protocols (
				name, workload_kind, primary_metric, direction, min_replicates,
				min_win_pct, max_cell_regression_pct, noise_floor_pct,
				max_rounds, max_barren_rounds, target_improvement_pct, exec_config_json, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			p.Name, p.WorkloadKind, p.PrimaryMetric, p.Direction, p.MinReplicates,
			p.MinWinPct, p.MaxCellRegressionPct, p.NoiseFloorPct,
			p.MaxRounds, p.MaxBarrenRounds, p.TargetImprovementPct, p.ExecConfigJSON, p.CreatedAt,
		)
		if err != nil {
			return err
		}
		protoID, err = res.LastInsertId()
		if err != nil {
			return err
		}
		for i, c := range cells {
			idx := c.CellIndex
			if idx == 0 && i > 0 {
				idx = i
			}
			sj := c.ShapeJSON
			if sj == "" {
				sj = "{}"
			}
			lbl := c.Label
			if lbl == "" {
				lbl = fmt.Sprintf("cell-%d", idx)
			}
			if _, err := conn.ExecContext(ctx, `
				INSERT INTO protocol_cells (protocol_id, cell_index, label, weight, shape_json)
				VALUES (?, ?, ?, ?, ?)`,
				protoID, idx, lbl, c.Weight, sj,
			); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return 0, err
	}
	return protoID, nil
}

// GetProtocol loads a protocol and its ordered workload cells.
func (d *DB) GetProtocol(ctx context.Context, id int64) (Protocol, []ProtocolCell, error) {
	var p Protocol
	err := d.sql.QueryRowContext(ctx, `
		SELECT id, name, workload_kind, primary_metric, direction, min_replicates,
		       min_win_pct, max_cell_regression_pct, noise_floor_pct,
		       max_rounds, max_barren_rounds, target_improvement_pct, exec_config_json, created_at
		FROM protocols WHERE id = ?`, id,
	).Scan(
		&p.ID, &p.Name, &p.WorkloadKind, &p.PrimaryMetric, &p.Direction, &p.MinReplicates,
		&p.MinWinPct, &p.MaxCellRegressionPct, &p.NoiseFloorPct,
		&p.MaxRounds, &p.MaxBarrenRounds, &p.TargetImprovementPct, &p.ExecConfigJSON, &p.CreatedAt,
	)
	if err != nil {
		return Protocol{}, nil, err
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, protocol_id, cell_index, label, weight, shape_json
		FROM protocol_cells WHERE protocol_id = ? ORDER BY cell_index ASC`, id,
	)
	if err != nil {
		return Protocol{}, nil, err
	}
	defer rows.Close()
	var cells []ProtocolCell
	for rows.Next() {
		var c ProtocolCell
		if err := rows.Scan(&c.ID, &c.ProtocolID, &c.CellIndex, &c.Label, &c.Weight, &c.ShapeJSON); err != nil {
			return Protocol{}, nil, err
		}
		cells = append(cells, c)
	}
	return p, cells, rows.Err()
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
func (d *DB) UpdateCampaignProgress(ctx context.Context, id string, championNodeID *string, barrenRounds int, state string, closeReason *string) error {
	var closedAt *string
	if state == "closed" {
		ts := nowUTC()
		closedAt = &ts
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			UPDATE campaigns
			SET champion_node_id = COALESCE(?, champion_node_id),
			    barren_rounds = ?,
			    state = ?,
			    close_reason = ?,
			    closed_at = COALESCE(?, closed_at)
			WHERE id = ?`,
			championNodeID, barrenRounds, state, closeReason, closedAt, id,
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

// Round mirrors a row in rounds.
type Round struct {
	ID             int64
	CampaignID     string
	RoundNumber    int
	ChampionNodeID *string
	State          string
	Summary        string
	CreatedAt      string
	ClosedAt       *string
}

// OpenRound opens the next sequential round for campaignID, rejecting concurrent open rounds.
func (d *DB) OpenRound(ctx context.Context, campaignID, championNodeID string) (Round, error) {
	var out Round
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		var openCount int
		if err := conn.QueryRowContext(ctx, `SELECT COUNT(*) FROM rounds WHERE campaign_id = ? AND state = 'open'`, campaignID).Scan(&openCount); err != nil {
			return err
		}
		if openCount > 0 {
			return fmt.Errorf("campaign %q already has an open round", campaignID)
		}
		var maxNum int
		if err := conn.QueryRowContext(ctx, `SELECT COALESCE(MAX(round_number), 0) FROM rounds WHERE campaign_id = ?`, campaignID).Scan(&maxNum); err != nil {
			return err
		}
		nextNum := maxNum + 1
		ts := nowUTC()
		var champ *string
		if championNodeID != "" {
			champ = &championNodeID
		}
		res, err := conn.ExecContext(ctx, `
			INSERT INTO rounds (campaign_id, round_number, champion_node_id, state, summary, created_at)
			VALUES (?, ?, ?, 'open', '', ?)`,
			campaignID, nextNum, champ, ts,
		)
		if err != nil {
			return err
		}
		rid, err := res.LastInsertId()
		if err != nil {
			return err
		}
		out = Round{
			ID:             rid,
			CampaignID:     campaignID,
			RoundNumber:    nextNum,
			ChampionNodeID: champ,
			State:          "open",
			CreatedAt:      ts,
		}
		return nil
	})
	return out, err
}

// GetOpenRound returns the currently open round for campaignID, or (Round{}, false, nil).
func (d *DB) GetOpenRound(ctx context.Context, campaignID string) (Round, bool, error) {
	var r Round
	err := d.sql.QueryRowContext(ctx, `
		SELECT id, campaign_id, round_number, champion_node_id, state, summary, created_at, closed_at
		FROM rounds WHERE campaign_id = ? AND state = 'open' ORDER BY round_number DESC LIMIT 1`, campaignID,
	).Scan(&r.ID, &r.CampaignID, &r.RoundNumber, &r.ChampionNodeID, &r.State, &r.Summary, &r.CreatedAt, &r.ClosedAt)
	if errors.Is(err, sql.ErrNoRows) {
		return Round{}, false, nil
	}
	if err != nil {
		return Round{}, false, err
	}
	return r, true, nil
}

// CloseRound marks a round closed with a summary note.
func (d *DB) CloseRound(ctx context.Context, roundID int64, summary string) error {
	ts := nowUTC()
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			UPDATE rounds SET state = 'closed', summary = ?, closed_at = ? WHERE id = ?`,
			summary, ts, roundID,
		)
		if err != nil {
			return err
		}
		n, _ := res.RowsAffected()
		if n == 0 {
			return fmt.Errorf("round %d not found", roundID)
		}
		return nil
	})
}

// Hypothesis mirrors a row in hypotheses.
type Hypothesis struct {
	ID               int64
	CampaignID       string
	RoundID          *int64
	Family           string
	TargetScope      string
	Claim            string
	State            string
	RefutationReason *string
	CreatedAt        string
}

func (d *DB) AddHypothesis(ctx context.Context, h Hypothesis) (int64, error) {
	if h.CampaignID == "" || h.Family == "" || h.Claim == "" {
		return 0, errors.New("campaign_id, family, and claim are required")
	}
	if h.State == "" {
		h.State = "open"
	}
	if h.CreatedAt == "" {
		h.CreatedAt = nowUTC()
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			INSERT INTO hypotheses (campaign_id, round_id, family, target_scope, claim, state, refutation_reason, created_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
			h.CampaignID, h.RoundID, h.Family, h.TargetScope, h.Claim, h.State, h.RefutationReason, h.CreatedAt,
		)
		if err != nil {
			return err
		}
		id, err = res.LastInsertId()
		return err
	})
	return id, err
}

func (d *DB) UpdateHypothesisState(ctx context.Context, id int64, state string, refutationReason *string) error {
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			UPDATE hypotheses SET state = ?, refutation_reason = ? WHERE id = ?`,
			state, refutationReason, id,
		)
		return err
	})
}

func (d *DB) ListHypotheses(ctx context.Context, campaignID string) ([]Hypothesis, error) {
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, campaign_id, round_id, family, target_scope, claim, state, refutation_reason, created_at
		FROM hypotheses WHERE campaign_id = ? ORDER BY id ASC`, campaignID,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Hypothesis
	for rows.Next() {
		var h Hypothesis
		if err := rows.Scan(&h.ID, &h.CampaignID, &h.RoundID, &h.Family, &h.TargetScope, &h.Claim, &h.State, &h.RefutationReason, &h.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, h)
	}
	return out, rows.Err()
}

// Candidate mirrors a row in candidates.
type Candidate struct {
	ID           string
	CampaignID   string
	RoundID      *int64
	HypothesisID *int64
	ParentID     *string
	PatchSHA     string
	ArtifactDir  string
	State        string
	CreatedAt    string
}

func (d *DB) InsertCandidate(ctx context.Context, c Candidate) error {
	if c.ID == "" || c.CampaignID == "" {
		return errors.New("candidate id and campaign_id are required")
	}
	if c.State == "" {
		c.State = "proposed"
	}
	if c.CreatedAt == "" {
		c.CreatedAt = nowUTC()
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO candidates (id, campaign_id, round_id, hypothesis_id, parent_id, patch_sha, artifact_dir, state, created_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			c.ID, c.CampaignID, c.RoundID, c.HypothesisID, c.ParentID, c.PatchSHA, c.ArtifactDir, c.State, c.CreatedAt,
		)
		return err
	})
}

// Measurement mirrors a row in measurements.
type Measurement struct {
	ID           int64
	CampaignID   string
	SubjectID    string
	ProtocolID   *int64
	IsE2E        bool
	TrialID      string
	MetricsJSON  string
	ArtifactPath string
	CreatedAt    string
}

func (d *DB) InsertMeasurement(ctx context.Context, m Measurement) (int64, error) {
	if m.MetricsJSON == "" {
		m.MetricsJSON = "{}"
	}
	if m.CreatedAt == "" {
		m.CreatedAt = nowUTC()
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			INSERT INTO measurements (campaign_id, subject_id, protocol_id, is_e2e, trial_id, metrics_json, artifact_path, created_at)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
			m.CampaignID, m.SubjectID, m.ProtocolID, boolToInt(m.IsE2E), m.TrialID, m.MetricsJSON, m.ArtifactPath, m.CreatedAt,
		)
		if err != nil {
			return err
		}
		id, err = res.LastInsertId()
		return err
	})
	return id, err
}

func (d *DB) GetMeasurement(ctx context.Context, id int64) (Measurement, error) {
	var m Measurement
	var e2e int
	err := d.sql.QueryRowContext(ctx, `
		SELECT id, campaign_id, subject_id, protocol_id, is_e2e, trial_id, metrics_json, artifact_path, created_at
		FROM measurements WHERE id = ?`, id,
	).Scan(&m.ID, &m.CampaignID, &m.SubjectID, &m.ProtocolID, &e2e, &m.TrialID, &m.MetricsJSON, &m.ArtifactPath, &m.CreatedAt)
	m.IsE2E = e2e != 0
	return m, err
}

// Decision mirrors a row in decisions.
type Decision struct {
	ID                     int64
	CampaignID             string
	IsE2E                  bool
	SubjectMeasurementID   int64
	ReferenceMeasurementID int64
	Verdict                string
	WeightedDeltaPct       *float64
	WorstCellDeltaPct      *float64
	Reason                 string
	CreatedAt              string
}

func (d *DB) InsertDecision(ctx context.Context, dec Decision) (int64, error) {
	if dec.CreatedAt == "" {
		dec.CreatedAt = nowUTC()
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			INSERT INTO decisions (
				campaign_id, is_e2e, subject_measurement_id, reference_measurement_id,
				verdict, weighted_delta_pct, worst_cell_delta_pct, reason, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			dec.CampaignID, boolToInt(dec.IsE2E), dec.SubjectMeasurementID, dec.ReferenceMeasurementID,
			dec.Verdict, dec.WeightedDeltaPct, dec.WorstCellDeltaPct, dec.Reason, dec.CreatedAt,
		)
		if err != nil {
			return err
		}
		id, err = res.LastInsertId()
		return err
	})
	return id, err
}

// Review mirrors a row in reviews (from critical review of claim or stop).
type Review struct {
	ID                int64
	CampaignID        string
	Kind              string // "claim" | "stop"
	TargetID          string
	Reviewer          string
	Verdict           string
	Passed            bool
	FindingsJSON      string
	ContinuationsJSON string
	ReportPath        string
	CreatedAt         string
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
		id, err = res.LastInsertId()
		return err
	})
	return id, err
}

func (d *DB) ListReviews(ctx context.Context, campaignID string) ([]Review, error) {
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, campaign_id, kind, target_id, reviewer, verdict, passed,
		       findings_json, continuations_json, report_path, created_at
		FROM reviews WHERE campaign_id = ? ORDER BY id ASC`, campaignID,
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

// TaskRecord mirrors a row in tasks (distilled from Google AX Task lifecycle).
type TaskRecord struct {
	ID             string
	SessionID      string
	CampaignID     string
	WorkspaceJSON  string
	ModelJSON      string
	GatewayName    string
	FromNodeID     string
	State          string
	CheckpointJSON string
	CreatedAt      string
	UpdatedAt      string
}

func (d *DB) UpsertTask(ctx context.Context, t TaskRecord) error {
	if t.ID == "" || t.SessionID == "" {
		return errors.New("task id and session_id are required")
	}
	if t.WorkspaceJSON == "" {
		t.WorkspaceJSON = "{}"
	}
	if t.ModelJSON == "" {
		t.ModelJSON = "{}"
	}
	if t.CheckpointJSON == "" {
		t.CheckpointJSON = "{}"
	}
	if t.State == "" {
		t.State = "suspended"
	}
	ts := nowUTC()
	if t.CreatedAt == "" {
		t.CreatedAt = ts
	}
	t.UpdatedAt = ts
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO tasks (
				id, session_id, campaign_id, workspace_json, model_json,
				gateway_name, from_node_id, state, checkpoint_json, created_at, updated_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(id) DO UPDATE SET
				state = excluded.state,
				checkpoint_json = excluded.checkpoint_json,
				updated_at = excluded.updated_at`,
			t.ID, t.SessionID, t.CampaignID, t.WorkspaceJSON, t.ModelJSON,
			t.GatewayName, t.FromNodeID, t.State, t.CheckpointJSON, t.CreatedAt, t.UpdatedAt,
		)
		return err
	})
}

func (d *DB) GetTask(ctx context.Context, id string) (TaskRecord, error) {
	var t TaskRecord
	err := d.sql.QueryRowContext(ctx, `
		SELECT id, session_id, campaign_id, workspace_json, model_json,
		       gateway_name, from_node_id, state, checkpoint_json, created_at, updated_at
		FROM tasks WHERE id = ?`, id,
	).Scan(
		&t.ID, &t.SessionID, &t.CampaignID, &t.WorkspaceJSON, &t.ModelJSON,
		&t.GatewayName, &t.FromNodeID, &t.State, &t.CheckpointJSON, &t.CreatedAt, &t.UpdatedAt,
	)
	return t, err
}

func (d *DB) ListTasksBySession(ctx context.Context, sessionID string) ([]TaskRecord, error) {
	query := `
		SELECT id, session_id, campaign_id, workspace_json, model_json,
		       gateway_name, from_node_id, state, checkpoint_json, created_at, updated_at
		FROM tasks`
	var args []any
	if sessionID != "" {
		query += " WHERE session_id = ?"
		args = append(args, sessionID)
	}
	query += " ORDER BY created_at ASC"
	rows, err := d.sql.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []TaskRecord
	for rows.Next() {
		var t TaskRecord
		if err := rows.Scan(
			&t.ID, &t.SessionID, &t.CampaignID, &t.WorkspaceJSON, &t.ModelJSON,
			&t.GatewayName, &t.FromNodeID, &t.State, &t.CheckpointJSON, &t.CreatedAt, &t.UpdatedAt,
		); err != nil {
			return nil, err
		}
		out = append(out, t)
	}
	return out, rows.Err()
}
