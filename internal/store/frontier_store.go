package store

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// SlowFastPair stores one verified (slow -> fast) kernel slice contrast
// distilled from AccelOpt (MLSys 2026) Optimization Memory with v4 anti-poisoning
// dual-gate metadata and Q1 (feasibility) / Q2 (latency gain) Monte Carlo values.
type SlowFastPair struct {
	ID                int64
	CampaignID        string
	BottleneckTag     string // resource that limits the kernel, from memory.InferBottleneckTag
	Family            string // mechanism family of the change; a query by bottleneck also matches it
	ArchTag           string
	BeforeSlice       string
	AfterSlice        string
	DiffHunk          string
	SOLDelta          float64
	SpeedupPct        float64
	Verified          bool
	WaveWidth         int
	LibEffPct         float64
	RooflineRho       float64
	MonotoneAllShapes bool
	AnomalyAudit      bool // Set when >10x anomaly speedup audit triggered; blocks admission.
	Q1Feasibility     float64
	Q2LatencyGain     float64
	ConsecutiveFails  int
	Active            bool
	CreatedAt         string
}

// SlowFastQuery configures ranked retrieval with hardware/wave-width veto, holdout/ratchet isolation, and Q1/Q2 mode.
type SlowFastQuery struct {
	CampaignID         string
	BottleneckTag      string
	ArchTag            string
	WaveWidth          int
	StrictHardwareVeto bool
	Mode               string // "q1" (compile/fix feasibility) | "q2" (latency gain, default)
	Limit              int
	HoldoutTask        string          // exclude pairs from campaigns optimizing the same canonical task
	ExcludedIDs        map[string]bool // optional ratchet-evicted IDs ("pair:<id>" or bare "<id>")
}

// ExperienceEdge records one (bottleneck -> strategy -> outcome) edge
// distilled from KOPE Experience Graph Memory.
type ExperienceEdge struct {
	ID             int64   `json:"ID"`
	CampaignID     string  `json:"CampaignID"`
	BottleneckTag  string  `json:"BottleneckTag"`
	Strategy       string  `json:"Strategy"`
	Outcome        string  `json:"Outcome"` // gain | neutral | loss | fail
	FailClass      string  `json:"FailClass"`
	SOLDelta       float64 `json:"SOLDelta"`
	EvidenceNodeID string  `json:"EvidenceNodeID"`
	CreatedAt      string  `json:"CreatedAt"`
	Hypothesis     string  `json:"Hypothesis,omitempty"` // of the submission behind EvidenceNodeID; read only
}

func normalizeContentHash(content string) string {
	norm := strings.Join(strings.Fields(strings.ToLower(strings.TrimSpace(content))), " ")
	sum := sha256.Sum256([]byte(norm))
	return hex.EncodeToString(sum[:12])
}

func insertSlowFastPair(ctx context.Context, conn *sql.Conn, p SlowFastPair) (int64, error) {
	if strings.TrimSpace(p.CampaignID) == "" || strings.TrimSpace(p.BottleneckTag) == "" {
		return 0, errors.New("campaign_id and bottleneck_tag are required")
	}
	if p.CreatedAt == "" {
		p.CreatedAt = nowUTC()
	}
	q1 := p.Q1Feasibility
	if q1 == 0 {
		q1 = 0.5
	}
	q2 := p.Q2LatencyGain
	if q2 == 0 {
		q2 = 0.5
	}
	if p.WaveWidth == 0 {
		p.WaveWidth = verify.ClassifyArch(p.ArchTag).WaveWidth
	}
	res, err := conn.ExecContext(ctx, `
		INSERT INTO slow_fast_pairs (
			campaign_id, bottleneck_tag, family, arch_tag, before_slice, after_slice,
			diff_hunk, sol_delta, speedup_pct, verified,
			wave_width, lib_eff_pct, roofline_rho, monotone_all_shapes,
			q1_feasibility, q2_latency_gain, consecutive_fails, active, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		p.CampaignID, p.BottleneckTag, p.Family, p.ArchTag, p.BeforeSlice, p.AfterSlice,
		p.DiffHunk, p.SOLDelta, p.SpeedupPct, boolToInt(p.Verified),
		p.WaveWidth, p.LibEffPct, p.RooflineRho, boolToInt(p.MonotoneAllShapes),
		q1, q2, p.ConsecutiveFails, boolToInt(p.ConsecutiveFails < 3), p.CreatedAt,
	)
	if err != nil {
		return 0, err
	}
	return res.LastInsertId()
}

// pairRefusal applies the v4 anti-poisoning gates and returns why p must stay out, or "":
//   - must be verified
//   - must not be flagged by >10x anomaly speedup audit
//   - must be monotone across all shapes
//   - when lib_eff_pct or roofline_rho is provided (>0), requires E_lib >= 105% and rho >= 0.40
func pairRefusal(p SlowFastPair) string {
	switch {
	case !p.Verified:
		return "unverified candidate rejected"
	case p.AnomalyAudit:
		return "blocked by >10x anomaly speedup audit"
	case !p.MonotoneAllShapes:
		return "not monotone across all shapes"
	case p.LibEffPct < 0 || p.RooflineRho < 0:
		return fmt.Sprintf("negative anti-poisoning metric rejected (lib_eff_pct=%.1f%% roofline_rho=%.2f)", p.LibEffPct, p.RooflineRho)
	case p.LibEffPct == 0 && p.RooflineRho == 0:
		return ""
	case p.LibEffPct < 105.0:
		return fmt.Sprintf("lib_eff_pct %.1f%% < 105.0%%", p.LibEffPct)
	case p.RooflineRho < 0.40:
		return fmt.Sprintf("roofline_rho %.2f < 0.40", p.RooflineRho)
	}
	return ""
}

// QuerySlowFastPairs retrieves top active verified slow-fast contrast pairs ranked by Q2 / SOL gain.
func (d *DB) QuerySlowFastPairs(ctx context.Context, campaignID, bottleneckTag, archTag string, limit int) ([]SlowFastPair, error) {
	return d.QuerySlowFastPairsRanked(ctx, SlowFastQuery{
		CampaignID:    campaignID,
		BottleneckTag: bottleneckTag,
		ArchTag:       archTag,
		Mode:          "q2",
		Limit:         limit,
	})
}

// QuerySlowFastPairsRanked retrieves active slow-fast pairs with optional strict
// arch/wave-width veto and Q1 (feasibility) vs Q2 (latency gain) ranking. Hardware is compared by
// verify.SameArch, because ledgers hold several names of one chip, and a row without a wave width takes
// the one of its chip.
func (d *DB) QuerySlowFastPairsRanked(ctx context.Context, qReq SlowFastQuery) ([]SlowFastPair, error) {
	limit := qReq.Limit
	if limit <= 0 {
		limit = 4
	}
	conds := []string{"active = 1"}
	var args []any
	if qReq.CampaignID != "" {
		conds = append(conds, "campaign_id = ?")
		args = append(args, qReq.CampaignID)
	}
	cols, err := tableColumns(ctx, d.sql, "slow_fast_pairs")
	if err != nil {
		return nil, err
	}
	familyCol := "family"
	if !cols["family"] { // a ledger older than schema 14 that is open read-only
		familyCol = "''"
	}
	if qReq.BottleneckTag != "" {
		conds = append(conds, "(bottleneck_tag = ? OR "+familyCol+" = ?)")
		args = append(args, qReq.BottleneckTag, qReq.BottleneckTag)
	}
	orderBy := "verified DESC, q2_latency_gain DESC, sol_delta DESC, speedup_pct DESC, id DESC"
	if strings.EqualFold(strings.TrimSpace(qReq.Mode), "q1") {
		orderBy = "verified DESC, q1_feasibility DESC, id DESC"
	}
	q := `SELECT id, campaign_id, bottleneck_tag, ` + familyCol + `, arch_tag, before_slice, after_slice,
	             diff_hunk, sol_delta, speedup_pct, verified,
	             wave_width, lib_eff_pct, roofline_rho, monotone_all_shapes,
	             q1_feasibility, q2_latency_gain, consecutive_fails, active, created_at
	      FROM slow_fast_pairs WHERE ` + strings.Join(conds, " AND ") + ` ORDER BY ` + orderBy

	heldOut, err := d.HeldOutCampaigns(ctx, qReq.HoldoutTask)
	if err != nil {
		return nil, err
	}
	rows, err := d.sql.QueryContext(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []SlowFastPair
	for len(out) < limit && rows.Next() {
		var p SlowFastPair
		var ver, mono, act int
		if err := rows.Scan(
			&p.ID, &p.CampaignID, &p.BottleneckTag, &p.Family, &p.ArchTag, &p.BeforeSlice, &p.AfterSlice,
			&p.DiffHunk, &p.SOLDelta, &p.SpeedupPct, &ver,
			&p.WaveWidth, &p.LibEffPct, &p.RooflineRho, &mono,
			&p.Q1Feasibility, &p.Q2LatencyGain, &p.ConsecutiveFails, &act, &p.CreatedAt,
		); err != nil {
			return nil, err
		}
		if p.WaveWidth == 0 {
			p.WaveWidth = verify.ClassifyArch(p.ArchTag).WaveWidth
		}
		if !hardwareMatches(p, qReq) {
			continue
		}
		if heldOut[p.CampaignID] || isPairExcluded(p.ID, qReq.ExcludedIDs) {
			continue
		}
		p.Verified = ver != 0
		p.MonotoneAllShapes = mono != 0
		p.Active = act != 0
		out = append(out, p)
	}
	return out, rows.Err()
}

func isPairExcluded(id int64, excluded map[string]bool) bool {
	if len(excluded) == 0 {
		return false
	}
	idStr := fmt.Sprintf("%d", id)
	return excluded["pair:"+idStr] || excluded[idStr]
}

// hardwareMatches applies the arch and wave-width veto. Without the strict veto, a row that does not name
// its hardware passes.
func hardwareMatches(p SlowFastPair, q SlowFastQuery) bool {
	if q.ArchTag != "" && !verify.SameArch(p.ArchTag, q.ArchTag) && (q.StrictHardwareVeto || p.ArchTag != "") {
		return false
	}
	return q.WaveWidth <= 0 || p.WaveWidth == q.WaveWidth || p.WaveWidth == 0 && !q.StrictHardwareVeto
}

// recordPairOutcome updates Q1/Q2 Monte Carlo values for a retrieved pair and deactivates it after 3
// consecutive failures.
func recordPairOutcome(ctx context.Context, conn *sql.Conn, pairID int64, compiledOK, gained bool) error {
	const alpha = 0.3
	t1 := 0.0
	if compiledOK {
		t1 = 1.0
	}
	t2 := 0.0
	if gained {
		t2 = 1.0
	}
	var q1, q2 float64
	var fails, active int
	err := conn.QueryRowContext(ctx,
		`SELECT q1_feasibility, q2_latency_gain, consecutive_fails, active FROM slow_fast_pairs WHERE id = ?`,
		pairID,
	).Scan(&q1, &q2, &fails, &active)
	if errors.Is(err, sql.ErrNoRows) {
		return nil
	}
	if err != nil {
		return err
	}
	q1 = (1.0-alpha)*q1 + alpha*t1
	q2 = (1.0-alpha)*q2 + alpha*t2
	if compiledOK && gained {
		fails = 0
	} else {
		fails++
		if fails >= 3 {
			active = 0
		}
	}
	_, err = conn.ExecContext(ctx,
		`UPDATE slow_fast_pairs SET q1_feasibility = ?, q2_latency_gain = ?, consecutive_fails = ?, active = ? WHERE id = ?`,
		q1, q2, fails, active, pairID,
	)
	return err
}

// AddExperienceEdge appends an edge about a loss or a failure. A gain goes through PromoteGain.
func (d *DB) AddExperienceEdge(ctx context.Context, e ExperienceEdge) (int64, error) {
	if strings.EqualFold(strings.TrimSpace(e.Outcome), "gain") {
		return 0, errors.New("a gain edge needs evidence that can be withdrawn: use PromoteGain")
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) (err error) {
		id, err = insertExperienceEdge(ctx, conn, e)
		return err
	})
	return id, err
}

func insertExperienceEdge(ctx context.Context, conn *sql.Conn, e ExperienceEdge) (int64, error) {
	if strings.TrimSpace(e.CampaignID) == "" || strings.TrimSpace(e.BottleneckTag) == "" || strings.TrimSpace(e.Strategy) == "" {
		return 0, errors.New("campaign_id, bottleneck_tag, and strategy are required")
	}
	if e.CreatedAt == "" {
		e.CreatedAt = nowUTC()
	}
	res, err := conn.ExecContext(ctx, `
		INSERT INTO experience_edges (
			campaign_id, bottleneck_tag, strategy, outcome, fail_class,
			sol_delta, evidence_node_id, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
		e.CampaignID, e.BottleneckTag, e.Strategy, e.Outcome, e.FailClass,
		e.SOLDelta, e.EvidenceNodeID, e.CreatedAt,
	)
	if err != nil {
		return 0, err
	}
	return res.LastInsertId()
}

// QueryExperienceEdges queries experience edges filtered optionally by campaign, bottleneck, and outcome.
func (d *DB) QueryExperienceEdges(ctx context.Context, campaignID, bottleneckTag, outcome string, limit int) ([]ExperienceEdge, error) {
	if limit <= 0 {
		limit = 8
	}
	var conds []string
	var args []any
	if campaignID != "" {
		conds = append(conds, "campaign_id = ?")
		args = append(args, campaignID)
	}
	if bottleneckTag != "" {
		conds = append(conds, "(bottleneck_tag = ? OR strategy = ?)") // the strategy is the mechanism family
		args = append(args, bottleneckTag, bottleneckTag)
	}
	if outcome != "" {
		conds = append(conds, "outcome = ?")
		args = append(args, outcome)
	}
	q := `SELECT id, campaign_id, bottleneck_tag, strategy, outcome, fail_class, sol_delta, evidence_node_id, created_at,
	      COALESCE((SELECT s.hypothesis FROM campaign_submissions s WHERE s.id = evidence_node_id), '')
	      FROM experience_edges`
	if len(conds) > 0 {
		q += " WHERE " + strings.Join(conds, " AND ")
	}
	q += " ORDER BY id DESC LIMIT ?"
	args = append(args, limit)

	rows, err := d.sql.QueryContext(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []ExperienceEdge
	for rows.Next() {
		var e ExperienceEdge
		if err := rows.Scan(
			&e.ID, &e.CampaignID, &e.BottleneckTag, &e.Strategy, &e.Outcome,
			&e.FailClass, &e.SOLDelta, &e.EvidenceNodeID, &e.CreatedAt, &e.Hypothesis,
		); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

// ListExperienceEntries returns up to limit experience entries ordered by creation time and ID.
func (d *DB) ListExperienceEntries(ctx context.Context, limit int) ([]ExperienceEntry, error) {
	if d == nil || d.sql == nil {
		return nil, errors.New("store.ListExperienceEntries: db is nil")
	}
	if limit <= 0 {
		limit = 200
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, task_id, harness_version_id, title, summary, why, edits_json, trajectory_ids_json, tags, created_at
		FROM experience_entries
		ORDER BY created_at ASC, id ASC
		LIMIT ?`, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []ExperienceEntry
	for rows.Next() {
		var e ExperienceEntry
		if err := rows.Scan(&e.ID, &e.TaskID, &e.HarnessVersionID, &e.Title, &e.Summary, &e.Why, &e.EditsJSON, &e.TrajectoryIDs, &e.Tags, &e.CreatedAt); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}
