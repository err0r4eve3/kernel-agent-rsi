package store

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strconv"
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

// SlowFastQuery configures ranked retrieval with hardware/wave-width veto and Q1/Q2 mode.
type SlowFastQuery struct {
	CampaignID         string
	BottleneckTag      string
	ArchTag            string
	WaveWidth          int
	StrictHardwareVeto bool
	Mode               string // "q1" (compile/fix feasibility) | "q2" (latency gain, default)
	Limit              int
}

// ExperienceEdge records one (bottleneck -> strategy -> outcome) edge
// distilled from KOPE Experience Graph Memory.
type ExperienceEdge struct {
	ID             int64
	CampaignID     string
	BottleneckTag  string
	Strategy       string
	Outcome        string // gain | neutral | loss | fail
	FailClass      string
	SOLDelta       float64
	EvidenceNodeID string
	CreatedAt      string
}

// PlaybookBullet is one itemized ACE (ICLR 2026) delta-updated context bullet.
type PlaybookBullet struct {
	ID               string
	Scope            string
	Section          string
	Content          string
	ContentHash      string
	HelpfulCount     int
	HarmfulCount     int
	Active           bool
	LastCampaignID   string
	LastSubmissionID string
	UpdatedAt        string
}

// PlaybookDelta describes one incremental update against playbook_bullets (never wholesale rewrite).
type PlaybookDelta struct {
	Action       string // add | bump_helpful | bump_harmful | deactivate
	ID           string
	Scope        string
	Section      string
	Content      string
	CampaignID   string
	SubmissionID string
}

// ActiveContextRequest bounds KOPE-style active context assembly within a fixed byte budget.
type ActiveContextRequest struct {
	CampaignID            string
	BottleneckTag         string
	ArchTag               string
	WaveWidth             int
	WorkloadTags          []string // canonical tags from inspect_workloads (e.g. sparse_valid, non_unit_stride)
	RetrievalMode         string   // "q1" | "q2"
	StrictHardwareVeto    bool
	Scope                 string
	MaxBytes              int
	MaxPairs              int
	MaxPitfalls           int
	MaxBullets            int
	MaxImportedBullets    int             // cap on cross-scope / provisional bullets when applicability context is present (default 6)
	ExcludedExperienceIDs map[string]bool // optional ratchet-evicted experience IDs (bare or "exp:"-prefixed)
}

// PlaybookTransferRequest configures applicability-screened cross-campaign playbook warm-start.
type PlaybookTransferRequest struct {
	SourceScopes     []string `json:"source_scopes"`
	TargetCampaignID string   `json:"target_campaign_id"`
	TargetArch       string   `json:"target_arch,omitempty"`
	TargetBottleneck string   `json:"target_bottleneck,omitempty"`
	WorkloadTags     []string `json:"workload_tags,omitempty"`
	MaxSelect        int      `json:"max_select,omitempty"` // default 6, hard ceiling 8 (per RHE applicability transfer)
}

// PlaybookTransferReport summarizes screened vs rejected cross-campaign bullets.
type PlaybookTransferReport struct {
	TargetCampaignID string   `json:"target_campaign_id"`
	CandidatesSeen   int      `json:"candidates_seen"`
	BlockedConflict  int      `json:"blocked_conflict"`
	DroppedUnrelated int      `json:"dropped_unrelated"`
	Imported         int      `json:"imported"`
	ImportedIDs      []string `json:"imported_ids,omitempty"`
}

// ActiveContextResult holds the budget-capped rendered context and recall telemetry.
type ActiveContextResult struct {
	Rendered      string
	BytesUsed     int
	PairsIncluded int
	PairIDs       []int64
	EdgesIncluded int
	BulletsUsed   int
	BulletIDs     []string
	ExperienceIDs []string
	Truncated     bool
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
		p.Verified = ver != 0
		p.MonotoneAllShapes = mono != 0
		p.Active = act != 0
		out = append(out, p)
	}
	return out, rows.Err()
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
	q := `SELECT id, campaign_id, bottleneck_tag, strategy, outcome, fail_class, sol_delta, evidence_node_id, created_at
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
			&e.FailClass, &e.SOLDelta, &e.EvidenceNodeID, &e.CreatedAt,
		); err != nil {
			return nil, err
		}
		out = append(out, e)
	}
	return out, rows.Err()
}

func isPositivePlaybookSection(section string) bool {
	switch strings.ToLower(strings.TrimSpace(section)) {
	case "win", "verified-evidence":
		return true
	default:
		return false
	}
}

// ApplyPlaybookDeltas applies incremental ACE bullet updates transactionally.
// Duplicate content hashes under the same (scope, section) merge idempotently
// and increment helpful_count instead of duplicating or wiping existing bullets.
func (d *DB) ApplyPlaybookDeltas(ctx context.Context, deltas []PlaybookDelta) error {
	if len(deltas) == 0 {
		return nil
	}
	ts := nowUTC()
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		for i, dl := range deltas {
			if strings.EqualFold(strings.TrimSpace(dl.Action), "add") && isPositivePlaybookSection(dl.Section) {
				return fmt.Errorf("delta[%d]: a %s bullet needs its evidence, so write it with PromoteGain", i, strings.TrimSpace(dl.Section))
			}
			if _, err := applyPlaybookDelta(ctx, conn, i, dl, ts); err != nil {
				return err
			}
		}
		return nil
	})
}

// applyPlaybookDelta applies one delta and returns the id of the bullet that it touched.
func applyPlaybookDelta(ctx context.Context, conn *sql.Conn, i int, dl PlaybookDelta, ts string) (string, error) {
	scope := strings.TrimSpace(dl.Scope)
	if scope == "" {
		scope = "global"
	}
	switch strings.ToLower(strings.TrimSpace(dl.Action)) {
	case "add":
		section := strings.TrimSpace(dl.Section)
		content := strings.TrimSpace(dl.Content)
		if section == "" || content == "" {
			return "", fmt.Errorf("delta[%d]: add requires section and content", i)
		}
		ch := normalizeContentHash(content)
		id := strings.TrimSpace(dl.ID)
		if id == "" {
			scopeTag := normalizeContentHash(scope)[:6]
			id = fmt.Sprintf("pb-%s-%s-%s", scopeTag, section, ch[:10])
		}
		if _, err := conn.ExecContext(ctx, `
			INSERT INTO playbook_bullets (
				id, scope, section, content, content_hash, helpful_count, harmful_count, active, last_campaign_id, last_submission_id, updated_at
			) VALUES (?, ?, ?, ?, ?, 1, 0, 1, ?, ?, ?)
			ON CONFLICT(scope, section, content_hash) DO UPDATE SET
				helpful_count = playbook_bullets.helpful_count + 1,
				last_campaign_id = CASE WHEN excluded.last_campaign_id <> '' THEN excluded.last_campaign_id ELSE playbook_bullets.last_campaign_id END,
				last_submission_id = CASE WHEN excluded.last_submission_id <> '' THEN excluded.last_submission_id ELSE playbook_bullets.last_submission_id END,
				updated_at = excluded.updated_at`,
			id, scope, section, content, ch, dl.CampaignID, dl.SubmissionID, ts,
		); err != nil {
			return "", err
		}
		// An existing bullet with this content keeps its own id.
		err := conn.QueryRowContext(ctx, `SELECT id FROM playbook_bullets WHERE scope = ? AND section = ? AND content_hash = ?`,
			scope, section, ch).Scan(&id)
		return id, err
	case "bump_helpful":
		if _, err := conn.ExecContext(ctx, `
			UPDATE playbook_bullets
			SET helpful_count = helpful_count + 1,
			    last_campaign_id = CASE WHEN ? <> '' THEN ? ELSE last_campaign_id END,
			    last_submission_id = CASE WHEN ? <> '' THEN ? ELSE last_submission_id END,
			    updated_at = ?
			WHERE id = ?`,
			dl.CampaignID, dl.CampaignID, dl.SubmissionID, dl.SubmissionID, ts, dl.ID,
		); err != nil {
			return "", err
		}
	case "bump_harmful":
		if _, err := conn.ExecContext(ctx, `
			UPDATE playbook_bullets
			SET harmful_count = harmful_count + 1,
			    active = CASE WHEN section = 'provisional' AND helpful_count = 0 THEN 0 ELSE active END,
			    last_campaign_id = CASE WHEN ? <> '' THEN ? ELSE last_campaign_id END,
			    last_submission_id = CASE WHEN ? <> '' THEN ? ELSE last_submission_id END,
			    updated_at = ?
			WHERE id = ?`,
			dl.CampaignID, dl.CampaignID, dl.SubmissionID, dl.SubmissionID, ts, dl.ID,
		); err != nil {
			return "", err
		}
	case "deactivate":
		if _, err := conn.ExecContext(ctx, `
			UPDATE playbook_bullets
			SET active = 0,
			    last_campaign_id = CASE WHEN ? <> '' THEN ? ELSE last_campaign_id END,
			    last_submission_id = CASE WHEN ? <> '' THEN ? ELSE last_submission_id END,
			    updated_at = ?
			WHERE id = ?`,
			dl.CampaignID, dl.CampaignID, dl.SubmissionID, dl.SubmissionID, ts, dl.ID,
		); err != nil {
			return "", err
		}
	default:
		return "", fmt.Errorf("delta[%d]: unknown action %q", i, dl.Action)
	}
	return dl.ID, nil
}

// ListActivePlaybookBullets returns active ACE bullets ordered by net utility (helpful - 2*harmful).
func (d *DB) ListActivePlaybookBullets(ctx context.Context, scope string, limit int) ([]PlaybookBullet, error) {
	if limit <= 0 {
		limit = 20
	}
	if strings.TrimSpace(scope) == "" {
		scope = "global"
	}
	cols, _ := tableColumns(ctx, d.sql, "playbook_bullets")
	cExpr, sExpr := "''", "''"
	if len(cols) == 0 || cols["last_campaign_id"] {
		cExpr = "last_campaign_id"
	}
	if len(cols) == 0 || cols["last_submission_id"] {
		sExpr = "last_submission_id"
	}
	rows, err := d.sql.QueryContext(ctx, fmt.Sprintf(`
		SELECT id, scope, section, content, content_hash, helpful_count, harmful_count, active, %s, %s, updated_at
		FROM playbook_bullets
		WHERE active = 1 AND (scope = ? OR scope = 'global')
		ORDER BY (helpful_count - 2 * harmful_count) DESC, helpful_count DESC, updated_at DESC
		LIMIT ?`, cExpr, sExpr), scope, limit,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []PlaybookBullet
	for rows.Next() {
		var b PlaybookBullet
		var act int
		if err := rows.Scan(
			&b.ID, &b.Scope, &b.Section, &b.Content, &b.ContentHash,
			&b.HelpfulCount, &b.HarmfulCount, &act, &b.LastCampaignID, &b.LastSubmissionID, &b.UpdatedAt,
		); err != nil {
			return nil, err
		}
		b.Active = act != 0
		out = append(out, b)
	}
	return out, rows.Err()
}

// PrunePlaybook performs ACE grow-and-refine pruning: deactivates bullets whose harmful_count
// reaches minHarmfulToPrune (when net score < 0) and enforces maxActive capacity.
func (d *DB) PrunePlaybook(ctx context.Context, scope string, maxActive, minHarmfulToPrune int) (int, error) {
	if strings.TrimSpace(scope) == "" {
		scope = "global"
	}
	pruned := 0
	ts := nowUTC()
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		// Provisional imported bullets deactivate on the very first unconfirmed harmful conflict.
		if pRes, err := conn.ExecContext(ctx, `
			UPDATE playbook_bullets SET active = 0, updated_at = ?
			WHERE scope = ? AND section = 'provisional' AND active = 1 AND harmful_count >= 1 AND helpful_count = 0`,
			ts, scope,
		); err != nil {
			return err
		} else {
			n, _ := pRes.RowsAffected()
			pruned += int(n)
		}
		if minHarmfulToPrune > 0 {
			res, err := conn.ExecContext(ctx, `
				UPDATE playbook_bullets SET active = 0, updated_at = ?
				WHERE scope = ? AND active = 1 AND harmful_count >= ? AND (helpful_count - 2 * harmful_count) < 0`,
				ts, scope, minHarmfulToPrune,
			)
			if err != nil {
				return err
			}
			n, _ := res.RowsAffected()
			pruned += int(n)
		}
		if maxActive > 0 {
			rows, err := conn.QueryContext(ctx, `
				SELECT id, helpful_count, harmful_count, updated_at
				FROM playbook_bullets WHERE scope = ? AND active = 1`, scope)
			if err != nil {
				return err
			}
			type ranked struct {
				id    string
				score int
				upd   string
			}
			var all []ranked
			for rows.Next() {
				var r ranked
				var h, bad int
				if err := rows.Scan(&r.id, &h, &bad, &r.upd); err != nil {
					_ = rows.Close()
					return err
				}
				r.score = h - 2*bad
				all = append(all, r)
			}
			_ = rows.Close()
			if len(all) > maxActive {
				sort.Slice(all, func(i, j int) bool {
					if all[i].score != all[j].score {
						return all[i].score > all[j].score
					}
					return all[i].upd > all[j].upd
				})
				for _, drop := range all[maxActive:] {
					if _, err := conn.ExecContext(ctx,
						`UPDATE playbook_bullets SET active = 0, updated_at = ? WHERE id = ?`,
						ts, drop.id,
					); err != nil {
						return err
					}
					pruned++
				}
			}
		}
		return nil
	})
	return pruned, err
}

// AssembleActiveContext renders a byte-budgeted context block combining top AccelOpt
// slow-fast pairs, negative KOPE pitfall edges, and highest-utility ACE playbook bullets.
func (d *DB) AssembleActiveContext(ctx context.Context, req ActiveContextRequest) (ActiveContextResult, error) {
	if req.MaxBytes <= 0 {
		req.MaxBytes = 2048
	}
	if req.MaxPairs <= 0 {
		req.MaxPairs = 2
	}
	if req.MaxPitfalls <= 0 {
		req.MaxPitfalls = 2
	}
	if req.MaxBullets <= 0 {
		req.MaxBullets = 6
	}

	var out ActiveContextResult
	var b strings.Builder

	tryAppend := func(chunk string) bool {
		if b.Len()+len(chunk) > req.MaxBytes {
			out.Truncated = true
			return false
		}
		b.WriteString(chunk)
		return true
	}

	pairs, err := d.QuerySlowFastPairsRanked(ctx, SlowFastQuery{
		CampaignID:         req.CampaignID,
		BottleneckTag:      req.BottleneckTag,
		ArchTag:            req.ArchTag,
		WaveWidth:          req.WaveWidth,
		StrictHardwareVeto: req.StrictHardwareVeto,
		Mode:               req.RetrievalMode,
		Limit:              req.MaxPairs,
	})
	if err != nil {
		return out, err
	}
	for _, p := range pairs {
		snippet := p.DiffHunk
		if snippet == "" {
			snippet = fmt.Sprintf("BEFORE:\n%s\nAFTER:\n%s", p.BeforeSlice, p.AfterSlice)
		}
		chunk := fmt.Sprintf("[SLOW->FAST %s sol_delta=%+.3f speedup=%+.1f%% q1=%.2f q2=%.2f]\n%s\n\n", p.BottleneckTag, p.SOLDelta, p.SpeedupPct, p.Q1Feasibility, p.Q2LatencyGain, snippet)
		if tryAppend(chunk) {
			out.PairsIncluded++
			out.PairIDs = append(out.PairIDs, p.ID)
		}
	}

	fails, err := d.QueryExperienceEdges(ctx, req.CampaignID, req.BottleneckTag, "fail", req.MaxPitfalls)
	if err != nil {
		return out, err
	}
	losses, err := d.QueryExperienceEdges(ctx, req.CampaignID, req.BottleneckTag, "loss", req.MaxPitfalls)
	if err != nil {
		return out, err
	}
	pitfalls := append(fails, losses...)
	if len(pitfalls) > req.MaxPitfalls {
		pitfalls = pitfalls[:req.MaxPitfalls]
	}
	for _, e := range pitfalls {
		chunk := fmt.Sprintf("[AVOID %s] strategy=%s outcome=%s class=%s delta=%+.3f\n", e.BottleneckTag, e.Strategy, e.Outcome, e.FailClass, e.SOLDelta)
		if tryAppend(chunk) {
			out.EdgesIncluded++
		}
	}

	// Query playbook bullets across campaign, explicit scope, and global in priority order.
	// Local non-provisional bullets are trusted; cross-scope (e.g. global) and provisional
	// bullets undergo applicability + boundary screening when target context is supplied.
	var scopes []string
	seenScope := make(map[string]bool)
	addScope := func(s string) {
		s = strings.TrimSpace(s)
		if s != "" && !seenScope[s] {
			seenScope[s] = true
			scopes = append(scopes, s)
		}
	}
	addScope(req.CampaignID)
	addScope(req.Scope)
	addScope("global")

	hasContext := strings.TrimSpace(req.ArchTag) != "" || strings.TrimSpace(req.BottleneckTag) != "" || len(req.WorkloadTags) > 0
	maxImported := req.MaxImportedBullets
	if maxImported <= 0 {
		maxImported = 6
	}
	localScope := strings.TrimSpace(req.CampaignID)
	if localScope == "" {
		localScope = strings.TrimSpace(req.Scope)
	}

	seenBullet := make(map[string]bool)
	var localBullets []PlaybookBullet
	type scoredImport struct {
		bullet PlaybookBullet
		score  int
	}
	var imported []scoredImport

	for _, sc := range scopes {
		fetchLimit := req.MaxBullets
		if hasContext && sc != localScope && fetchLimit < 32 {
			fetchLimit = 32
		}
		list, err := d.ListActivePlaybookBullets(ctx, sc, fetchLimit)
		if err != nil {
			return out, err
		}
		for _, bl := range list {
			if seenBullet[bl.ID] {
				continue
			}
			seenBullet[bl.ID] = true
			isImported := bl.Scope != localScope || strings.EqualFold(bl.Section, "provisional")
			if !isImported {
				if _, blocked := BulletApplicabilityScore(bl.Content, req.ArchTag, req.BottleneckTag, req.WorkloadTags); blocked {
					continue
				}
				localBullets = append(localBullets, bl)
				continue
			}
			score, blocked := BulletApplicabilityScore(bl.Content, req.ArchTag, req.BottleneckTag, req.WorkloadTags)
			if blocked {
				continue
			}
			if hasContext && score <= 0 {
				continue
			}
			imported = append(imported, scoredImport{bullet: bl, score: score})
		}
	}

	sort.SliceStable(imported, func(i, j int) bool {
		if imported[i].score != imported[j].score {
			return imported[i].score > imported[j].score
		}
		ui := imported[i].bullet.HelpfulCount - 2*imported[i].bullet.HarmfulCount
		uj := imported[j].bullet.HelpfulCount - 2*imported[j].bullet.HarmfulCount
		return ui > uj
	})
	if hasContext && len(imported) > maxImported {
		imported = imported[:maxImported]
	}

	bullets := make([]PlaybookBullet, 0, req.MaxBullets)
	for _, bl := range localBullets {
		if len(bullets) >= req.MaxBullets {
			break
		}
		bullets = append(bullets, bl)
	}
	for _, imp := range imported {
		if len(bullets) >= req.MaxBullets {
			break
		}
		bullets = append(bullets, imp.bullet)
	}

	for _, bl := range bullets {
		chunk := fmt.Sprintf("[PLAYBOOK %s +%d/-%d] %s\n", bl.Section, bl.HelpfulCount, bl.HarmfulCount, bl.Content)
		if tryAppend(chunk) {
			out.BulletsUsed++
			out.BulletIDs = append(out.BulletIDs, bl.ID)
		}
	}

	var ftsTerms []string
	for _, tok := range append([]string{req.ArchTag, req.BottleneckTag}, req.WorkloadTags...) {
		tok = sanitizeFTS5Query(tok)
		if tok != "" {
			ftsTerms = append(ftsTerms, tok)
		}
	}
	if len(ftsTerms) > 0 {
		if exps, eerr := d.SearchExperience(ctx, strings.Join(ftsTerms, " OR "), 6); eerr == nil {
			added := 0
			for _, ex := range exps {
				if added >= 3 {
					break
				}
				if req.ExcludedExperienceIDs[ex.ID] || req.ExcludedExperienceIDs["exp:"+ex.ID] {
					continue
				}
				body := ex.Title + " " + ex.Summary + " " + ex.Tags
				if _, blocked := BulletApplicabilityScore(body, req.ArchTag, req.BottleneckTag, req.WorkloadTags); blocked {
					continue
				}
				chunk := fmt.Sprintf("[EXPERIENCE %s] %s — %s\n", ex.ID, ex.Title, ex.Summary)
				if tryAppend(chunk) {
					out.ExperienceIDs = append(out.ExperienceIDs, ex.ID)
					added++
				}
			}
		}
	}

	out.Rendered = b.String()
	out.BytesUsed = len(out.Rendered)
	return out, nil
}

var knownArchMarkers = []string{
	"gfx1100", "gfx942", "gfx90a", "c600", "maca", "metax",
	"xcore1500", "xcore1000", "xcore1600", "xcore",
	"sm_90", "sm_89", "sm_80", "hopper", "ampere", "rdna3", "cdna3",
	"warp64", "warp128", "wave32", "wave64",
}

// extractBracketClause returns the lowercased body of "[prefix: ...]" inside content, if present.
func extractBracketClause(lowerContent, prefix string) string {
	idx := strings.Index(lowerContent, "["+prefix+":")
	if idx < 0 {
		idx = strings.Index(lowerContent, prefix+"=")
		if idx < 0 {
			return ""
		}
		rest := lowerContent[idx+len(prefix)+1:]
		if end := strings.IndexAny(rest, "];\n"); end >= 0 {
			return strings.TrimSpace(rest[:end])
		}
		return strings.TrimSpace(rest)
	}
	rest := lowerContent[idx+len(prefix)+2:]
	if end := strings.Index(rest, "]"); end >= 0 {
		return strings.TrimSpace(rest[:end])
	}
	return strings.TrimSpace(rest)
}

func containsTokenWord(haystack, needle string) bool {
	needle = strings.ToLower(strings.TrimSpace(needle))
	if needle == "" {
		return false
	}
	idx := strings.Index(haystack, needle)
	for idx >= 0 {
		leftOK := idx == 0 || !isIdentChar(haystack[idx-1])
		end := idx + len(needle)
		rightOK := end == len(haystack) || !isIdentChar(haystack[end])
		if leftOK && rightOK {
			return true
		}
		next := strings.Index(haystack[end:], needle)
		if next < 0 {
			break
		}
		idx = end + next
	}
	return false
}

func isIdentChar(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') || b == '_'
}

// extractExplicitArchMarkers extracts bracketed architecture tags from canonical bullet formats
// such as "[arch: sm_86]", "On [cpu-test] ...", "Avoid [gfx1100] ...", or "gain [c600] ...".
func extractExplicitArchMarkers(lowerContent string) []string {
	var out []string
	add := func(raw string) {
		tok := strings.TrimSpace(raw)
		if tok == "" || tok == "generic" || tok == "unknown" || tok == "unknown-arch" || tok == "none" {
			return
		}
		for i := 0; i < len(tok); i++ {
			c := tok[i]
			if !((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
				return
			}
		}
		for _, ex := range out {
			if ex == tok {
				return
			}
		}
		out = append(out, tok)
	}
	if cl := extractBracketClause(lowerContent, "arch"); cl != "" {
		for _, part := range strings.FieldsFunc(cl, func(r rune) bool { return r == ',' || r == ' ' || r == '|' }) {
			add(part)
		}
	}
	for _, pfx := range []string{"on [", "avoid [", "gain ["} {
		searchFrom := 0
		for {
			idx := strings.Index(lowerContent[searchFrom:], pfx)
			if idx < 0 {
				break
			}
			start := searchFrom + idx + len(pfx)
			end := strings.IndexByte(lowerContent[start:], ']')
			if end > 0 && end <= 40 {
				add(lowerContent[start : start+end])
			}
			searchFrom = start + 1
		}
	}
	return out
}

// boundaryNamesArch reports whether a boundary clause excludes the target chip under any of its names.
func boundaryNamesArch(boundary, target string) bool {
	if containsTokenWord(boundary, target) {
		return true
	}
	for _, tok := range strings.FieldsFunc(boundary, func(r rune) bool { return r == ',' || r == ' ' || r == '|' || r == ';' }) {
		if verify.SameArch(tok, target) || verify.ArchFamilyCovers(tok, target) {
			return true
		}
	}
	return false
}

// archMentionsAllow decides whether text that names hardware applies to the target. The most specific
// kind of name decides: a chip (or a name that is not known), else a family, else a wave width.
func archMentionsAllow(mentioned []string, target string) bool {
	var chip, chipHit, family, familyHit, waveHit bool
	for _, m := range mentioned {
		c := verify.ClassifyArch(m)
		switch wave := strings.TrimPrefix(strings.TrimPrefix(m, "wave"), "warp"); {
		case c.Chip == "" && c.Family != "":
			family = true
			familyHit = familyHit || verify.SameArch(m, target) || verify.ArchFamilyCovers(m, target)
		case c.Chip == "" && wave != m:
			waveHit = waveHit || wave == strconv.Itoa(verify.ClassifyArch(target).WaveWidth)
		default:
			chip = true
			chipHit = chipHit || verify.SameArch(m, target)
		}
	}
	if chip {
		return chipHit
	}
	if family {
		return familyHit
	}
	return waveHit
}

// BulletApplicabilityScore evaluates whether a playbook bullet matches a target campaign's
// hardware architecture, operator/bottleneck, and real input workload tags, while enforcing
// hard exclusions on mismatched architecture tags or triggered [boundary: ...] clauses.
func BulletApplicabilityScore(content, targetArch, targetBottleneck string, workloadTags []string) (score int, blocked bool) {
	lower := strings.ToLower(content)
	tArch := strings.ToLower(strings.TrimSpace(targetArch))
	tBot := strings.ToLower(strings.TrimSpace(targetBottleneck))

	// 1. Hard boundary exclusion: "[boundary: sparse_valid, short_row]" blocks when active context matches.
	if bnd := extractBracketClause(lower, "boundary"); bnd != "" {
		for _, wt := range workloadTags {
			if containsTokenWord(bnd, wt) {
				return 0, true
			}
		}
		if tArch != "" && boundaryNamesArch(bnd, tArch) {
			return 0, true
		}
		if tBot != "" && containsTokenWord(bnd, tBot) {
			return 0, true
		}
	}

	// Strip boundary clause before scoring positive matches so excluded tokens never add score!
	posBody := lower
	if idx := strings.Index(posBody, "[boundary:"); idx >= 0 {
		if end := strings.Index(posBody[idx:], "]"); end >= 0 {
			posBody = posBody[:idx] + posBody[idx+end+1:]
		}
	}

	// 2. Hard cross-architecture exclusion when content pins a conflicting GPU architecture.
	if tArch != "" {
		var mentioned []string
		for _, m := range knownArchMarkers {
			if containsTokenWord(posBody, m) {
				mentioned = append(mentioned, m)
			}
		}
		for _, em := range extractExplicitArchMarkers(posBody) {
			seen := false
			for _, m := range mentioned {
				if m == em {
					seen = true
					break
				}
			}
			if !seen {
				mentioned = append(mentioned, em)
			}
		}
		if len(mentioned) > 0 {
			if !archMentionsAllow(mentioned, tArch) {
				return 0, true
			}
			score += 3
		}
	}

	// 3. Bottleneck / operator and workload-distribution overlap.
	if tBot != "" && containsTokenWord(posBody, tBot) {
		score += 3
	}
	for _, wt := range workloadTags {
		if containsTokenWord(posBody, wt) {
			score += 2
		}
	}
	return score, false
}

// TransferPlaybookToCampaign screens active bullets from source scopes against the target
// campaign's architecture, bottleneck, and workload tags, importing only the top 6-8
// matching bullets into TargetCampaignID with section="provisional" and helpful_count=0
// so the first conflicting target evidence immediately deactivates them.
func (d *DB) TransferPlaybookToCampaign(ctx context.Context, req PlaybookTransferRequest) (PlaybookTransferReport, error) {
	target := strings.TrimSpace(req.TargetCampaignID)
	if target == "" {
		return PlaybookTransferReport{}, errors.New("target_campaign_id is required")
	}
	maxSelect := req.MaxSelect
	if maxSelect <= 0 {
		maxSelect = 6
	}
	if maxSelect > 8 {
		maxSelect = 8
	}
	sources := req.SourceScopes
	if len(sources) == 0 {
		sources = []string{"global"}
	}

	rep := PlaybookTransferReport{TargetCampaignID: target}
	type cand struct {
		b     PlaybookBullet
		score int
	}
	var pool []cand
	seenHash := make(map[string]bool)

	for _, sc := range sources {
		sc = strings.TrimSpace(sc)
		if sc == "" || sc == target {
			continue
		}
		rows, err := d.sql.QueryContext(ctx, `
			SELECT id, scope, section, content, content_hash, helpful_count, harmful_count, active, updated_at
			FROM playbook_bullets
			WHERE active = 1 AND scope = ?
			ORDER BY (helpful_count - 2 * harmful_count) DESC, helpful_count DESC, updated_at DESC
			LIMIT 128`, sc)
		if err != nil {
			return rep, err
		}
		var list []PlaybookBullet
		for rows.Next() {
			var b PlaybookBullet
			var act int
			if err := rows.Scan(&b.ID, &b.Scope, &b.Section, &b.Content, &b.ContentHash, &b.HelpfulCount, &b.HarmfulCount, &act, &b.UpdatedAt); err != nil {
				_ = rows.Close()
				return rep, err
			}
			b.Active = act != 0
			list = append(list, b)
		}
		if err := rows.Close(); err != nil {
			return rep, err
		}

		for _, b := range list {
			if seenHash[b.ContentHash] {
				continue
			}
			seenHash[b.ContentHash] = true
			rep.CandidatesSeen++
			if b.HelpfulCount-2*b.HarmfulCount < 0 {
				rep.DroppedUnrelated++
				continue
			}
			score, blocked := BulletApplicabilityScore(b.Content, req.TargetArch, req.TargetBottleneck, req.WorkloadTags)
			if blocked {
				rep.BlockedConflict++
				continue
			}
			if score <= 0 {
				rep.DroppedUnrelated++
				continue
			}
			pool = append(pool, cand{b: b, score: score})
		}
	}

	sort.SliceStable(pool, func(i, j int) bool {
		if pool[i].score != pool[j].score {
			return pool[i].score > pool[j].score
		}
		ui := pool[i].b.HelpfulCount - 2*pool[i].b.HarmfulCount
		uj := pool[j].b.HelpfulCount - 2*pool[j].b.HarmfulCount
		return ui > uj
	})
	if len(pool) > maxSelect {
		pool = pool[:maxSelect]
	}

	if len(pool) == 0 {
		return rep, nil
	}

	ts := nowUTC()
	scopeTag := normalizeContentHash(target)[:6]
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		for _, c := range pool {
			ch := normalizeContentHash(c.b.Content)
			id := fmt.Sprintf("pb-%s-prov-%s", scopeTag, ch[:10])
			res, err := conn.ExecContext(ctx, `
				INSERT INTO playbook_bullets (
					id, scope, section, content, content_hash, helpful_count, harmful_count, active, updated_at
				) VALUES (?, ?, 'provisional', ?, ?, 0, 0, 1, ?)
				ON CONFLICT(scope, section, content_hash) DO NOTHING`,
				id, target, c.b.Content, ch, ts,
			)
			if err != nil {
				return err
			}
			if n, _ := res.RowsAffected(); n > 0 {
				rep.Imported++
				rep.ImportedIDs = append(rep.ImportedIDs, id)
			}
		}
		return nil
	})
	return rep, err
}

// ArchMigrationReport summarizes an explicit unknown-arch migration on a campaign/experience store.
type ArchMigrationReport struct {
	ArchTag              string `json:"arch_tag"`
	PlaybookUpdated      int    `json:"playbook_updated"`
	PlaybookMergedDupes  int    `json:"playbook_merged_dupes"`
	SlowFastPairsUpdated int    `json:"slow_fast_pairs_updated"`
	TrajectoriesUpdated  int    `json:"trajectories_updated"`
	RemainingUnknownArch int    `json:"remaining_unknown_arch"`
}

// MigrateUnknownArch replaces legacy [unknown-arch] / empty arch_tag entries in an evolution store
// with a concrete hardware arch tag (e.g. "sm_89"), rejecting empty or "unknown-arch" targets.
func (d *DB) MigrateUnknownArch(ctx context.Context, archTag string) (ArchMigrationReport, error) {
	tag := strings.TrimSpace(archTag)
	low := strings.ToLower(tag)
	if tag == "" || low == "unknown" || low == "unknown-arch" || low == "none" {
		return ArchMigrationReport{}, fmt.Errorf("invalid migration arch tag %q", archTag)
	}
	rep := ArchMigrationReport{ArchTag: tag}
	ts := nowUTC()
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		rows, err := conn.QueryContext(ctx, `
			SELECT id, scope, section, content, helpful_count, harmful_count
			FROM playbook_bullets
			WHERE content LIKE '%[unknown-arch]%'`)
		if err != nil {
			return err
		}
		type pbRow struct {
			id, scope, section, content string
			helpful, harmful            int
		}
		var targets []pbRow
		for rows.Next() {
			var r pbRow
			if err := rows.Scan(&r.id, &r.scope, &r.section, &r.content, &r.helpful, &r.harmful); err != nil {
				_ = rows.Close()
				return err
			}
			targets = append(targets, r)
		}
		if err := rows.Close(); err != nil {
			return err
		}

		for _, r := range targets {
			newContent := strings.ReplaceAll(r.content, "[unknown-arch]", "["+tag+"]")
			newHash := normalizeContentHash(newContent)
			var existingID string
			err := conn.QueryRowContext(ctx, `
				SELECT id FROM playbook_bullets
				WHERE scope = ? AND section = ? AND content_hash = ? AND id <> ?`,
				r.scope, r.section, newHash, r.id).Scan(&existingID)
			if err == nil && existingID != "" {
				if _, err := conn.ExecContext(ctx, `
					UPDATE playbook_bullets
					SET helpful_count = helpful_count + ?, harmful_count = harmful_count + ?, updated_at = ?
					WHERE id = ?`,
					r.helpful, r.harmful, ts, existingID); err != nil {
					return err
				}
				if _, err := conn.ExecContext(ctx, `DELETE FROM playbook_bullets WHERE id = ?`, r.id); err != nil {
					return err
				}
				rep.PlaybookMergedDupes++
				continue
			}
			if !errors.Is(err, sql.ErrNoRows) && err != nil {
				return err
			}
			if _, err := conn.ExecContext(ctx, `
				UPDATE playbook_bullets
				SET content = ?, content_hash = ?, updated_at = ?
				WHERE id = ?`,
				newContent, newHash, ts, r.id); err != nil {
				return err
			}
			rep.PlaybookUpdated++
		}

		resPairs, err := conn.ExecContext(ctx, `
			UPDATE slow_fast_pairs
			SET arch_tag = ?
			WHERE arch_tag = '' OR LOWER(arch_tag) IN ('unknown', 'unknown-arch')`, tag)
		if err != nil {
			return err
		}
		if n, _ := resPairs.RowsAffected(); n > 0 {
			rep.SlowFastPairsUpdated = int(n)
		}

		resTraj, err := conn.ExecContext(ctx, `
			UPDATE datarsi_trajectories
			SET arch_tag = ?
			WHERE arch_tag = '' OR LOWER(arch_tag) IN ('unknown', 'unknown-arch')`, tag)
		if err != nil {
			return err
		}
		if n, _ := resTraj.RowsAffected(); n > 0 {
			rep.TrajectoriesUpdated = int(n)
		}

		var remPB, remPairs, remTraj int
		if err := conn.QueryRowContext(ctx, `SELECT COUNT(*) FROM playbook_bullets WHERE content LIKE '%[unknown-arch]%'`).Scan(&remPB); err != nil {
			return err
		}
		if err := conn.QueryRowContext(ctx, `SELECT COUNT(*) FROM slow_fast_pairs WHERE arch_tag = '' OR LOWER(arch_tag) IN ('unknown', 'unknown-arch')`).Scan(&remPairs); err != nil {
			return err
		}
		if err := conn.QueryRowContext(ctx, `SELECT COUNT(*) FROM datarsi_trajectories WHERE arch_tag = '' OR LOWER(arch_tag) IN ('unknown', 'unknown-arch')`).Scan(&remTraj); err != nil {
			return err
		}
		rep.RemainingUnknownArch = remPB + remPairs + remTraj
		return nil
	})
	return rep, err
}
