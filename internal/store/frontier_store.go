package store

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"sort"
	"strings"
)

// SlowFastPair stores one verified (slow -> fast) kernel slice contrast
// distilled from AccelOpt (MLSys 2026) Optimization Memory.
type SlowFastPair struct {
	ID            int64
	CampaignID    string
	BottleneckTag string
	ArchTag       string
	BeforeSlice   string
	AfterSlice    string
	DiffHunk      string
	SOLDelta      float64
	SpeedupPct    float64
	Verified      bool
	CreatedAt     string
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
	ID           string
	Scope        string
	Section      string
	Content      string
	ContentHash  string
	HelpfulCount int
	HarmfulCount int
	Active       bool
	UpdatedAt    string
}

// PlaybookDelta describes one incremental update against playbook_bullets (never wholesale rewrite).
type PlaybookDelta struct {
	Action  string // add | bump_helpful | bump_harmful | deactivate
	ID      string
	Scope   string
	Section string
	Content string
}

// ActiveContextRequest bounds KOPE-style active context assembly within a fixed byte budget.
type ActiveContextRequest struct {
	CampaignID    string
	BottleneckTag string
	ArchTag       string
	Scope         string
	MaxBytes      int
	MaxPairs      int
	MaxPitfalls   int
	MaxBullets    int
}

// ActiveContextResult holds the budget-capped rendered context and recall telemetry.
type ActiveContextResult struct {
	Rendered      string
	BytesUsed     int
	PairsIncluded int
	EdgesIncluded int
	BulletsUsed   int
	Truncated     bool
}

func normalizeContentHash(content string) string {
	norm := strings.Join(strings.Fields(strings.ToLower(strings.TrimSpace(content))), " ")
	sum := sha256.Sum256([]byte(norm))
	return hex.EncodeToString(sum[:12])
}

// SaveSlowFastPair inserts a slow-fast contrast pair into SQLite.
func (d *DB) SaveSlowFastPair(ctx context.Context, p SlowFastPair) (int64, error) {
	if strings.TrimSpace(p.CampaignID) == "" || strings.TrimSpace(p.BottleneckTag) == "" {
		return 0, errors.New("campaign_id and bottleneck_tag are required")
	}
	if p.CreatedAt == "" {
		p.CreatedAt = nowUTC()
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			INSERT INTO slow_fast_pairs (
				campaign_id, bottleneck_tag, arch_tag, before_slice, after_slice,
				diff_hunk, sol_delta, speedup_pct, verified, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			p.CampaignID, p.BottleneckTag, p.ArchTag, p.BeforeSlice, p.AfterSlice,
			p.DiffHunk, p.SOLDelta, p.SpeedupPct, boolToInt(p.Verified), p.CreatedAt,
		)
		if err != nil {
			return err
		}
		id, err = res.LastInsertId()
		return err
	})
	return id, err
}

// QuerySlowFastPairs retrieves top verified slow-fast contrast pairs ranked by SOL gain.
func (d *DB) QuerySlowFastPairs(ctx context.Context, campaignID, bottleneckTag, archTag string, limit int) ([]SlowFastPair, error) {
	if limit <= 0 {
		limit = 4
	}
	var conds []string
	var args []any
	if campaignID != "" {
		conds = append(conds, "campaign_id = ?")
		args = append(args, campaignID)
	}
	if bottleneckTag != "" {
		conds = append(conds, "bottleneck_tag = ?")
		args = append(args, bottleneckTag)
	}
	if archTag != "" {
		conds = append(conds, "(arch_tag = ? OR arch_tag = '')")
		args = append(args, archTag)
	}
	q := `SELECT id, campaign_id, bottleneck_tag, arch_tag, before_slice, after_slice,
	             diff_hunk, sol_delta, speedup_pct, verified, created_at
	      FROM slow_fast_pairs`
	if len(conds) > 0 {
		q += " WHERE " + strings.Join(conds, " AND ")
	}
	q += " ORDER BY verified DESC, sol_delta DESC, speedup_pct DESC, id DESC LIMIT ?"
	args = append(args, limit)

	rows, err := d.sql.QueryContext(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []SlowFastPair
	for rows.Next() {
		var p SlowFastPair
		var ver int
		if err := rows.Scan(
			&p.ID, &p.CampaignID, &p.BottleneckTag, &p.ArchTag, &p.BeforeSlice, &p.AfterSlice,
			&p.DiffHunk, &p.SOLDelta, &p.SpeedupPct, &ver, &p.CreatedAt,
		); err != nil {
			return nil, err
		}
		p.Verified = ver != 0
		out = append(out, p)
	}
	return out, rows.Err()
}

// AddExperienceEdge appends an experience graph edge.
func (d *DB) AddExperienceEdge(ctx context.Context, e ExperienceEdge) (int64, error) {
	if strings.TrimSpace(e.CampaignID) == "" || strings.TrimSpace(e.BottleneckTag) == "" || strings.TrimSpace(e.Strategy) == "" {
		return 0, errors.New("campaign_id, bottleneck_tag, and strategy are required")
	}
	if e.CreatedAt == "" {
		e.CreatedAt = nowUTC()
	}
	var id int64
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `
			INSERT INTO experience_edges (
				campaign_id, bottleneck_tag, strategy, outcome, fail_class,
				sol_delta, evidence_node_id, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
			e.CampaignID, e.BottleneckTag, e.Strategy, e.Outcome, e.FailClass,
			e.SOLDelta, e.EvidenceNodeID, e.CreatedAt,
		)
		if err != nil {
			return err
		}
		id, err = res.LastInsertId()
		return err
	})
	return id, err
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
		conds = append(conds, "bottleneck_tag = ?")
		args = append(args, bottleneckTag)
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
			scope := strings.TrimSpace(dl.Scope)
			if scope == "" {
				scope = "global"
			}
			switch strings.ToLower(strings.TrimSpace(dl.Action)) {
			case "add":
				section := strings.TrimSpace(dl.Section)
				content := strings.TrimSpace(dl.Content)
				if section == "" || content == "" {
					return fmt.Errorf("delta[%d]: add requires section and content", i)
				}
				ch := normalizeContentHash(content)
				id := strings.TrimSpace(dl.ID)
				if id == "" {
					id = fmt.Sprintf("pb-%s-%s", section, ch[:10])
				}
				if _, err := conn.ExecContext(ctx, `
					INSERT INTO playbook_bullets (
						id, scope, section, content, content_hash, helpful_count, harmful_count, active, updated_at
					) VALUES (?, ?, ?, ?, ?, 1, 0, 1, ?)
					ON CONFLICT(scope, section, content_hash) DO UPDATE SET
						helpful_count = playbook_bullets.helpful_count + 1,
						active = 1,
						updated_at = excluded.updated_at`,
					id, scope, section, content, ch, ts,
				); err != nil {
					return err
				}
			case "bump_helpful":
				if _, err := conn.ExecContext(ctx,
					`UPDATE playbook_bullets SET helpful_count = helpful_count + 1, updated_at = ? WHERE id = ?`,
					ts, dl.ID,
				); err != nil {
					return err
				}
			case "bump_harmful":
				if _, err := conn.ExecContext(ctx,
					`UPDATE playbook_bullets SET harmful_count = harmful_count + 1, updated_at = ? WHERE id = ?`,
					ts, dl.ID,
				); err != nil {
					return err
				}
			case "deactivate":
				if _, err := conn.ExecContext(ctx,
					`UPDATE playbook_bullets SET active = 0, updated_at = ? WHERE id = ?`,
					ts, dl.ID,
				); err != nil {
					return err
				}
			default:
				return fmt.Errorf("delta[%d]: unknown action %q", i, dl.Action)
			}
		}
		return nil
	})
}

// ListActivePlaybookBullets returns active ACE bullets ordered by net utility (helpful - 2*harmful).
func (d *DB) ListActivePlaybookBullets(ctx context.Context, scope string, limit int) ([]PlaybookBullet, error) {
	if limit <= 0 {
		limit = 20
	}
	if strings.TrimSpace(scope) == "" {
		scope = "global"
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT id, scope, section, content, content_hash, helpful_count, harmful_count, active, updated_at
		FROM playbook_bullets
		WHERE active = 1 AND (scope = ? OR scope = 'global')
		ORDER BY (helpful_count - 2 * harmful_count) DESC, helpful_count DESC, updated_at DESC
		LIMIT ?`, scope, limit,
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
			&b.HelpfulCount, &b.HarmfulCount, &act, &b.UpdatedAt,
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

	pairs, err := d.QuerySlowFastPairs(ctx, req.CampaignID, req.BottleneckTag, req.ArchTag, req.MaxPairs)
	if err != nil {
		return out, err
	}
	for _, p := range pairs {
		snippet := p.DiffHunk
		if snippet == "" {
			snippet = fmt.Sprintf("BEFORE:\n%s\nAFTER:\n%s", p.BeforeSlice, p.AfterSlice)
		}
		chunk := fmt.Sprintf("[SLOW->FAST %s sol_delta=%+.3f speedup=%+.1f%%]\n%s\n\n", p.BottleneckTag, p.SOLDelta, p.SpeedupPct, snippet)
		if tryAppend(chunk) {
			out.PairsIncluded++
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

	bullets, err := d.ListActivePlaybookBullets(ctx, req.Scope, req.MaxBullets)
	if err != nil {
		return out, err
	}
	for _, bl := range bullets {
		chunk := fmt.Sprintf("[PLAYBOOK %s +%d/-%d] %s\n", bl.Section, bl.HelpfulCount, bl.HarmfulCount, bl.Content)
		if tryAppend(chunk) {
			out.BulletsUsed++
		}
	}

	out.Rendered = b.String()
	out.BytesUsed = len(out.Rendered)
	return out, nil
}
