package store

import (
	"context"
	"database/sql"
	"errors"
	"strings"
)

// GainSource names the original measurement, including when a shared item has several supporters.
type GainSource struct {
	CampaignID string `json:"campaign_id"`
	EvidenceID string `json:"evidence_id"`
}

// Portable excludes synthetic provenance from pre-source bundles.
func (s GainSource) Portable() bool {
	return strings.TrimSpace(s.CampaignID) != "" && strings.TrimSpace(s.EvidenceID) != "" &&
		!strings.HasPrefix(s.EvidenceID, "bundle:") && s.CampaignID != "imported-bundle"
}

func (d *DB) GainSources(ctx context.Context, kind, item string) ([]GainSource, error) {
	rows, err := d.sql.QueryContext(ctx, `SELECT campaign_id,evidence_id FROM experience_provenance
		WHERE kind = ? AND item_id = ? AND revoked_at = '' ORDER BY campaign_id,evidence_id`, kind, item)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var sources []GainSource
	for rows.Next() {
		var s GainSource
		if err := rows.Scan(&s.CampaignID, &s.EvidenceID); err != nil {
			return nil, err
		}
		if s.Portable() {
			sources = append(sources, s)
		}
	}
	return sources, rows.Err()
}

// BundleTx holds the single writer for one merge, including provenance and search entries.
type BundleTx struct{ conn *sql.Conn }

func (d *DB) WithBundleTx(ctx context.Context, fn func(*BundleTx) error) error {
	return d.WithTx(ctx, func(conn *sql.Conn) error { return fn(&BundleTx{conn}) })
}

func (tx *BundleTx) PromoteGain(ctx context.Context, g GainPromotion) (GainPromotionResult, error) {
	if g.PairOnly == g.WinsOnly || !(GainSource{g.CampaignID, g.EvidenceID}).Portable() {
		return GainPromotionResult{}, errors.New("expected a sourced bundle pair or bullet")
	}
	return promoteGain(ctx, tx.conn, g, true)
}

func bundleBulletExists(ctx context.Context, conn *sql.Conn, b PlaybookDelta, campaign, evidence string) (bool, error) {
	var exists bool
	err := conn.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM playbook_bullets b
		WHERE b.scope=? AND b.section=? AND (b.content_hash=? OR b.id=?)
		AND (?='' OR EXISTS(SELECT 1 FROM experience_provenance p WHERE p.kind='bullet'
		AND p.item_id=b.id AND p.campaign_id=? AND p.evidence_id=?)))`,
		b.Scope, b.Section, normalizeContentHash(b.Content), b.ID, campaign, campaign, evidence).Scan(&exists)
	return exists, err
}

func (tx *BundleTx) AddLesson(ctx context.Context, b PlaybookDelta) (bool, error) {
	if IsPositivePlaybookSection(b.Section) {
		return false, errors.New("positive lesson requires PromoteGain")
	}
	seen, err := bundleBulletExists(ctx, tx.conn, b, "", "")
	if err != nil || seen {
		return false, err
	}
	b.Action = "add"
	_, err = applyPlaybookDelta(ctx, tx.conn, 0, b, nowUTC())
	return err == nil, err
}

func (tx *BundleTx) AddExperience(ctx context.Context, e ExperienceEntry) (bool, error) {
	var exists bool
	if err := tx.conn.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM experience_entries WHERE id=?)`, e.ID).Scan(&exists); err != nil || exists {
		return false, err
	}
	err := putExperience(ctx, tx.conn, e)
	return err == nil, err
}

// An existing evidence ID owns at most one pair. A second independent measurement
// of the same contrast should share the pair and retain its own provenance.
func existingBundlePair(ctx context.Context, conn *sql.Conn, g GainPromotion) (id int64, seen bool, err error) {
	if err = conn.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM experience_provenance
		WHERE campaign_id=? AND evidence_id=? AND kind='pair')`, g.CampaignID, g.EvidenceID).Scan(&seen); err != nil || seen {
		return
	}
	p := g.Pair
	err = conn.QueryRowContext(ctx, `SELECT id FROM slow_fast_pairs
		WHERE campaign_id = ? AND active = 1 AND arch_tag = ? AND bottleneck_tag = ?
		AND before_slice = ? AND after_slice = ? AND diff_hunk = ? ORDER BY id LIMIT 1`,
		g.CampaignID, p.ArchTag, p.BottleneckTag, p.BeforeSlice, p.AfterSlice, p.DiffHunk).Scan(&id)
	if errors.Is(err, sql.ErrNoRows) {
		err = nil
	}
	return
}
