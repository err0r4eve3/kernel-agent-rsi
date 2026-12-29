package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
)

const (
	provenancePair   = "pair"
	provenanceEdge   = "edge"
	provenanceBullet = "bullet"
)

// GainPromotion is one verified gain on its way into the long-term experience. EvidenceID names the
// submission, candidate or episode that measured it. PromoteGain is the only way to write a positive pair,
// gain edge or win bullet (arch_lint A10), so that every one of them can be withdrawn by its evidence.
type GainPromotion struct {
	CampaignID string
	EvidenceID string
	Pair       SlowFastPair
	SkipPair   bool // the same contrast is stored already; the evidence is linked to it
	PairOnly   bool // an import: write no edge and no bullets, and nothing at all when the pair is refused
	WinsOnly   bool // an import of win bullets without their contrast: write no pair and no edge
	Strategy   string
	Bullets    []PlaybookDelta
}

// GainPromotionResult says what PromoteGain wrote. Reason explains a refusal of the gain or of its pair.
type GainPromotionResult struct {
	Promoted  bool   `json:"Promoted"`
	PairAdded bool   `json:"PairAdded"`
	PairID    int64  `json:"PairID"`
	EdgeAdded bool   `json:"EdgeAdded"`
	Bullets   int    `json:"Bullets"`
	Reason    string `json:"Reason"`
}

// GainGate reports whether a campaign may contribute positive experience. A campaign with a contract must be
// closed with a champion whose newest close-gate review passed. Without a contract there is no closing step,
// and the caller vouches for its own re-test.
func (d *DB) GainGate(ctx context.Context, campaignID string) (ok bool, reason string, err error) {
	ok, _, reason, err = gainGate(ctx, d.sql, campaignID)
	return ok, reason, err
}

func gainGate(ctx context.Context, q rowQuerier, campaignID string) (ok bool, reviewed bool, reason string, err error) {
	var contracts int
	if err := q.QueryRowContext(ctx, `SELECT COUNT(*) FROM campaign_contracts WHERE campaign_id = ?`, campaignID).Scan(&contracts); err != nil {
		return false, false, "", err
	}
	if contracts == 0 {
		return true, false, "", nil
	}
	var state string
	var champion sql.NullString
	if err := q.QueryRowContext(ctx, `SELECT state, champion_node_id FROM campaigns WHERE id = ?`, campaignID).Scan(&state, &champion); err != nil {
		return false, false, "", err
	}
	if state != "closed" {
		return false, false, "campaign is " + state + ", not closed", nil
	}
	if champion.String == "" {
		return false, false, "campaign closed without a champion", nil
	}
	review, err := latestCloseGateClaim(ctx, q, campaignID, "")
	if err != nil {
		return false, false, "", err
	}
	if !review.Confirms(champion.String) {
		return false, false, "no matching positive closing review for champion " + champion.String, nil
	}
	// A matching review cannot stand in for the latest completed re-test.
	var raw string
	err = q.QueryRowContext(ctx, `SELECT result_json FROM campaign_submissions
 WHERE campaign_id=? AND purpose=? AND state=? ORDER BY seq DESC LIMIT 1`, campaignID, PurposeConfirm, SubmissionDone).Scan(&raw)
	if err != nil && !errors.Is(err, sql.ErrNoRows) {
		return false, false, "", err
	}
	var retest struct {
		Verdict  string `json:"verdict"`
		Champion string `json:"champion"`
	}
	if err != nil || json.Unmarshal([]byte(raw), &retest) != nil || retest.Verdict != "CONFIRMED" || !review.Confirms(retest.Champion) {
		return false, false, "latest completed re-test does not confirm champion " + champion.String, nil
	}
	return true, true, "", nil
}

// PromoteGain writes one verified gain in a single transaction, or nothing when GainGate refuses the campaign.
// The same evidence is promoted only once.
func (d *DB) PromoteGain(ctx context.Context, g GainPromotion) (GainPromotionResult, error) {
	var res GainPromotionResult
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		var err error
		res, err = promoteGain(ctx, conn, g, false)
		return err
	})
	return res, err
}

// A bundle may carry only part of an evidence record (e.g. global bullets without local ones).
// Merge each missing item separately, without treating it as a new observation.
func promoteGain(ctx context.Context, conn *sql.Conn, g GainPromotion, importing bool) (GainPromotionResult, error) {
	var res GainPromotionResult
	if strings.TrimSpace(g.CampaignID) == "" || strings.TrimSpace(g.EvidenceID) == "" {
		return res, errors.New("a promoted gain needs a campaign and an evidence id")
	}
	err := func() error {
		ok, reviewed, reason, err := gainGate(ctx, conn, g.CampaignID)
		if err != nil || !ok {
			res.Reason = reason
			return err
		}
		record := func(kind, item string) error {
			_, err := conn.ExecContext(ctx, `
				INSERT INTO experience_provenance (campaign_id, evidence_id, kind, item_id, created_at) VALUES (?, ?, ?, ?, ?)
				ON CONFLICT(campaign_id, evidence_id, kind, item_id) DO UPDATE SET revoked_at = ''`,
				g.CampaignID, g.EvidenceID, kind, item, nowUTC())
			return err
		}
		var live, withdrawn bool
		if err := conn.QueryRowContext(ctx, `
			SELECT COUNT(*) FILTER (WHERE revoked_at = '') > 0, COUNT(*) FILTER (WHERE revoked_at <> '') > 0
			FROM experience_provenance WHERE campaign_id = ? AND evidence_id = ?`,
			g.CampaignID, g.EvidenceID).Scan(&live, &withdrawn); err != nil {
			return err
		}
		switch {
		case importing && withdrawn:
			res.Reason = "withdrawn evidence"
			return nil
		case !importing && live:
			res.Reason = "already promoted"
			return nil
		case g.WinsOnly:
			for i, b := range g.Bullets {
				if importing {
					seen, err := bundleBulletExists(ctx, conn, b, g.CampaignID, g.EvidenceID)
					if err != nil {
						return err
					}
					if seen {
						continue
					}
				}
				b.Action, b.CampaignID, b.SubmissionID = "add", g.CampaignID, ""
				bid, err := applyPlaybookDelta(ctx, conn, i, b, nowUTC())
				if err != nil {
					return err
				}
				if err := record(provenanceBullet, bid); err != nil {
					return err
				}
				res.Bullets++ // one that was withdrawn here stays inactive: an import is no new evidence
			}
			res.Promoted = res.Bullets > 0
			return nil
		case !g.Pair.Verified:
			res.Reason = "unverified candidate rejected"
			return nil
		case g.Pair.AnomalyAudit && !reviewed:
			res.Reason = "blocked by >10x anomaly speedup audit"
			return nil
		}
		p := g.Pair
		p.CampaignID = g.CampaignID
		if reviewed {
			// Fresh confirmation re-testing and close-gate review already cleared the soft >10x audit flag.
			p.AnomalyAudit = false
		}
		if importing && pairRefusal(p) == "" {
			id, seen, err := existingBundlePair(ctx, conn, g)
			if err != nil || seen {
				return err
			}
			if id != 0 {
				return record(provenancePair, strconv.FormatInt(id, 10))
			}
		}
		if g.SkipPair {
			var id int64
			err := conn.QueryRowContext(ctx, `
				SELECT id FROM slow_fast_pairs
				WHERE campaign_id = ? AND active = 1 AND TRIM(before_slice) = TRIM(?) AND TRIM(after_slice) = TRIM(?) AND TRIM(diff_hunk) = TRIM(?)
				ORDER BY id LIMIT 1`, g.CampaignID, g.Pair.BeforeSlice, g.Pair.AfterSlice, g.Pair.DiffHunk).Scan(&id)
			if err != nil && !errors.Is(err, sql.ErrNoRows) {
				return err
			}
			if err == nil && pairRefusal(p) == "" {
				if err := record(provenancePair, strconv.FormatInt(id, 10)); err != nil {
					return err
				}
			}
		} else {
			if res.Reason = pairRefusal(p); res.Reason == "" {
				id, err := insertSlowFastPair(ctx, conn, p)
				if err != nil {
					return err
				}
				if err := record(provenancePair, strconv.FormatInt(id, 10)); err != nil {
					return err
				}
				res.PairAdded, res.PairID = true, id
			}
		}
		if g.PairOnly {
			res.Promoted = res.PairAdded
			return nil
		}
		// An edge from before provenance was recorded is taken over, not written again.
		var id int64
		err = conn.QueryRowContext(ctx, `SELECT id FROM experience_edges WHERE campaign_id = ? AND evidence_node_id = ? AND outcome = 'gain' ORDER BY id LIMIT 1`,
			g.CampaignID, g.EvidenceID).Scan(&id)
		if errors.Is(err, sql.ErrNoRows) {
			id, err = insertExperienceEdge(ctx, conn, ExperienceEdge{
				CampaignID: g.CampaignID, BottleneckTag: g.Pair.BottleneckTag, Strategy: g.Strategy,
				Outcome: "gain", SOLDelta: g.Pair.SOLDelta, EvidenceNodeID: g.EvidenceID,
			})
		}
		if err != nil {
			return err
		}
		if err := record(provenanceEdge, strconv.FormatInt(id, 10)); err != nil {
			return err
		}
		res.EdgeAdded = true
		for i, b := range g.Bullets {
			b.Action, b.CampaignID = "add", g.CampaignID
			if b.SubmissionID == "" {
				b.SubmissionID = g.EvidenceID
			}
			bid, err := applyPlaybookDelta(ctx, conn, i, b, nowUTC())
			if err != nil {
				return err
			}
			// A bullet that was withdrawn with its evidence comes back with new evidence.
			if _, err := conn.ExecContext(ctx, `UPDATE playbook_bullets SET active = 1 WHERE id = ? AND helpful_count > harmful_count`, bid); err != nil {
				return err
			}
			if err := record(provenanceBullet, bid); err != nil {
				return err
			}
			res.Bullets++
		}
		res.Promoted = true
		return nil
	}()
	return res, err
}

// ownLegacyBullet selects the bullets from before provenance was recorded that campaign ?1 wrote. A win was
// written to the scope of its campaign and copied to the global scope. The last_* columns do not tell the
// writer, since every campaign that cites a bullet overwrites them.
const ownLegacyBullet = `content_hash IN (SELECT content_hash FROM playbook_bullets WHERE scope = ?1 AND section IN ('win', 'verified-evidence'))`

// StaleGain is evidence that no longer supports a gain. The slices find a pair from before provenance was recorded.
type StaleGain struct {
	EvidenceID, SubmissionID          string
	BeforeSlice, AfterSlice, DiffHunk string
}

// RevokeGains withdraws what the given evidence of a campaign was promoted to. When GainGate refuses the
// campaign, it withdraws all its gains.
func (d *DB) RevokeGains(ctx context.Context, campaignID string, stale []StaleGain) error {
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		ok, _, _, err := gainGate(ctx, conn, campaignID)
		if err != nil {
			return err
		}
		if !ok {
			return revokeRejectedCampaign(ctx, conn, campaignID)
		}
		if len(stale) == 0 {
			return nil
		}
		ids := make(map[string]bool, len(stale))
		for _, g := range stale {
			ids[g.EvidenceID] = true
		}
		if err := revokeGains(ctx, conn, campaignID, ids); err != nil {
			return err
		}
		for _, g := range stale {
			if _, err := conn.ExecContext(ctx, `DELETE FROM experience_edges WHERE campaign_id = ? AND evidence_node_id = ? AND outcome = 'gain'`,
				campaignID, g.EvidenceID); err != nil {
				return err
			}
			if g.AfterSlice != "" || g.DiffHunk != "" {
				if _, err := conn.ExecContext(ctx, `
					UPDATE slow_fast_pairs SET active = 0
					WHERE campaign_id = ? AND TRIM(before_slice) = TRIM(?) AND TRIM(after_slice) = TRIM(?) AND TRIM(diff_hunk) = TRIM(?)
					  AND NOT EXISTS (SELECT 1 FROM experience_provenance WHERE kind = 'pair' AND item_id = CAST(slow_fast_pairs.id AS TEXT) AND revoked_at = '')`,
					campaignID, g.BeforeSlice, g.AfterSlice, g.DiffHunk); err != nil {
					return err
				}
			}
			if _, err := conn.ExecContext(ctx, `
				UPDATE playbook_bullets SET active = 0
				WHERE last_campaign_id = ?1 AND last_submission_id IN (?2, ?3) AND last_submission_id <> '' AND section IN ('win', 'verified-evidence')
				  AND `+ownLegacyBullet+`
				  AND NOT EXISTS (SELECT 1 FROM experience_provenance WHERE kind = 'bullet' AND item_id = playbook_bullets.id AND revoked_at = '')`,
				campaignID, g.EvidenceID, g.SubmissionID); err != nil {
				return err
			}
		}
		return nil
	})
}

// revokeGains withdraws the promoted items whose evidence is in only, or all of them when only is nil.
func revokeGains(ctx context.Context, conn *sql.Conn, campaignID string, only map[string]bool) error {
	rows, err := conn.QueryContext(ctx, `
		SELECT evidence_id, kind, item_id FROM experience_provenance WHERE campaign_id = ? AND revoked_at = ''`, campaignID)
	if err != nil {
		return err
	}
	type item struct{ evidence, kind, id string }
	var items []item
	for rows.Next() {
		var it item
		if err := rows.Scan(&it.evidence, &it.kind, &it.id); err != nil {
			_ = rows.Close()
			return err
		}
		if only == nil || only[it.evidence] {
			items = append(items, it)
		}
	}
	if err := errors.Join(rows.Err(), rows.Close()); err != nil {
		return err
	}
	now := nowUTC()
	exec := func(query string, args ...any) error {
		_, err := conn.ExecContext(ctx, query, args...)
		return err
	}
	for _, it := range items {
		if err := exec(`UPDATE experience_provenance SET revoked_at = ? WHERE campaign_id = ? AND evidence_id = ? AND kind = ? AND item_id = ?`,
			now, campaignID, it.evidence, it.kind, it.id); err != nil {
			return err
		}
		switch it.kind {
		case provenancePair:
			err = exec(`
				UPDATE slow_fast_pairs SET active = 0 WHERE id = ?1
				AND NOT EXISTS (SELECT 1 FROM experience_provenance WHERE kind = 'pair' AND item_id = ?1 AND revoked_at = '')`, it.id)
		case provenanceEdge:
			err = exec(`DELETE FROM experience_edges WHERE id = ? AND outcome = 'gain'`, it.id)
		case provenanceBullet:
			// Several gains can stand behind one bullet, as behind one pair; it goes with the last of them.
			err = exec(`
				UPDATE playbook_bullets SET helpful_count = MAX(helpful_count - 1, 0), updated_at = ?,
					active = CASE WHEN EXISTS (
						SELECT 1 FROM experience_provenance WHERE kind = 'bullet' AND item_id = playbook_bullets.id AND revoked_at = ''
					) THEN active ELSE 0 END
				WHERE id = ?`, now, it.id)
			if err == nil {
				err = exec(`
					UPDATE playbook_bullets SET active = 0, updated_at = ?
					WHERE section = 'provisional' AND last_submission_id = ?
					  AND EXISTS (SELECT 1 FROM playbook_bullets src WHERE src.id = ? AND src.active = 0)`,
					now, "src:"+it.id, it.id)
			}
		}
		if err != nil {
			return fmt.Errorf("withdraw %s %s of %s: %w", it.kind, it.id, it.evidence, err)
		}
	}
	return nil
}

// revokeRejectedCampaign withdraws everything positive that a campaign with a contract contributed, including
// rows from before provenance was recorded.
func revokeRejectedCampaign(ctx context.Context, conn *sql.Conn, campaignID string) error {
	if err := revokeGains(ctx, conn, campaignID, nil); err != nil {
		return err
	}
	for _, q := range []string{
		`UPDATE slow_fast_pairs SET active = 0 WHERE campaign_id = ?1`,
		`DELETE FROM experience_edges WHERE campaign_id = ?1 AND outcome = 'gain'`,
		`UPDATE playbook_bullets SET active = 0
			WHERE (section IN ('win', 'verified-evidence') AND ` + ownLegacyBullet + ` OR content LIKE 'Verified gain [%' AND instr(content, '(' || ?1 || '-s') > 0)
			AND NOT EXISTS (SELECT 1 FROM experience_provenance WHERE kind = 'bullet' AND item_id = playbook_bullets.id AND revoked_at = '')`,
		`UPDATE playbook_bullets SET active = 0 WHERE section = 'provisional' AND last_campaign_id = ?1`,
	} {
		if _, err := conn.ExecContext(ctx, q, campaignID); err != nil {
			return err
		}
	}
	return nil
}

// SettlePairRetrieval scores a recalled pair with the outcome of the submission that was shown it. Each
// submission scores a pair once, whoever reports it first.
func (d *DB) SettlePairRetrieval(ctx context.Context, submissionID string, pairID int64, compiledOK, gained bool) error {
	if pairID <= 0 {
		return nil
	}
	if strings.TrimSpace(submissionID) == "" {
		return errors.New("a pair outcome needs the submission that used the pair")
	}
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		var settled bool
		if err := conn.QueryRowContext(ctx, `SELECT EXISTS (SELECT 1 FROM pair_settlements WHERE submission_id = ? AND pair_id = ?)`,
			submissionID, pairID).Scan(&settled); err != nil || settled {
			return err
		}
		if _, err := conn.ExecContext(ctx, `INSERT INTO pair_settlements (submission_id, pair_id, settled_at) VALUES (?, ?, ?)`,
			submissionID, pairID, nowUTC()); err != nil {
			return err
		}
		return recordPairOutcome(ctx, conn, pairID, compiledOK, gained)
	})
}
