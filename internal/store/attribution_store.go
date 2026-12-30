package store

import (
	"context"
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// AttributionSettlement is the decision of one submission about the experience that it used.
type AttributionSettlement struct {
	SubmissionID string
	CampaignID   string
	ContextRefs  []string // audit trail for a submission that was stored without one
	Playbook     []PlaybookDelta
	PairIDs      []int64
	CompiledOK   bool
	Gained       bool
	EffectsJSON  string // what the caller must still write outside this database
}

// PendingAttribution is a decision whose effects outside this database are not all confirmed. DeliveryID is
// unique across ledgers, so a file that several campaign roots share can recognize a repeated delivery.
type PendingAttribution struct {
	SubmissionID string
	DeliveryID   string
	EffectsJSON  string
}

// SettleAttribution stores the decision together with every counter that this database holds. A second call for
// the same submission changes nothing and returns false.
func (d *DB) SettleAttribution(ctx context.Context, s AttributionSettlement) (bool, error) {
	if strings.TrimSpace(s.SubmissionID) == "" {
		return false, errors.New("an attribution settlement needs its submission")
	}
	var nonce [12]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		return false, fmt.Errorf("attribution delivery id: %w", err)
	}
	created := false
	err := d.WithTx(ctx, func(conn *sql.Conn) error {
		ts := nowUTC()
		// A ledger from before schema 17 has settled submissions without a row here.
		res, err := conn.ExecContext(ctx, `
			INSERT INTO attribution_settlements (submission_id, campaign_id, delivery_id, effects_json, created_at)
			SELECT ?1, ?2, ?3, ?4, ?5
			WHERE NOT EXISTS (SELECT 1 FROM campaign_submissions WHERE id = ?1 AND settled_attribution_at <> '')
			ON CONFLICT(submission_id) DO NOTHING`,
			s.SubmissionID, s.CampaignID, hex.EncodeToString(nonce[:]), s.EffectsJSON, ts)
		if err != nil {
			return err
		}
		if n, err := res.RowsAffected(); err != nil || n == 0 {
			return err
		}
		if _, err := conn.ExecContext(ctx, `
			UPDATE campaign_submissions
			SET settled_attribution_at = ?,
			    injected_context_json = CASE WHEN injected_context_json IN ('', '[]') THEN ? ELSE injected_context_json END
			WHERE id = ?`, ts, marshalJSONArray(s.ContextRefs), s.SubmissionID); err != nil {
			return err
		}
		for i, id := range s.PairIDs {
			if id <= 0 || slices.Contains(s.PairIDs[:i], id) {
				continue
			}
			if err := recordPairOutcome(ctx, conn, id, s.CompiledOK, s.Gained); err != nil {
				return err
			}
		}
		for i, dl := range s.Playbook {
			if _, err := applyPlaybookDelta(ctx, conn, i, dl, ts); err != nil {
				return err
			}
		}
		created = true
		return nil
	})
	return created && err == nil, err
}

// PendingAttributions lists the decisions of a campaign that still wait for delivery, oldest first. A ledger
// older than schema 17 has none.
func (d *DB) PendingAttributions(ctx context.Context, campaignID string) ([]PendingAttribution, error) {
	if ok, err := d.hasTable(ctx, "attribution_settlements"); err != nil || !ok {
		return nil, err
	}
	rows, err := d.sql.QueryContext(ctx, `
		SELECT submission_id, delivery_id, effects_json FROM attribution_settlements
		WHERE campaign_id = ? AND delivered_at = '' ORDER BY rowid`, campaignID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []PendingAttribution
	for rows.Next() {
		var p PendingAttribution
		if err := rows.Scan(&p.SubmissionID, &p.DeliveryID, &p.EffectsJSON); err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

// ConfirmAttributionDelivery closes a pending decision and records the events that its delivery caused. When two
// processes delivered it, only the first one records them.
func (d *DB) ConfirmAttributionDelivery(ctx context.Context, deliveryID string, evs ...RSIEvent) error {
	return d.WithTx(ctx, func(conn *sql.Conn) error {
		res, err := conn.ExecContext(ctx, `UPDATE attribution_settlements SET delivered_at = ? WHERE delivery_id = ? AND delivered_at = ''`,
			nowUTC(), deliveryID)
		if err != nil {
			return err
		}
		if n, err := res.RowsAffected(); err != nil || n == 0 {
			return err
		}
		for _, ev := range evs {
			if err := InsertRSIEvent(ctx, conn, ev); err != nil {
				return err
			}
		}
		return nil
	})
}
