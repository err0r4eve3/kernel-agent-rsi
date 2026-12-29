package store

import (
	"context"
	"database/sql"
	"fmt"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

func getUsage(ctx context.Context, q rowQuerier, c CampaignContract) (CampaignUsage, error) {
	return getUsageWithOpts(ctx, q, c, "", nil)
}

func getUsageWithOpts(ctx context.Context, q rowQuerier, c CampaignContract, endAtUTC string, liveSpans []proc.TimeSpan) (CampaignUsage, error) {
	p := queryTableHasCols(ctx, q)
	zCol, pZCol, qCol := "0", "0", "0"
	if p.zeroGPUT0 {
		zCol, pZCol = "zero_gpu_t0", "p.zero_gpu_t0"
	}
	if p.quotaExempt {
		qCol = "quota_exempt"
	}
	var u CampaignUsage
	var gpuSubs, freeScore, t0Total, ablations int64
	query := fmt.Sprintf(`
		SELECT
			COALESCE(SUM(CASE
				WHEN state NOT IN ('infra', 'void') AND %s = 0 THEN 1
				ELSE 0
			END), 0),
			COALESCE(SUM(CASE
				WHEN purpose = 'score'
				 AND state NOT IN ('infra', 'void')
				 AND %s = 0
				 AND (
					%s = 1
					OR EXISTS (
						SELECT 1 FROM campaign_submissions p
						WHERE p.campaign_id = campaign_submissions.campaign_id
						  AND p.source_sha256 = campaign_submissions.source_sha256
						  AND p.purpose = 'quick'
						  AND p.state NOT IN ('infra', 'void')
						  AND %s = 0
					)
				 ) THEN 1
				ELSE 0
			END), 0),
			COALESCE(SUM(CASE
				WHEN state NOT IN ('infra', 'void') AND %s = 1 THEN 1
				ELSE 0
			END), 0),
			COALESCE(SUM(CASE
				WHEN purpose = 'ablate' AND state NOT IN ('infra', 'void') AND %s = 0 THEN 1
				ELSE 0
			END), 0),
			COALESCE(SUM(CASE WHEN state <> 'infra' THEN gpu_ms ELSE 0 END), 0)
		FROM campaign_submissions
		WHERE campaign_id = ? AND purpose <> 'confirm'`, zCol, zCol, qCol, pZCol, zCol, zCol)
	err := q.QueryRowContext(ctx, query, c.CampaignID).
		Scan(&gpuSubs, &freeScore, &t0Total, &ablations, &u.GPUMillis)
	if err != nil {
		return u, err
	}
	if cerr := q.QueryRowContext(ctx, `
		SELECT COALESCE(SUM(CASE WHEN state <> 'infra' THEN gpu_ms ELSE 0 END), 0)
		FROM campaign_submissions
		WHERE campaign_id = ? AND purpose = 'confirm'`, c.CampaignID).Scan(&u.ConfirmGPUMillis); cerr != nil {
		return u, cerr
	}

	var lockSpans []proc.TimeSpan
	coveredSubs := make(map[string]bool)
	var legacyScalarWaitMs int64

	var hasSched int
	if err := q.QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'scheduler_jobs'`).Scan(&hasSched); err == nil && hasSched > 0 {
		var meteredGPUMs int64
		if err := q.QueryRowContext(ctx, `
			SELECT COALESCE(SUM(duration_ms), 0)
			FROM scheduler_jobs
			WHERE campaign_id = ? AND slot IN (?, ?)`,
			c.CampaignID, SweepGPUMeterSlot, ProfileGPUMeterSlot,
		).Scan(&meteredGPUMs); err != nil {
			return u, err
		}
		u.GPUMillis += meteredGPUMs

		rows, rerr := q.QueryContext(ctx, `
			SELECT preflight_status, error_text, duration_ms, created_at, updated_at
			FROM scheduler_jobs
			WHERE campaign_id = ? AND kind = 'gpu' AND slot = ?`,
			c.CampaignID, GPULockWaitMeterSlot,
		)
		if rerr != nil {
			return u, rerr
		}
		for rows.Next() {
			var pf, owner, cAt, uAt string
			var durMs int64
			if serr := rows.Scan(&pf, &owner, &durMs, &cAt, &uAt); serr != nil {
				_ = rows.Close()
				return u, serr
			}
			if pf == LockWaitSpanPreflight {
				if oid := strings.TrimSpace(owner); oid != "" {
					coveredSubs[oid] = true
				}
				t0, e0 := time.Parse(time.RFC3339Nano, cAt)
				t1, e1 := time.Parse(time.RFC3339Nano, uAt)
				if e0 == nil && e1 == nil && t1.After(t0) {
					lockSpans = append(lockSpans, proc.TimeSpan{Start: t0, End: t1})
					continue
				}
			}
			if durMs > 0 {
				legacyScalarWaitMs += durMs
			}
		}
		if rerr := rows.Err(); rerr != nil {
			_ = rows.Close()
			return u, rerr
		}
		_ = rows.Close()
	}

	if p.gpuLockWait {
		subRows, serr := q.QueryContext(ctx, `
			SELECT id, gpu_lock_wait_ms
			FROM campaign_submissions
			WHERE campaign_id = ? AND purpose <> 'confirm' AND gpu_lock_wait_ms > 0`,
			c.CampaignID,
		)
		if serr != nil {
			return u, serr
		}
		for subRows.Next() {
			var sid string
			var waitMs int64
			if scErr := subRows.Scan(&sid, &waitMs); scErr != nil {
				_ = subRows.Close()
				return u, scErr
			}
			if !coveredSubs[sid] && waitMs > 0 {
				legacyScalarWaitMs += waitMs
			}
		}
		if scErr := subRows.Err(); scErr != nil {
			_ = subRows.Close()
			return u, scErr
		}
		_ = subRows.Close()
	}

	u.FreeScorePromotions = freeScore
	u.T0Exempted = min(t0Total, MaxExemptT0Rejects)
	t0Charged := max(int64(0), t0Total-MaxExemptT0Rejects)
	u.FreeAblations = min(ablations, MaxFreeAblations)
	u.Submissions = max(int64(0), gpuSubs-freeScore-u.FreeAblations) + t0Charged

	start, err := time.Parse(time.RFC3339Nano, c.StartedAt)
	if err != nil {
		return u, fmt.Errorf("campaign start time: %w", err)
	}
	endTime := time.Now().UTC()
	if strings.TrimSpace(endAtUTC) != "" {
		if parsedEnd, perr := time.Parse(time.RFC3339Nano, strings.TrimSpace(endAtUTC)); perr == nil {
			endTime = parsedEnd
		}
	} else {
		var closedAt sql.NullString
		if err := q.QueryRowContext(ctx, `SELECT closed_at FROM campaigns WHERE id = ?`, c.CampaignID).Scan(&closedAt); err == nil && closedAt.Valid && closedAt.String != "" {
			if closedTime, perr := time.Parse(time.RFC3339Nano, closedAt.String); perr == nil {
				endTime = closedTime
			}
		}
	}
	if len(liveSpans) > 0 {
		lockSpans = append(lockSpans, liveSpans...)
	}
	u.RawWallMillis = max(int64(0), endTime.Sub(start).Milliseconds())
	u.GPULockWaitMillis = proc.MergeTimeSpansMillis(lockSpans, start, endTime) + legacyScalarWaitMs
	u.WallMillis = max(int64(0), u.RawWallMillis-u.GPULockWaitMillis)
	return u, nil
}

// GetCampaignUsage returns what the campaign has spent.
func (d *DB) GetCampaignUsage(ctx context.Context, campaignID string) (CampaignUsage, error) {
	return d.GetCampaignUsageWithLiveSpans(ctx, campaignID, "", nil)
}

// GetCampaignUsageAt returns campaign usage frozen at a specific RFC3339Nano timestamp
// (used when sealing report.json right before persisting closed_at).
func (d *DB) GetCampaignUsageAt(ctx context.Context, campaignID, endAtUTC string) (CampaignUsage, error) {
	return d.GetCampaignUsageWithLiveSpans(ctx, campaignID, endAtUTC, nil)
}

// GetCampaignUsageWithLiveSpans returns campaign usage while merging additional in-progress
// LockSlot wait intervals into the interval union without persisting them prematurely.
func (d *DB) GetCampaignUsageWithLiveSpans(ctx context.Context, campaignID, endAtUTC string, liveSpans []proc.TimeSpan) (CampaignUsage, error) {
	c, err := d.GetCampaignContract(ctx, campaignID)
	if err != nil {
		return CampaignUsage{}, err
	}
	return getUsageWithOpts(ctx, d.sql, c, endAtUTC, liveSpans)
}
