package store

import (
	"context"
	"database/sql"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func selectHeldOutPitfalls(raw []ExperienceEdge, heldOut map[string]bool, holdCanon string, excluded map[string]bool, maxPitfalls int) []ExperienceEdge {
	var out []ExperienceEdge
	for _, e := range raw {
		if heldOut[e.CampaignID] || (holdCanon != "" && e.CampaignID != "" && verify.CanonicalTaskName(e.CampaignID) == holdCanon) ||
			(e.EvidenceNodeID != "" && (excluded[e.EvidenceNodeID] || excluded["ep:"+e.EvidenceNodeID])) {
			continue
		}
		out = append(out, e)
		if maxPitfalls > 0 && len(out) >= maxPitfalls {
			break
		}
	}
	return out
}

func countRemainingUnknownArch(ctx context.Context, conn *sql.Conn) (int, error) {
	var remPB, remPairs, remTraj int
	if err := conn.QueryRowContext(ctx, `SELECT COUNT(*) FROM playbook_bullets WHERE content LIKE '%[unknown-arch]%'`).Scan(&remPB); err != nil {
		return 0, err
	}
	if err := conn.QueryRowContext(ctx, `SELECT COUNT(*) FROM slow_fast_pairs WHERE arch_tag = '' OR LOWER(arch_tag) IN ('unknown', 'unknown-arch')`).Scan(&remPairs); err != nil {
		return 0, err
	}
	if err := conn.QueryRowContext(ctx, `SELECT COUNT(*) FROM datarsi_trajectories WHERE arch_tag = '' OR LOWER(arch_tag) IN ('unknown', 'unknown-arch')`).Scan(&remTraj); err != nil {
		return 0, err
	}
	return remPB + remPairs + remTraj, nil
}
