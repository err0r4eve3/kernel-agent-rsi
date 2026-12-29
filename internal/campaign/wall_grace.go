package campaign

import (
	"context"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// ScoreWallCompletionGrace bounds how long an already-screened promoted or pre-finish score
// evaluation may run past MaxWallMillis and MaxGPUMillis so near-deadline quick winners finish
// scoring without allowing hung kernels to block workers indefinitely.
const ScoreWallCompletionGrace = 10 * time.Minute

func (l *Ledger) submissionTimeLeft(ctx context.Context, c store.CampaignContract, s store.Submission) (time.Duration, bool, error) {
	if !s.HasWallCompletionGrace() {
		return l.TimeLeft(ctx, c, s.Purpose)
	}
	if c.MaxGPUMillis == nil && c.MaxWallMillis == nil {
		return 0, false, nil
	}
	u, err := l.DB.GetCampaignUsage(ctx, l.ID)
	if err != nil {
		return 0, false, err
	}
	graceMs := ScoreWallCompletionGrace.Milliseconds()
	ms := int64(1) << 53
	if c.MaxGPUMillis != nil {
		ms = min(ms, max(*c.MaxGPUMillis-u.GPUMillis, graceMs))
	}
	if c.MaxWallMillis != nil {
		ms = min(ms, max(*c.MaxWallMillis-u.WallMillis, graceMs))
	}
	return time.Duration(min(ms, int64(365*24*time.Hour/time.Millisecond))) * time.Millisecond, true, nil
}
