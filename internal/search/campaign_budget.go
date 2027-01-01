package search

import (
	"context"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// CampaignBudget shows what is left. A nil maximum means no limit.
type CampaignBudget struct {
	SubmissionsUsed     int64  `json:"submissions_used"`
	MaxSubmissions      *int64 `json:"max_submissions,omitempty"`
	T0Exempted          int64  `json:"t0_exempted,omitempty"`
	FreeScorePromotions int64  `json:"free_score_promotions,omitempty"`
	FreeAblations       int64  `json:"free_ablations,omitempty"`
	GPUSecondsUsed      int64  `json:"gpu_seconds_used"`
	ConfirmGPUSeconds   int64  `json:"confirm_gpu_seconds,omitempty"`
	GPULockWaitSeconds  int64  `json:"gpu_lock_wait_seconds,omitempty"`
	MaxGPUSeconds       *int64 `json:"max_gpu_seconds,omitempty"`
	WallSecondsUsed     int64  `json:"wall_seconds_used"`
	RawWallSeconds      int64  `json:"raw_wall_seconds,omitempty"`
	MaxWallSeconds      *int64 `json:"max_wall_seconds,omitempty"`
	Exhausted           bool   `json:"exhausted"`
	TooLateToScore      bool   `json:"too_late_to_score,omitempty"` // less time is left than the fastest accepted score took
}

// Spent says that no new kernel can become the best candidate, so the campaign should be finished.
func (b CampaignBudget) Spent() bool { return b.Exhausted || b.TooLateToScore }

// Progress shows whether an agent is at work. It has a limit wherever the budget has one: a free score that is
// repeated after NOISY does not count, or a launcher would never see an idle agent.
func (b CampaignBudget) Progress() int64 { return b.SubmissionsUsed + b.FreeAblations }

func (o *openCampaign) budget(ctx context.Context) (CampaignBudget, error) {
	return o.budgetAt(ctx, "")
}

func (o *openCampaign) budgetAt(ctx context.Context, endAtUTC string) (CampaignBudget, error) {
	var u store.CampaignUsage
	var err error
	if strings.TrimSpace(endAtUTC) != "" {
		u, err = o.DB.GetCampaignUsageAt(ctx, o.ID, endAtUTC)
	} else {
		u, err = o.DB.GetCampaignUsage(ctx, o.ID)
	}
	if err != nil {
		return CampaignBudget{}, err
	}
	sec := func(ms *int64) *int64 {
		if ms == nil {
			return nil
		}
		v := *ms / 1000
		return &v
	}
	over := func(used int64, limit *int64) bool { return limit != nil && used >= *limit }
	reserve, err := o.scoreReserve(ctx)
	if err != nil {
		return CampaignBudget{}, err
	}
	c := o.contract
	confirmSec := u.ConfirmGPUMillis / 1000
	if u.ConfirmGPUMillis > 0 && confirmSec == 0 {
		confirmSec = 1
	}
	return CampaignBudget{
		SubmissionsUsed:     u.Submissions,
		MaxSubmissions:      c.MaxSubmissions,
		T0Exempted:          u.T0Exempted,
		FreeScorePromotions: u.FreeScorePromotions,
		FreeAblations:       u.FreeAblations,
		GPUSecondsUsed:      u.GPUMillis / 1000,
		ConfirmGPUSeconds:   confirmSec,
		GPULockWaitSeconds:  u.GPULockWaitMillis / 1000,
		MaxGPUSeconds:       sec(c.MaxGPUMillis),
		WallSecondsUsed:     u.WallMillis / 1000,
		RawWallSeconds:      u.RawWallMillis / 1000,
		MaxWallSeconds:      sec(c.MaxWallMillis),
		Exhausted:           over(u.Submissions, c.MaxSubmissions) || over(u.GPUMillis, c.MaxGPUMillis) || over(u.WallMillis, c.MaxWallMillis),
		TooLateToScore:      reserve.tooLate(),
	}, nil
}

// checkTimeBudget fails with ErrBudgetExhausted when the GPU time or the wall clock of the campaign is used up, and with
// the read error when the usage is unknown. liveSpans are the waits for the GPU lock that the ledger does not have yet.
func (o *openCampaign) checkTimeBudget(ctx context.Context, liveSpans []proc.TimeSpan) error {
	maxGPU, maxWall := o.contract.MaxGPUMillis, o.contract.MaxWallMillis
	if maxGPU == nil && maxWall == nil {
		return nil
	}
	u, err := o.DB.GetCampaignUsageWithLiveSpans(ctx, o.ID, "", liveSpans)
	if err != nil {
		return fmt.Errorf("read the usage of %s: %w", o.ID, err)
	}
	if maxGPU != nil && u.GPUMillis >= *maxGPU || maxWall != nil && u.WallMillis >= *maxWall {
		return fmt.Errorf("%w: GPU or wall-clock budget exhausted", store.ErrBudgetExhausted)
	}
	return nil
}
