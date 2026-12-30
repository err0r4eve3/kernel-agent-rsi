package search

import (
	"context"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
)

func (r *optimizeRun) deviceSlotWrapper(cfg funnel.ScreenConfig) func(context.Context, func(context.Context) error) error {
	if r.sched == nil {
		return nil
	}
	return func(dctx context.Context, fn func(context.Context) error) error {
		_, serr := r.sched.Submit(dctx, scheduler.WorkItem{
			ID:         cfg.EpisodeID,
			CampaignID: r.campaignID,
			Kind:       scheduler.ResourceGPU,
			Slot:       fmt.Sprintf("slot-%d", cfg.DeviceIndex),
			Preflight:  r.preflightIDs,
			Execute:    fn,
		})
		if serr != nil && strings.Contains(serr.Error(), "preflight probe") {
			serr = hostGuardFault(serr)
		}
		return serr
	}
}
