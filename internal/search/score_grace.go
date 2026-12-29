package search

import (
	"context"
	"fmt"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func (o *openCampaign) checkScoreReserveGate(ctx context.Context, purpose, candSHA, parentSHA string, cases []int, gateSig string, iopts submitInternalOpts) error {
	if purpose != campaign.PurposeScore {
		return nil
	}
	if iopts.exemptReason == store.ExemptAutoPromoteQuick ||
		(iopts.quotaExempt && (iopts.exemptReason == store.ExemptPreFinishQuick ||
			iopts.exemptReason == store.ExemptPreFinishSynth ||
			iopts.exemptReason == store.ExemptAutoBucketSynth)) {
		return nil
	}
	reserve, err := o.scoreReserve(ctx)
	if err != nil {
		return err
	}
	if reserve.tooLate() && !o.hasScoreForRequest(ctx, candSHA, parentSHA, cases, gateSig) {
		return fmt.Errorf("%w: %s", store.ErrBudgetExhausted, o.tooLateStep(reserve))
	}
	return nil
}
