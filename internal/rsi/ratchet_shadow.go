package rsi

import (
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ShadowDelta bounds the chance that the betting test ever raises a false alarm on one card, however often it looks.
const ShadowDelta = 0.05

// RatchetShadow is the verdict of the anytime-valid betting test on one card. It is recorded next to the verdict of
// RatchetEvict for comparison and never evicts a card.
type RatchetShadow struct {
	// Trials can be lower than the trials of the card, because cards counted before the shadow have no outcome order.
	Trials int     `json:"trials"`
	EAlarm float64 `json:"e_alarm"`
	// WouldEvict reports that the evidence against the card reached 1/ShadowDelta at some trial.
	WouldEvict bool `json:"would_evict"`
	// Unavailable tells why there is no verdict.
	Unavailable string `json:"unavailable,omitempty"`
}

// AddOutcome counts one trial and keeps its place in the order, which the betting test needs.
func (it *RatchetItem) AddOutcome(passed bool) {
	it.Trials++
	if passed {
		it.Passes++
		it.Outcomes += "1"
	} else {
		it.Outcomes += "0"
	}
}

// UpdateShadow tests the hypothesis that the card fails at most as often as RatchetEvict tolerates, so that both
// verdicts answer the same question.
func (it *RatchetItem) UpdateShadow(vc *verify.Client) {
	it.Shadow = &RatchetShadow{Trials: len(it.Outcomes)}
	losses := make([]float64, len(it.Outcomes))
	for i, c := range it.Outcomes {
		if c == '0' {
			losses[i] = 1
		}
	}
	res, err := vc.MonitorLoss(losses, (1+DefaultRatchetEvictMargin)/2, ShadowDelta)
	if err != nil {
		it.Shadow.Unavailable = verify.ClipHead(err.Error(), 200)
		return
	}
	it.Shadow.EAlarm, it.Shadow.WouldEvict = res.EAlarm, res.Alarmed
}
