package kb

import (
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func evalCardGuard(c Card, state *verify.GuardState) string {
	wg := strings.TrimSpace(c.WhenGuard)
	bg := strings.TrimSpace(c.BoundaryGuard)
	if wg == "" && bg == "" {
		return verify.GuardConsistent
	}
	if state == nil {
		sat, _, err := verify.ValidateEffectiveGuardLocal(wg, bg)
		if err != nil || !sat {
			return verify.GuardRefuted
		}
		return verify.GuardConsistent
	}
	res, err := verify.EvalGuardLocal(verify.GuardEvalRequest{
		WhenGuard:     wg,
		BoundaryGuard: bg,
		State:         *state,
	})
	if err != nil || res.Disposition == verify.GuardRefuted {
		return verify.GuardRefuted
	}
	return res.Disposition
}

func adjustBM25WithCardGuard(bm25 float64, disp string, c Card) float64 {
	reactive := disp == verify.GuardEntailed && verify.GuardMentionsReactiveVar(c.WhenGuard)
	if bm25 == 0 && reactive {
		bm25 = 2.5
	}
	if bm25 > 0 {
		if reactive {
			bm25 *= 1.80
		} else if disp == verify.GuardEntailed {
			bm25 *= 1.15
		}
	}
	return bm25
}

func cardEligibleForEcosystemSlot(card Card, ok bool, heldOut func(Card) bool, opts SearchOptions) bool {
	if !ok || heldOut(card) || !cardMatchesStrictScope(card, opts) {
		return false
	}
	return evalCardGuard(card, opts.GuardState) != verify.GuardRefuted
}

func cardPassesSearchPrefilters(c Card, effWave, queryLow string, qset map[string]bool, opts SearchOptions) (string, bool) {
	if !cardMatchesWaveMode(c, effWave) || !cardMatchesTypes(c, opts.CardTypes) || !cardPassesSignalVeto(c, queryLow, qset, opts.ActiveSignals) {
		return "", false
	}
	disp := evalCardGuard(c, opts.GuardState)
	return disp, disp != verify.GuardRefuted
}

func applyMarkdownStringField(card *Card, line string) bool {
	k, v, ok := strings.Cut(line, ":")
	if !ok {
		return false
	}
	val := strings.TrimSpace(v)
	switch strings.ToLower(strings.TrimSpace(k)) {
	case "id":
		card.ID = val
	case "title":
		card.Title = val
	case "backend":
		card.Backend = val
	case "card_type":
		card.CardType = val
	case "status":
		card.Status = val
	case "when_narrow":
		card.WhenNarrow = val
	case "when_broad":
		card.WhenBroad = val
	case "summary":
		card.Summary = val
	case "failure_category":
		card.FailureCategory = val
	case "toolchain":
		card.Toolchain = val
	case "boundary":
		card.Boundary = verify.UnquoteOuter(v)
	case "when_guard":
		card.WhenGuard = verify.UnquoteOuter(v)
	case "boundary_guard":
		card.BoundaryGuard = verify.UnquoteOuter(v)
	case "action_key":
		card.ActionKey = verify.UnquoteOuter(v)
	default:
		return false
	}
	return true
}
