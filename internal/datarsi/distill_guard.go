package datarsi

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func prepareDistillGuardLimits(cfg DistillConfig, session []verify.GuardedActionItem) rsi.HardwareLimits {
	gateLimits := cfg.Limits
	if cfg.OutDir != "" && len(gateLimits.ExistingGuards) == 0 {
		gateLimits.ExistingGuards = loadExistingCardGuards(cfg.OutDir)
	}
	gateLimits.ExistingGuards = append(slices.Clone(gateLimits.ExistingGuards), session...)
	return gateLimits
}

func recordSessionCardGuard(session *[]verify.GuardedActionItem, card rsi.CandidateCard) {
	if strings.TrimSpace(card.ActionKey) == "" && strings.TrimSpace(card.WhenGuard) == "" && strings.TrimSpace(card.BoundaryGuard) == "" {
		return
	}
	*session = append(*session, verify.GuardedActionItem{
		ID:            card.ID,
		WhenGuard:     card.WhenGuard,
		BoundaryGuard: card.BoundaryGuard,
		ActionKey:     card.ActionKey,
		Polarity:      card.Type,
	})
}

func inferDeterministicCardGuardFields(t Trajectory, pkt DistillEvidencePacket, op, arch string) (whenGuard, actionKey string) {
	canonArch := strings.ToLower(verify.CanonicalArchTag(arch))
	if canonArch == "" {
		canonArch = arch
	}
	opCls := verify.ClassifyOperatorClass(pkt.Operator+" "+op, t.DiffHunk)
	whenGuard = fmt.Sprintf("arch == '%s'", canonArch)
	if opCls != "" && opCls != "other" {
		whenGuard = fmt.Sprintf("arch == '%s' && op_class == '%s'", canonArch, opCls)
	}
	if tpl := strings.TrimSpace(t.TemplateHash); tpl != "" {
		actionKey = "tpl:" + strings.ToLower(tpl)
	}
	return whenGuard, actionKey
}

func buildCardWhenConditionsMap(c rsi.CandidateCard) map[string]any {
	wc := map[string]any{
		"when_narrow": c.WhenNarrow,
		"when_broad":  c.WhenBroad,
		"boundary":    c.Boundary,
	}
	if strings.TrimSpace(c.WhenGuard) != "" {
		wc["when_guard"] = c.WhenGuard
	}
	if strings.TrimSpace(c.BoundaryGuard) != "" {
		wc["boundary_guard"] = c.BoundaryGuard
	}
	if strings.TrimSpace(c.ActionKey) != "" {
		wc["action_key"] = c.ActionKey
	}
	return wc
}

func loadExistingCardGuards(dir string) []verify.GuardedActionItem {
	if dir == "" {
		return nil
	}
	ents, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []verify.GuardedActionItem
	for _, e := range ents {
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".json") {
			continue
		}
		raw, rerr := os.ReadFile(filepath.Join(dir, e.Name()))
		if rerr != nil {
			continue
		}
		var doc struct {
			WikiID         string `json:"wiki_id"`
			ID             string `json:"id"`
			Type           string `json:"type"`
			WhenGuard      string `json:"when_guard"`
			BoundaryGuard  string `json:"boundary_guard"`
			ActionKey      string `json:"action_key"`
			WhenConditions struct {
				WhenGuard     string `json:"when_guard"`
				BoundaryGuard string `json:"boundary_guard"`
				ActionKey     string `json:"action_key"`
			} `json:"when_conditions"`
		}
		if json.Unmarshal(raw, &doc) != nil {
			continue
		}
		wg := firstNonEmpty(doc.WhenConditions.WhenGuard, doc.WhenGuard)
		bg := firstNonEmpty(doc.WhenConditions.BoundaryGuard, doc.BoundaryGuard)
		ak := firstNonEmpty(doc.WhenConditions.ActionKey, doc.ActionKey)
		if wg == "" && bg == "" && ak == "" {
			continue
		}
		out = append(out, verify.GuardedActionItem{
			ID:            firstNonEmpty(doc.WikiID, doc.ID, e.Name()),
			WhenGuard:     wg,
			BoundaryGuard: bg,
			ActionKey:     ak,
			Polarity:      doc.Type,
		})
	}
	return out
}
