package memory

import (
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func evalNoteFormalGuard(rawNote string, state *verify.GuardState) (string, string) {
	fm, _ := splitFrontmatterFields(rawNote)
	wg := strings.TrimSpace(fm["when_guard"])
	bg := strings.TrimSpace(fm["boundary_guard"])
	if wg == "" && bg == "" {
		return verify.GuardConsistent, ""
	}
	if state == nil {
		sat, _, err := verify.ValidateEffectiveGuardLocal(wg, bg)
		if err != nil {
			return verify.GuardRefuted, fmt.Sprintf("invalid note guard: %v", err)
		}
		if !sat {
			return verify.GuardRefuted, "vacuous note guard"
		}
		return verify.GuardConsistent, ""
	}
	res, err := verify.EvalGuardLocal(verify.GuardEvalRequest{
		WhenGuard:     wg,
		BoundaryGuard: bg,
		State:         *state,
	})
	if err != nil {
		return verify.GuardRefuted, fmt.Sprintf("invalid note guard: %v", err)
	}
	if res.Disposition == verify.GuardRefuted {
		return verify.GuardRefuted, "refuted by formal guard predicate"
	}
	return res.Disposition, ""
}

func scoreNoteRecallHit(rawNote string, baseScore float64, st UsageStat, state *verify.GuardState) float64 {
	score := baseScore * utilityMultiplier(st)
	if disp, _ := evalNoteFormalGuard(rawNote, state); disp == verify.GuardEntailed {
		score *= 1.65
	}
	return score
}

func lessRankedNoteEntries(a, b rankedNoteEntry) bool {
	if a.entailed != b.entailed {
		return a.entailed
	}
	if a.net != b.net {
		return a.net > b.net
	}
	if a.usage != b.usage {
		return a.usage > b.usage
	}
	if a.signalTier != b.signalTier {
		return a.signalTier > b.signalTier
	}
	if a.verified != b.verified {
		return a.verified > b.verified
	}
	return a.name < b.name
}
