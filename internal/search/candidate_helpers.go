package search

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func extractCaseMetrics(verdicts []verify.VerdictResult) (lats map[int]float64, vmap map[int]string, base map[int]float64) {
	lats = make(map[int]float64)
	vmap = make(map[int]string)
	base = make(map[int]float64)
	for _, v := range verdicts {
		var cid int
		switch cv := v.Case.(type) {
		case float64:
			cid = int(cv)
		case int:
			cid = cv
		case json.Number:
			n, _ := cv.Int64()
			cid = int(n)
		default:
			if _, err := fmt.Sscanf(fmt.Sprintf("%v", cv), "%d", &cid); err != nil {
				continue
			}
		}
		vmap[cid] = v.Verdict
		if v.CandidateUs != nil && *v.CandidateUs > 0 {
			lats[cid] = *v.CandidateUs
		}
		if v.ControlUs != nil && *v.ControlUs > 0 {
			base[cid] = *v.ControlUs
		}
	}
	return lats, vmap, base
}

func checkSearchPatchGuard(parentSrc, candSrc string, prop ProposalResponse, cfg OptimizeConfig) string {
	if cfg.SkipT0 {
		return ""
	}
	if cfg.ForbidWholeFile && !prop.precheckedDraft && strings.TrimSpace(prop.CandidateSource) != "" {
		return "whole-file rewrite (candidate_source) is disabled; submit minimal SEARCH/REPLACE edits"
	}
	if cfg.MaxEdits > 0 && (len(prop.Edits)+len(prop.HashlineEdits)) > cfg.MaxEdits {
		return fmt.Sprintf("%d edits exceed limit of %d; keep each patch minimal", len(prop.Edits)+len(prop.HashlineEdits), cfg.MaxEdits)
	}
	if cfg.MaxReplaceBytes > 0 {
		total := 0
		for _, e := range prop.Edits {
			total += len(e.Replace)
		}
		for _, h := range prop.HashlineEdits {
			total += len(h.Content)
		}
		if total > cfg.MaxReplaceBytes {
			return fmt.Sprintf("replace text totals %d bytes, limit %d", total, cfg.MaxReplaceBytes)
		}
	}
	if msg := tools.CheckProtectedParamOverrides(prop.ParamOverrides, cfg.ProtectedPatterns); msg != "" {
		return msg
	}
	return tools.CheckProtectedDiff(parentSrc, candSrc, cfg.ProtectedPatterns)
}

func materializeProposal(parentSource, brokenSource string, prop ProposalResponse) (string, int, error) {
	if strings.TrimSpace(prop.CandidateSource) != "" {
		return prop.CandidateSource, 0, nil
	}
	applyAgainst := func(base string) (string, int, error) {
		cur := base
		repairs := 0
		var err error
		if len(prop.HashlineEdits) > 0 {
			cur, err = patch.ApplyHashlineEdits(cur, prop.HashlineEdits)
			if err != nil {
				return "", repairs, fmt.Errorf("hashline edit apply failed: %w", err)
			}
		}
		if len(prop.Edits) > 0 {
			next, eerr := patch.ApplyEdits(cur, prop.Edits)
			if eerr != nil {
				repairedOps, notes := patch.AutoRepairEdits(cur, prop.Edits)
				if len(notes) > 0 {
					if next2, eerr2 := patch.ApplyEdits(cur, repairedOps); eerr2 == nil {
						next = next2
						eerr = nil
						repairs += len(notes)
					}
				}
			}
			if eerr != nil {
				return "", repairs, fmt.Errorf("patch apply failed: %w", eerr)
			}
			cur = next
		}
		if len(prop.ParamOverrides) > 0 {
			cur, _, err = patch.ApplyParamOverrides(cur, prop.ParamOverrides)
			if err != nil {
				return "", repairs, fmt.Errorf("param override failed: %w", err)
			}
		}
		if strings.TrimSpace(cur) == "" {
			return "", repairs, fmt.Errorf("proposal produced empty source")
		}
		return cur, repairs, nil
	}
	var firstErr error
	for _, base := range repairBases(parentSource, brokenSource) {
		out, rep, err := applyAgainst(base)
		if err == nil {
			return out, rep, nil
		}
		if firstErr == nil {
			firstErr = err
		}
	}
	return "", 0, firstErr
}
func parseLineFromErr(msg string) []int {
	var ln int
	if idx := strings.Index(msg, "line "); idx >= 0 {
		if _, err := fmt.Sscanf(msg[idx+5:], "%d", &ln); err == nil && ln > 0 {
			return []int{ln}
		}
	}
	return nil
}

func isStageableVerdict(verdict string) bool {
	switch strings.ToUpper(strings.TrimSpace(verdict)) {
	case "INCORRECT", "INCORRECT_ORACLE", "CHECK_MEASUREMENT", "COMPILE_ERROR", "REJECTED_T0", "UNCHANGED_BINARY", "SANITIZER_ERROR", "SUSPICIOUS_TOO_FAST":
		return false
	default:
		return true
	}
}

func checkStagingResourceExpect(rd *verify.ResourceDiffReport, expect string) (ok bool, improved bool) {
	exp := strings.ToLower(strings.TrimSpace(expect))
	if rd == nil {
		return true, false
	}
	ldsDown := rd.DeltaSmemBytes < 0
	spillDown := rd.DeltaSpillBytes < 0
	regsDown := rd.DeltaRegs != nil && *rd.DeltaRegs < 0
	anyDown := ldsDown || spillDown || regsDown
	switch exp {
	case "":
		return true, anyDown
	case "lds_down":
		return ldsDown, ldsDown
	case "spill_down":
		return spillDown, spillDown
	case "regs_down":
		return regsDown, regsDown
	case "any_down":
		return anyDown, anyDown
	default:
		return true, anyDown
	}
}
