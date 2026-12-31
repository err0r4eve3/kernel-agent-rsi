package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ProposalResponse represents one candidate kernel submission or surgical edit payload.
type ProposalResponse struct {
	CandidateSource string             `json:"candidate_source,omitempty"`
	Edits           []patch.EditOp     `json:"edits,omitempty"`
	HashlineEdits   []patch.HashlineOp `json:"hashline_edits,omitempty"`
	ParamOverrides  map[string]string  `json:"param_overrides,omitempty"`
	Family          string             `json:"family,omitempty"`
	Hypothesis      string             `json:"hypothesis,omitempty"`
	TargetCases     []int              `json:"target_cases,omitempty"`
	EvidenceRefs    []string           `json:"evidence_refs,omitempty"`
	FeatureX        int                `json:"feature_x,omitempty"`
	FeatureY        int                `json:"feature_y,omitempty"`
	InputTokens     int                `json:"input_tokens,omitempty"`
	OutputTokens    int                `json:"output_tokens,omitempty"`
	ReasoningTokens int                `json:"reasoning_tokens,omitempty"`
	TotalMs         int64              `json:"total_ms,omitempty"`
	Batch           []ProposalResponse `json:"batch,omitempty"`
	AutofixCount    int                `json:"autofix_count,omitempty"`
}

type loopSnapshot struct {
	iter         int
	parentID     string
	parentSource string
	rec          ActionRecommendation
}

// buildSnapshotLocked picks the next parent and optimization family recommendation from the archive and bandit.
func (r *optimizeRun) buildSnapshotLocked(iter int) loopSnapshot {
	archName := campaignArchName(r.cfg)
	holdout := holdoutTask(r.cfg)
	baselineSHA := ""
	if len(r.ctrlRaw) > 0 {
		baselineSHA = hashContent(string(r.ctrlRaw))
	} else if r.cfg.ControlPath != "" {
		if raw, rerr := os.ReadFile(r.cfg.ControlPath); rerr == nil && len(raw) > 0 {
			baselineSHA = hashContent(string(raw))
		}
	}
	var mixed []memory.MixedEffectHit
	if r.cfg.MemoryStore != nil {
		if m, err := r.cfg.MemoryStore.FindMixedEffects(); err == nil && len(m) > 0 {
			if eps, eerr := r.cfg.MemoryStore.ListEpisodes(); eerr == nil {
				eff := memory.EffectiveEpisodes(eps)
				epByID := make(map[string]memory.Episode, len(eff))
				for _, ep := range eff {
					epByID[ep.ID] = ep
				}
				var evicted map[string]bool
				if strings.TrimSpace(r.cfg.MemoryStore.Root) != "" {
					var rerr error
					evicted, _, rerr = kb.LoadRatchetFilter(store.RSIDir(filepath.Dir(filepath.Clean(r.cfg.MemoryStore.Root))))
					if rerr != nil {
						recordEngineRSIFailure(context.Background(), r.ledgerDB, r.campaignID, "ratchet:read_failed", rerr)
						m = nil
					}
				}
				opts := memory.RecallOptions{
					Arch:            archName,
					HoldoutTask:     holdout,
					AllowCampaignID: r.campaignID,
					ExcludedIDs:     evicted,
					GuardState:      verify.GuardStateForArch(archName),
				}
				for _, mh := range m {
					ep, ok := epByID[mh.EpisodeID]
					if !ok {
						continue
					}
					if okAllow, _ := memory.IsEpisodeAllowed(ep, nil, opts); !okAllow {
						continue
					}
					if archName != "" && strings.TrimSpace(ep.Metadata[memory.MetaArch]) == "" {
						continue
					}
					if baselineSHA != "" && strings.TrimSpace(ep.Metadata[memory.MetaBaselineSHA256]) != "" &&
						ep.Metadata[memory.MetaBaselineSHA256] != baselineSHA {
						continue
					}
					mixed = append(mixed, mh)
				}
			}
		}
	}
	recommend := func(closed *memory.ClosedIndexReport) ActionRecommendation {
		return r.bandit.RecommendNext(r.arch, r.cfg.Cases, closed, mixed, r.headroomUs, r.cfg.AvailableFamilies)
	}
	rec := recommend(nil)
	parentID := rec.ParentID
	var parentNode *Candidate
	if staged := r.arch.PeekActiveStaged(); staged != nil {
		parentNode = staged
	} else if esc := r.lh.SelectEscapeParent(r.arch); esc != nil {
		parentNode = esc
	} else {
		parentNode = r.arch.byID[parentID]
		if parentNode == nil {
			parentNode = r.arch.SelectParent(iter)
		}
	}
	parentBytes := r.ctrlRaw
	parentID = "root"
	if parentNode != nil && parentNode.ID != "root" {
		if b, rerr := os.ReadFile(parentNode.SourcePath); rerr == nil {
			parentBytes = b
			parentID = parentNode.ID
		}
	}
	if r.cfg.MemoryStore != nil {
		if closed, err := r.cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{
			ClosedOnly:     true,
			ParentSHA256:   hashContent(string(parentBytes)),
			CurrentSource:  string(parentBytes),
			Arch:           archName,
			BaselineSHA256: baselineSHA,
		}); err == nil {
			rec = recommend(&closed)
		}
	}
	return loopSnapshot{
		iter:         iter,
		parentID:     parentID,
		parentSource: string(parentBytes),
		rec:          rec,
	}
}

func (r *optimizeRun) compressDiag(rawTrace string) string {
	if r.cfg.Verifier == nil || rawTrace == "" {
		return rawTrace
	}
	if diag, derr := r.cfg.Verifier.ParseCompilerDiag(rawTrace, 8); derr == nil && diag.CompressedDigest != "" && len(diag.Errors) > 0 {
		return diag.CompressedDigest
	}
	return clipMiddle(rawTrace, 2000)
}

func (r *optimizeRun) recordFailureDigest(msg string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	msg = clipMiddle(msg, 600)
	r.failureDigests = append([]string{msg}, r.failureDigests...)
	if len(r.failureDigests) > 5 {
		r.failureDigests = r.failureDigests[:5]
	}
}

func hasRealDeviceKernel(src string) bool {
	code := patch.StripSourceComments(src)
	return strings.Contains(code, "@triton.jit") ||
		strings.Contains(code, "@triton.autotune") ||
		strings.Contains(code, "__global__") ||
		strings.Contains(code, "@T.prim_func")
}

func trimMax(s string, maxChars int) string {
	s = strings.Join(strings.Fields(s), " ")
	if maxChars <= 0 || len(s) <= maxChars {
		return s
	}
	return verify.ClipHead(s, maxChars) + "..."
}

func repairBases(parent, broken string) []string {
	if broken != "" && broken != parent {
		return []string{broken, parent}
	}
	return []string{parent}
}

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
	if cfg.ForbidWholeFile && strings.TrimSpace(prop.CandidateSource) != "" {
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

func isStageableVerdict(verdict string) bool {
	switch verify.CanonicalVerdict(verdict, "") {
	case "INCORRECT", "CHECK_MEASUREMENT", "COMPILE_ERROR", "REJECTED_T0", "UNCHANGED_BINARY", "SANITIZER_ERROR", "SUSPICIOUS_TOO_FAST":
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
