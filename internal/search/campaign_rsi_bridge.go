package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

var _ tools.ContextReadObserver = (*CampaignService)(nil)

// ObserveContextRead records read-only KB/memory lookups inside the active campaign directory
// so subsequent submissions carry automatic white-box attribution even when evidence_refs is omitted.
func (s *CampaignService) ObserveContextRead(ctx context.Context, tool string, rawArgs json.RawMessage) {
	s.ObserveContextReadWithResult(ctx, tool, rawArgs, "")
}

// ObserveContextReadWithResult captures kb_get, kb_search hit IDs, recall queries/items, and diag_ir audit events.
func (s *CampaignService) ObserveContextReadWithResult(ctx context.Context, tool string, rawArgs json.RawMessage, resultText string) {
	if s == nil || s.Root == "" {
		return
	}
	var args struct {
		Campaign  string `json:"campaign"`
		ID        string `json:"id"`
		ProfileID string `json:"profile_id"`
		Arch      string `json:"arch"`
		Backend   string `json:"backend"`
		Query     string `json:"query"`
		Path      string `json:"path"`
		Format    string `json:"format"`
	}
	_ = json.Unmarshal(rawArgs, &args)
	var refs []string
	switch tool {
	case "kb_get":
		if strings.TrimSpace(args.ID) != "" {
			refs = append(refs, "kb:"+strings.TrimSpace(args.ID))
		}
	case "kb_search":
		if resultText != "" {
			var res struct {
				Hits []struct {
					ID string `json:"id"`
				} `json:"hits"`
			}
			if json.Unmarshal([]byte(resultText), &res) == nil {
				for _, h := range res.Hits {
					if strings.TrimSpace(h.ID) != "" {
						refs = append(refs, "kb:"+strings.TrimSpace(h.ID))
					}
				}
			}
		}
	case "recall":
		if strings.TrimSpace(args.Query) != "" {
			refs = append(refs, "recall:"+strings.TrimSpace(args.Query))
		}
		refs = append(refs, extractRecallResultRefs(resultText)...)
	case "diag_ir":
		label := strings.TrimSpace(args.Format)
		if p := strings.TrimSpace(args.Path); p != "" {
			label = filepath.Base(p)
		}
		refs = append(refs, "diag_ir:"+nonEmpty(label, "inline"))
	case "hw_get", "hw_record":
		refs = append(refs, tool+":"+nonEmpty(strings.TrimSpace(args.ProfileID), nonEmpty(strings.TrimSpace(args.Arch), "list")))
	case "profile_analyze":
		refs = append(refs, "profile:"+nonEmpty(strings.TrimSpace(args.Backend), "auto"))
	case "diag_resource_diff", "diag_ptxas", "diag_compiler", "lint_and_check_patch":
		refs = append(refs, "diag:"+tool)
	}
	recordToDir := func(dir string) {
		if len(refs) > 0 {
			s.recordSessionRefs(ctx, dir, refs...)
		}
		if tool == "diag_ir" && dir != "" {
			ev, _ := json.Marshal(map[string]any{
				"timestamp": time.Now().UTC().Format(time.RFC3339Nano),
				"path":      args.Path,
				"format":    args.Format,
				"report":    trimMax(resultText, 2048),
			})
			if f, ferr := os.OpenFile(filepath.Join(dir, "diag_ir_events.jsonl"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644); ferr == nil {
				_, _ = f.Write(append(ev, '\n'))
				_ = f.Close()
			}
		}
	}
	o, closeDB, err := s.open(ctx, args.Campaign)
	if err != nil {
		// Never broadcast ambiguous reads or diag_ir events across multiple active campaigns.
		return
	}
	defer closeDB()
	recordToDir(o.Dir)
}

func extractRecallResultRefs(resultText string) []string {
	trimmed := strings.TrimSpace(resultText)
	if trimmed == "" {
		return nil
	}
	type recallEntry struct {
		Layer string `json:"layer"`
		ID    string `json:"id"`
	}
	var refs []string
	appendEntry := func(e recallEntry) {
		id := strings.TrimSpace(e.ID)
		if id == "" {
			return
		}
		switch strings.ToLower(strings.TrimSpace(e.Layer)) {
		case "note":
			if slug := strings.TrimSuffix(id, ".md"); slug != "" {
				refs = append(refs, "note:"+slug)
			}
		case "episode":
			refs = append(refs, "ep:"+id)
		}
	}
	if strings.HasPrefix(trimmed, "[") {
		var list []recallEntry
		if json.Unmarshal([]byte(trimmed), &list) == nil {
			for _, e := range list {
				appendEntry(e)
			}
		}
		return refs
	}
	var envelope struct {
		Hits []recallEntry `json:"hits"`
		Item *recallEntry  `json:"item"`
		recallEntry
	}
	if json.Unmarshal([]byte(trimmed), &envelope) == nil {
		for _, e := range envelope.Hits {
			appendEntry(e)
		}
		if envelope.Item != nil {
			appendEntry(*envelope.Item)
		}
		if len(envelope.Hits) == 0 && envelope.Item == nil {
			appendEntry(envelope.recallEntry)
		}
	}
	return refs
}

func resolveCampaignVerifierRules(root, currentDir string) (dir string, rulesPath string) {
	dir, rulesPath, _, _ = harness.ResolveVerifierRules(root, currentDir)
	return dir, rulesPath
}

func (s *CampaignService) activeHintPolicy() harness.HintPolicy {
	if s == nil || s.Root == "" {
		return harness.DefaultHintPolicy()
	}
	_, pol := harness.LoadLiveSurface(harness.LiveHarnessDir(s.Root))
	return pol
}

func recordEngineRSIFailure(ctx context.Context, db *store.DB, campaignID, sig string, err error) {
	if db == nil || err == nil {
		return
	}
	_, _, _ = db.RecordFriction(context.WithoutCancel(ctx), store.Friction{
		CampaignID: campaignID,
		Source:     store.FrictionEngine,
		Kind:       "tool-failure",
		Signature:  sig,
		Tool:       "rsi_bridge",
		Text:       trimMax(err.Error(), 600),
	})
}

func warmStartCampaignExperience(ctx context.Context, db *store.DB, campaignID, arch, campaignDir string) {
	if db == nil || strings.TrimSpace(campaignID) == "" {
		return
	}
	if _, err := datarsi.WarmStartCampaignPlaybook(ctx, db, store.PlaybookTransferRequest{
		SourceScopes:     []string{"global"},
		TargetCampaignID: campaignID,
		TargetArch:       arch,
		MaxSelect:        6,
	}, filepath.Join(campaignDir, "workloads.json")); err != nil {
		recordEngineRSIFailure(ctx, db, campaignID, "rsi:warmstart_playbook_failed", err)
	}
}

func (s *CampaignService) settleSubmissionAttribution(ctx context.Context, o *openCampaign, sub store.Submission) {
	if o == nil || o.DB == nil || !sub.Terminal() || sub.State != store.SubmissionDone ||
		sub.Purpose == store.PurposeConfirm || sub.Purpose == campaign.PurposeAblate {
		return
	}
	if sub.SettledAt != "" {
		return
	}
	verdict, stage, _ := parseSubmissionDiag(sub)
	if verdict == "" && (stage == "lint" || stage == "lock" || sub.ZeroGPUT0) {
		verdict = "REJECTED_T0"
	}
	switch verdict {
	case "", "NOISY", "INCONCLUSIVE", "CHECK_MEASUREMENT", "CONTROL_ONLY", "EVALUATION_ERROR":
		return
	}
	// The lock covers the check of SettledAt and the scoring: the evaluation worker and a client that waited
	// for the same result both get here.
	err := updateSessionAttribution(ctx, o.Dir, func(st *sessionAttributionState) {
		if cur, gerr := o.DB.GetSubmission(context.WithoutCancel(ctx), sub.ID); gerr == nil && cur.SettledAt != "" {
			return
		}
		s.settleLocked(context.WithoutCancel(ctx), o, sub, st, verdict, stage)
	})
	if err != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:session_attribution_failed", err)
	}
}

// settleLocked is the only place where a submission scores the experience that it used.
func (s *CampaignService) settleLocked(ctx context.Context, o *openCampaign, sub store.Submission, st *sessionAttributionState, verdict, stage string) {
	refs := appendRefs(nil, sub.EvidenceRefs...)
	refs = appendRefs(refs, sub.InjectedContext...)
	refs = appendRefs(refs, st.QuickTentativeRefs[sub.SourceSHA256]...)
	markSettled := func() {
		if _, merr := o.DB.MarkSubmissionAttributionSettled(ctx, sub.ID, refs); merr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:mark_attribution_settled_failed", merr)
		}
	}
	if len(refs) == 0 || sub.SourceSHA256 != "" && st.CreditedSHAs[sub.SourceSHA256] {
		markSettled()
		return
	}

	gained := verdict == "GAIN" || verdict == "PASS_FASTER"
	compiledOK := stage != "T0" && stage != "compile" && verdict != "COMPILE_ERROR" && verdict != "FAIL_COMPILE" && verdict != "REJECTED_T0" && verdict != "REJECTED_BY_EDIT_RULES"
	candGain := extractGainPct(sub.ResultJSON)
	isHarmful := !gained && (!compiledOK || strings.HasPrefix(verdict, "INCORRECT") || verdict == "FAIL_CHECK" || candGain <= -8.0)

	// ProcEvo checklist maturity gate: single-case quick PASS_FASTER stays TENTATIVE and must NOT
	// lock CreditedSHAs or bump_helpful before full-suite score verification.
	if sub.Purpose == campaign.PurposeQuick && gained {
		if sub.SourceSHA256 != "" {
			st.QuickTentativeRefs[sub.SourceSHA256] = refs
		}
		return
	}

	// Mark first: "campaign_finish stop" may kill this process at any point, and a lost score is better
	// than one that the next reader adds again.
	markSettled()
	st.consume(sub.SourceSHA256, refs)
	// A recalled pair is a prediction, so every decided outcome scores it, also a small loss.
	for _, ref := range refs {
		id, ok := strings.CutPrefix(ref, "pair:")
		if pid, err := strconv.ParseInt(id, 10, 64); ok && err == nil {
			if perr := o.DB.SettlePairRetrieval(ctx, sub.ID, pid, compiledOK, gained); perr != nil {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:pair_outcome_failed", perr)
			}
		}
	}
	if !gained && !isHarmful {
		return
	}
	if sub.SourceSHA256 != "" {
		delete(st.QuickTentativeRefs, sub.SourceSHA256)
		st.CreditedSHAs[sub.SourceSHA256] = true
	}

	// ProcEvo historical-best progress gate: compare against baseline gain (not parent delta)
	// so a new global champion improving over an earlier champion still earns bump_helpful.
	baseGain := extractBaselineGainPct(sub.ResultJSON)
	if sub.Purpose == campaign.PurposeScore && gained {
		if baseGain <= 0 || (st.HasBestGain && baseGain < st.BestGainPct-1.0) {
			return
		}
		if !st.HasBestGain || baseGain > st.BestGainPct {
			st.BestGainPct = baseGain
			st.HasBestGain = true
		}
	}

	action := "bump_harmful"
	if gained {
		action = "bump_helpful"
	}

	var pbDeltas []store.PlaybookDelta
	var ratchetUpdates []string
	var memOutcomeKeys []string
	for _, ref := range refs {
		switch {
		case strings.HasPrefix(ref, "pb-"):
			pbDeltas = append(pbDeltas, store.PlaybookDelta{Action: action, ID: ref, CampaignID: o.ID, SubmissionID: sub.ID})
		case strings.HasPrefix(ref, "kb:"):
			if kbID := strings.TrimPrefix(ref, "kb:"); kbID != "" {
				ratchetUpdates = append(ratchetUpdates, kbID)
			}
		case strings.HasPrefix(ref, "exp:"):
			if expID := strings.TrimSpace(strings.TrimPrefix(ref, "exp:")); expID != "" {
				ratchetUpdates = append(ratchetUpdates, "exp:"+expID)
			}
		case strings.HasPrefix(ref, "note:"):
			if slug := strings.TrimSuffix(strings.TrimSpace(strings.TrimPrefix(ref, "note:")), ".md"); slug != "" {
				key := "note:" + slug
				ratchetUpdates = append(ratchetUpdates, key)
				memOutcomeKeys = append(memOutcomeKeys, key)
			}
		case strings.HasPrefix(ref, "ep:"):
			if epID := strings.TrimSpace(strings.TrimPrefix(ref, "ep:")); epID != "" {
				key := "ep:" + epID
				ratchetUpdates = append(ratchetUpdates, key)
				memOutcomeKeys = append(memOutcomeKeys, key)
			}
		}
		// kb_idx:, note_idx:, recall:, hw_*, profile: and diag* refs stay in injected_context_json for the audit trail only.
	}
	if len(pbDeltas) > 0 {
		if derr := o.DB.ApplyPlaybookDeltas(ctx, pbDeltas); derr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:playbook_delta_failed", derr)
		}
		if _, perr := o.DB.PrunePlaybook(ctx, o.ID, 24, 2); perr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:playbook_prune_failed", perr)
		}
		if _, perr := o.DB.PrunePlaybook(ctx, "global", 24, 2); perr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:playbook_prune_global_failed", perr)
		}
	}
	if len(memOutcomeKeys) > 0 {
		memDir := strings.TrimSpace(o.spec.Optimize.MemoryRoot)
		if memDir == "" && s != nil && s.Root != "" {
			memDir = store.MemoryDir(s.Root)
		}
		if memDir != "" && !store.IsDisabledPath(memDir) {
			if _, serr := os.Stat(memDir); serr == nil {
				if oerr := memory.RecordOutcomeAtRoot(memDir, memOutcomeKeys, gained); oerr != nil {
					recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:memory_usage_outcome_failed", oerr)
				}
			}
		}
	}
	if len(ratchetUpdates) > 0 && s != nil && s.Root != "" {
		evictedIDs, rerr := updateRatchetPool(ctx, store.RSIDir(s.Root), ratchetUpdates, gained)
		if rerr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:ratchet_pool_failed", rerr)
		}
		if len(evictedIDs) > 0 {
			evs := make([]store.RSIEvent, 0, len(evictedIDs))
			for _, id := range evictedIDs {
				evs = append(evs, store.RSIEvent{Layer: store.RSILayerGate, Kind: "evict", SubjectID: id, Scope: o.ID, Delta: 1})
			}
			if aerr := o.DB.AppendRSIEvents(ctx, evs...); aerr != nil {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:append_events_failed", aerr)
			}
		}
	}
}

func extractGainPct(resultJSON string) float64 {
	var doc struct {
		GainPct       float64 `json:"gain_vs_baseline_pct"`
		ParentGainPct float64 `json:"gain_vs_parent_pct"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil {
		return 0
	}
	if doc.ParentGainPct != 0 {
		return doc.ParentGainPct
	}
	return doc.GainPct
}

func extractBaselineGainPct(resultJSON string) float64 {
	var doc struct {
		GainPct       float64 `json:"gain_vs_baseline_pct"`
		ParentGainPct float64 `json:"gain_vs_parent_pct"`
	}
	if json.Unmarshal([]byte(resultJSON), &doc) != nil {
		return 0
	}
	if doc.GainPct != 0 {
		return doc.GainPct
	}
	return doc.ParentGainPct
}

// updateRatchetPool counts one trial per card and returns the cards evicted by the ratchet.
// Every campaign under the root shares the two files.
func updateRatchetPool(ctx context.Context, rsiDir string, ids []string, passed bool) ([]string, error) {
	if rsiDir == "" || len(ids) == 0 {
		return nil, nil
	}
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		return nil, err
	}
	var evictedIDs []string
	err := withStateLock(ctx, store.RatchetPoolPath(rsiDir), func() error {
		var uerr error
		evictedIDs, uerr = updateRatchetFiles(rsiDir, ids, passed)
		return uerr
	})
	return evictedIDs, err
}

func updateRatchetFiles(rsiDir string, ids []string, passed bool) ([]string, error) {
	poolPath := store.RatchetPoolPath(rsiDir)
	evictPath := store.RatchetEvictedPath(rsiDir)
	var items []rsi.RatchetItem
	b, err := os.ReadFile(poolPath)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	if len(strings.TrimSpace(string(b))) > 0 {
		if uerr := json.Unmarshal(b, &items); uerr != nil {
			_ = os.WriteFile(poolPath+".corrupt", b, 0o644)
			return nil, fmt.Errorf("corrupt ratchet_pool.json backed up: %w", uerr)
		}
	}
	byID := make(map[string]int, len(items))
	for i, it := range items {
		byID[it.ID] = i
	}
	now := time.Now().UTC().Format(time.RFC3339)
	for _, id := range ids {
		if idx, ok := byID[id]; ok {
			items[idx].Trials++
			if passed {
				items[idx].Passes++
			}
			items[idx].LastUpdated = now
		} else {
			p := 0
			if passed {
				p = 1
			}
			byID[id] = len(items)
			items = append(items, rsi.RatchetItem{ID: id, Trials: 1, Passes: p, LastUpdated: now})
		}
	}
	kept, evicted, err := rsi.RatchetEvict(items, rsi.RatchetConfig{}, 0.0)
	if err != nil {
		return nil, err
	}
	if len(evicted) > 0 {
		var priorEvicted []rsi.RatchetItem
		eb, eerr := os.ReadFile(evictPath)
		if eerr != nil && !errors.Is(eerr, fs.ErrNotExist) {
			return nil, eerr
		}
		if len(strings.TrimSpace(string(eb))) > 0 {
			if uerr := json.Unmarshal(eb, &priorEvicted); uerr != nil {
				return nil, errors.Join(fmt.Errorf("corrupt ratchet_evicted.json: %w", uerr), os.WriteFile(evictPath+".corrupt", eb, 0o644))
			}
		}
		evMap := make(map[string]rsi.RatchetItem, len(priorEvicted)+len(evicted))
		var order []string
		for _, it := range append(priorEvicted, evicted...) {
			if it.ID == "" {
				continue
			}
			if _, ok := evMap[it.ID]; !ok {
				order = append(order, it.ID)
			}
			evMap[it.ID] = it
		}
		mergedEv := make([]rsi.RatchetItem, 0, len(order))
		for _, id := range order {
			mergedEv = append(mergedEv, evMap[id])
		}
		if eb, err = json.MarshalIndent(mergedEv, "", "  "); err != nil {
			return nil, err
		}
		if err := proc.WriteFileAtomic(evictPath, append(eb, '\n'), 0o644); err != nil {
			return nil, err
		}
	}
	b, err = json.MarshalIndent(kept, "", "  ")
	if err != nil {
		return nil, err
	}
	if err := proc.WriteFileAtomic(poolPath, append(b, '\n'), 0o644); err != nil {
		return nil, err
	}
	out := make([]string, len(evicted))
	for i, it := range evicted {
		out[i] = it.ID
	}
	return out, nil
}

func isRetryableMeasurementSub(sub store.Submission) bool {
	if sub.State == store.SubmissionInfra || sub.State == store.SubmissionVoid {
		return true
	}
	v := strings.ToUpper(strings.TrimSpace(resultVerdict(sub)))
	switch v {
	case "NOISY", "INCONCLUSIVE", "CHECK_MEASUREMENT", "EVALUATION_ERROR", "":
		return true
	}
	return sub.Purpose == campaign.PurposeScore && sub.Retryable
}

func activeGateSignature(o *openCampaign) string {
	if o == nil {
		return ""
	}
	mode := nonEmpty(strings.TrimSpace(o.spec.Optimize.ObjectiveMode), "geomean")
	rule := nonEmpty(strings.TrimSpace(o.spec.Optimize.PromotionRule), "strict")
	floorPct := activeFloorPct(o)
	return fmt.Sprintf("%s:%s:%.2f", mode, rule, floorPct)
}

func activeFloorPct(o *openCampaign) float64 {
	if o != nil && o.spec.Optimize.PromotionRule == "guardrail" && o.spec.Optimize.GuardrailPct > 0 {
		return o.spec.Optimize.GuardrailPct
	}
	return 0.5
}

func eligibleForGateRetest(prev store.Submission, curGateSig string, curFloorPct float64) bool {
	if curGateSig == "" || prev.DedupKey == "" {
		return false
	}
	// If the submission already ran under this exact gate signature, never bypass dedup.
	if strings.Contains(prev.DedupKey, "|gate="+curGateSig) {
		return false
	}
	// Re-wake when a prior submission was measured under a *different* explicit gate signature.
	if strings.Contains(prev.DedupKey, "|gate=") {
		return true
	}
	if !strings.Contains(curGateSig, ":guardrail:") && prev.ResultJSON != "" {
		var outcome ScoreOutcome
		var legacy struct {
			LegacyGain float64 `json:"gain_pct"`
		}
		_ = json.Unmarshal([]byte(prev.ResultJSON), &legacy)
		if json.Unmarshal([]byte(prev.ResultJSON), &outcome) == nil && !outcome.Accepted {
			gain := outcome.GainPct
			if gain == 0 && legacy.LegacyGain != 0 {
				gain = legacy.LegacyGain
			}
			if gain >= curFloorPct {
				reasonLow := strings.ToLower(strings.TrimSpace(outcome.Reason))
				if strings.HasPrefix(reasonLow, "guardrail:") ||
					outcome.Verdict == "GUARDRAIL_REJECT" || outcome.Verdict == "MIXED_EFFECT" {
					return true
				}
				sawFaster, sawSlower := false, false
				for _, c := range outcome.Cases {
					if c.GainPct > 0 {
						sawFaster = true
					} else if c.GainPct < 0 {
						sawSlower = true
					}
				}
				if sawFaster && sawSlower {
					return true
				}
			}
		}
	}
	return false
}

// checkStuckBreaker intercepts zero-progress identical-hash resubmissions (both quick and non-retryable
// score duplicates) and A-B-A-B source oscillations before charging MaxSubmissions quota or launching
// a redundant GPU worker. Idempotent client retries carrying a user friction payload fall through to o.Submit.
func (s *CampaignService) checkStuckBreaker(
	ctx context.Context,
	o *openCampaign,
	purpose, candPath string, candBytes []byte, parentID, parentSHA, parentSrc, family string,
	cases []int,
	hasUserFriction, internalQuotaExempt bool,
) (*SubmissionReply, bool) {
	if internalQuotaExempt || purpose == campaign.PurposeAblate || purpose == store.PurposeConfirm {
		return nil, false
	}
	pol := s.activeHintPolicy()
	if !pol.EnableStuckBreaker {
		return nil, false
	}
	if len(candBytes) == 0 {
		return nil, false
	}
	candSHA := hashContent(string(candBytes))
	gateSig := activeGateSignature(o)
	curFloorPct := activeFloorPct(o)
	candDedupKey, candCasesJSON, kerr := campaign.SubmissionDedupKey(purpose, candSHA, parentSHA, cases, "")
	if kerr != nil {
		return nil, false
	}
	candDedupKeyWithGate, _, _ := campaign.SubmissionDedupKey(purpose, candSHA, parentSHA, cases, gateSig)

	subs, err := o.DB.ListSubmissions(ctx, o.ID, "")
	if err != nil || len(subs) == 0 {
		return nil, false
	}
	var nonT0 []store.Submission
	for _, p := range subs {
		if !p.Terminal() || p.Purpose == store.PurposeConfirm || p.Purpose == campaign.PurposeAblate || p.ZeroGPUT0 {
			continue
		}
		nonT0 = append(nonT0, p)
	}
	if len(nonT0) == 0 {
		return nil, false
	}

	var matched store.Submission
	var sig, text string
	prev := nonT0[len(nonT0)-1]
	if prev.SourceSHA256 == candSHA &&
		sameSubmissionEvalScope(prev.Purpose, prev.ParentID, prev.ParentSHA256, prev.CasesJSON, purpose, parentID, parentSHA, candCasesJSON) &&
		!isRetryableMeasurementSub(prev) {
		if eligibleForGateRetest(prev, gateSig, curFloorPct) {
			return nil, false
		}
		if !prev.Retryable && (prev.DedupKey == candDedupKey || prev.DedupKey == candDedupKeyWithGate) && hasUserFriction {
			// Idempotent client retry carrying user friction report: let o.Submit deduplicate silently.
			return nil, false
		}
		matched = prev
		sig = "stuck-loop:duplicate-source"
		text = fmt.Sprintf("Resubmitted identical source %s with the same purpose (%s) back-to-back.", prev.ID, purpose)
	} else if parentID != "" && parentID != "root" && parentSHA != "" && candSHA == parentSHA && !hasUserFriction {
		// Intercept full-file Write rewrites that reproduce the unchanged parent after an intervening failure.
		var parentSub store.Submission
		foundParent := false
		for i := len(nonT0) - 1; i >= 0; i-- {
			if nonT0[i].ID == parentID {
				parentSub = nonT0[i]
				foundParent = true
				break
			}
		}
		if foundParent && !isRetryableMeasurementSub(parentSub) {
			matched = parentSub
			sig = "stuck-loop:noop-parent-rewrite"
			text = fmt.Sprintf("Candidate source is byte-identical to parent %s (%s); emit a minimal surgical diff instead of rewriting the parent unchanged.", parentID, purpose)
		}
	} else if parentID != "" && parentID != "root" && parentSrc != "" && !hasUserFriction && candSHA != parentSHA &&
		strings.EqualFold(filepath.Ext(candPath), ".py") &&
		patch.HasTritonJITWithoutLoops(parentSrc) && patch.HasTritonJITWithoutLoops(string(candBytes)) &&
		patch.CanonicalTritonEquivHash(string(candBytes)) == patch.CanonicalTritonEquivHash(parentSrc) {
		var parentSub store.Submission
		foundParent := false
		for i := len(nonT0) - 1; i >= 0; i-- {
			if nonT0[i].ID == parentID {
				parentSub = nonT0[i]
				foundParent = true
				break
			}
		}
		if foundParent && !isRetryableMeasurementSub(parentSub) {
			matched = parentSub
			sig = "stuck-loop:dead-num-stages-noop"
			text = fmt.Sprintf("Candidate changed only dead num_stages/comments on loop-free @triton.jit parent %s (compiles to identical machine code); add a pipelined tile loop or tune BLOCK/num_warps instead.", parentID)
		}
	} else if len(nonT0) >= 3 {
		b1, b2, b3 := nonT0[len(nonT0)-3], nonT0[len(nonT0)-2], nonT0[len(nonT0)-1]
		if isABABOscillation(b1, b2, b3, purpose, candSHA, parentID, parentSHA, candCasesJSON) &&
			!isRetryableMeasurementSub(b2) && !eligibleForGateRetest(b2, gateSig, curFloorPct) {
			matched = b2
			sig = "stuck-loop:abab-oscillation"
			text = fmt.Sprintf("Source oscillated A-B-A-B across %s, %s and %s without net progress.", b1.ID, b2.ID, b3.ID)
		}
	}
	if sig == "" {
		return nil, false
	}

	_, _, _ = o.DB.RecordFriction(ctx, store.Friction{
		CampaignID:  o.ID,
		Source:      store.FrictionEngine,
		Kind:        "wasted-effort",
		Signature:   sig,
		Tool:        "campaign_submit",
		Text:        text,
		Submissions: []string{matched.ID},
		Evidence:    fmt.Sprintf("%s %s sha=%s", matched.ID, purpose, candSHA[:min(12, len(candSHA))]),
	})

	escapeParent, nextFam := s.selectEscapePivot(ctx, o, parentID, family)
	rep, rerr := o.reply(ctx, matched)
	if rerr != nil {
		return nil, false
	}
	created := false
	rep.Created = &created
	rep.StuckBroken = true
	rep.EscapeParentID = escapeParent
	pivotMsg := fmt.Sprintf("[StuckBreaker] Intercepted %s without charging quota (reusing %s). Do NOT resubmit this source; pivot to parent=%q", sig, matched.ID, escapeParent)
	if nextFam != "" {
		pivotMsg += fmt.Sprintf(" with family=%q.", nextFam)
	} else {
		pivotMsg += " with a structurally distinct hypothesis."
	}
	if b, berr := o.scoreReserve(ctx); berr == nil && b.tooLate() && !rep.Budget.Exhausted {
		pivotMsg = fmt.Sprintf("[StuckBreaker] Intercepted %s without charging quota (reusing %s). %s", sig, matched.ID, o.tooLateStep(b))
	}
	rep.NextStep = pivotMsg
	rep.hints = tools.ClampHints(append([]string{pivotMsg}, rep.hints...))
	return &rep, true
}

func (s *CampaignService) selectEscapePivot(ctx context.Context, o *openCampaign, curParent, curFamily string) (parentID, family string) {
	parentID = nonEmpty(curParent, "root")
	r, closeAll, err := s.run(ctx, o)
	if err != nil {
		return parentID, ""
	}
	defer closeAll()
	if r.lh != nil {
		if esc := r.lh.SelectEscapeParent(r.arch); esc != nil && esc.ID != "" {
			parentID = esc.ID
		}
	}
	if parentID == curParent && r.arch != nil {
		if best := r.arch.Best(); best != nil && best.ID != "" && best.ID != curParent {
			parentID = best.ID
		} else if curParent != "root" {
			parentID = "root"
		}
	}
	r.mu.Lock()
	snap := r.buildSnapshotLocked(r.bandit.Steps)
	r.mu.Unlock()
	if snap.rec.Family != "" && !strings.EqualFold(snap.rec.Family, curFamily) {
		family = snap.rec.Family
	}
	return parentID, family
}

// withLastHint adds a hint that the size limit must not drop, because its source is credited as read. A full list
// loses its last hint, which is the least urgent one.
func withLastHint(hints []string, line string) []string {
	return tools.ClampHints(append(slices.Clone(hints[:min(len(hints), tools.MaxToolHints-1)]), line))
}

// microCardQuery words the card search after a losing submission. A slower kernel carries no diagnostic text, so
// its spills must be named here: a card without a matching word scores 0, and DominantBound only reranks matches.
// A kernel with wrong results keeps its own words, because repairing it comes before tuning it.
func microCardQuery(sub store.Submission, verdict, stage, diag string, errs []string) string {
	query := strings.TrimSpace(sub.Family + " " + stage + " " + diag + " " + strings.Join(errs, " "))
	if query == "" {
		query = verdict
	}
	if _, _, spills := extractSubmissionSpillFacts(sub); spills && submissionPassedCorrectness(sub) {
		query += " register spill n_spills"
	}
	return query
}

func (s *CampaignService) injectBottleneckMicroCard(ctx context.Context, o *openCampaign, sub store.Submission, out *SubmissionReply) {
	if s == nil || o == nil || out == nil || !sub.Terminal() || sub.State != store.SubmissionDone {
		return
	}
	verdict, stage, diag := parseSubmissionDiag(sub)
	if verdict == "" && (stage == "lint" || stage == "lock" || sub.ZeroGPUT0) {
		verdict = "REJECTED_T0"
	}
	if verdict == "" || verdict == "GAIN" || verdict == "PASS_FASTER" || verdict == "CONFIRMED" || verdict == "ABLATION_TIMED" {
		return
	}
	var quickErrs struct {
		Errors []string `json:"errors"`
	}
	_ = json.Unmarshal([]byte(sub.ResultJSON), &quickErrs)
	pol := s.activeHintPolicy()
	maxBytes := pol.MicroCardMaxBytes
	if maxBytes <= 0 {
		maxBytes = 320
	}
	arch := campaignArchName(o.spec.Optimize)
	query := microCardQuery(sub, verdict, stage, diag, quickErrs.Errors)
	st, serr := loadSessionAttribution(o.Dir)
	if serr != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:session_attribution_failed", serr)
	}
	readCards := st.worker(s.WorkerID).ReadKBCards

	cfg, closeAll, err := s.Connect(o.spec)
	if err == nil {
		defer closeAll()
		if cfg.KBStore != nil {
			scope, serr := s.ActiveKBScope(ctx, o.ID)
			if serr != nil {
				recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:kb_scope_failed", serr)
				scope.RequireArch, scope.HoldoutTask = arch, holdoutTask(o.spec.Optimize)
			}
			scope.Limit = 4
			if verdict == "FAIL_CHECK" && !slices.Contains(scope.ActiveSignals, "precision_fail") {
				scope.ActiveSignals = append(scope.ActiveSignals, "precision_fail")
			}
			hits := cfg.KBStore.SearchWithOptions(query, scope)
			if len(hits) == 0 && arch != "" {
				hits = cfg.KBStore.SearchWithOptions(arch, scope)
			}
			for _, h := range hits {
				if readCards[h.ID] {
					continue
				}
				prefix := fmt.Sprintf("[Micro-KB %s] ", h.ID)
				suffix := fmt.Sprintf(" — kb_get(id=%q)", h.ID)
				bodyBudget := max(96, maxBytes-len(prefix)-len(suffix))
				line := prefix + kb.FormatBoundedIndexLine(h, bodyBudget) + suffix
				s.recordSessionRefs(ctx, o.Dir, "kb:"+h.ID)
				out.hints = withLastHint(out.hints, line)
				return
			}
		}
	}

	if o.DB != nil {
		var evicted map[string]bool
		if s.Root != "" {
			evicted, _ = kb.LoadRatchetFilter(store.RSIDir(s.Root))
		}
		pairs, perr := o.DB.QuerySlowFastPairsRanked(ctx, store.SlowFastQuery{
			ArchTag:            arch,
			BottleneckTag:      sub.Family,
			StrictHardwareVeto: arch != "",
			Mode:               "q2",
			Limit:              1,
			HoldoutTask:        holdoutTask(o.spec.Optimize),
			ExcludedIDs:        evicted,
		})
		if perr == nil && len(pairs) > 0 {
			p := pairs[0]
			tok := strings.TrimSpace(strings.ReplaceAll(p.DiffHunk, "\n", " "))
			line := fmt.Sprintf("[Micro-Pair #%d %s %+.1f%%] %s", p.ID, p.BottleneckTag, p.SpeedupPct, tok)
			if len(line) > maxBytes {
				line = line[:maxBytes-3] + "..."
			}
			s.recordSessionRefs(ctx, o.Dir, fmt.Sprintf("pair:%d", p.ID))
			out.hints = withLastHint(out.hints, line)
		}
	}
}

// learnFromClosed runs once per closed campaign, and again when an earlier run was cut off or had an error. All
// of it is idempotent. closeEpochMarker is written last and says that nothing is left to do.
func (s *CampaignService) learnFromClosed(ctx context.Context, o *openCampaign, confirmed bool) {
	marker := filepath.Join(o.Dir, closeEpochMarker)
	if _, err := os.Stat(marker); err == nil {
		return
	}
	ok := s.runCloseEpochRSI(ctx, o)
	if confirmed {
		stageDreamOnConfirmedCampaign(ctx, o.DB, s.Root, o.spec.Optimize.MemoryRoot, o.ID)
	}
	if ok {
		if err := os.WriteFile(marker, []byte(time.Now().UTC().Format(time.RFC3339)+"\n"), 0o644); err != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:close_epoch_marker_failed", err)
		}
	}
}

const closeEpochMarker = "close-epoch.done"

// resumeLearning learns from a closed campaign whose process stopped, or whose close epoch failed, before it had
// learned. As at the close itself, only a supported gain is confirmed.
func (s *CampaignService) resumeLearning(ctx context.Context, o *openCampaign) error {
	ok, _, err := o.DB.GainGate(ctx, o.ID)
	if err == nil {
		s.learnFromClosed(context.WithoutCancel(ctx), o, ok)
	}
	return err
}

// runCloseEpochRSI executes idempotent post-campaign Data/Rule RSI curation when a campaign closes:
// positive slow->fast pairs are VaG-masked unless CONFIRMED, while deterministic hard faults and
// repeated source anti-patterns update anti-strategy bullets and zero-FP verifier_rules.json.
// It reports whether every part succeeded.
func (s *CampaignService) runCloseEpochRSI(ctx context.Context, o *openCampaign) bool {
	if s == nil || o == nil || o.DB == nil {
		return false
	}
	settleCtx := context.WithoutCancel(ctx)
	ok := true
	failed := func(sig string, err error) {
		ok = false
		recordEngineRSIFailure(settleCtx, o.DB, o.ID, sig, err)
	}
	arch := campaignArchName(o.spec.Optimize)
	if _, err := datarsi.IngestCampaignLedger(settleCtx, o.DB, o.Dir, datarsi.IngestOptions{
		CampaignID:    o.ID,
		ArchTag:       arch,
		OracleVersion: memory.CurrentOracleVersion,
	}); err != nil {
		failed("rsi:ingest_ledger_failed", err)
	}
	if _, err := datarsi.CurateOnline(settleCtx, o.DB, datarsi.OnlineCurateConfig{
		CampaignID:       o.ID,
		Scope:            o.ID,
		ArchTag:          arch,
		MinClusterRepeat: 2,
	}); err != nil {
		failed("rsi:curate_online_failed", err)
	}
	if strings.TrimSpace(s.Root) != "" {
		if _, err := harness.EvolveVerifierRules(settleCtx, o.DB, harness.RuleEvolutionConfig{
			CampaignID:   o.ID,
			StateDir:     store.RSIDir(s.Root),
			MinRepeats:   2,
			EnforcerPath: store.EnforcersPath(s.Root),
		}); err != nil {
			failed("rsi:evolve_verifier_rules_failed", err)
		}
	}
	if strings.TrimSpace(o.Dir) != "" {
		pkt, rerr := datarsi.BuildCloseEpochRetroState(settleCtx, o.DB, o.ID, arch)
		if rerr != nil {
			failed("rsi:retro_state_build_failed", rerr)
		} else if werr := datarsi.WriteRetroState(o.Dir, pkt); werr != nil {
			failed("rsi:retro_state_write_failed", werr)
		}
	}
	if strings.TrimSpace(s.Root) != "" && !store.IsDisabledPath(s.Root) {
		if aerr := datarsi.ArchiveCampaignToDataset(settleCtx, o.DB, o.ID, o.Dir, store.DatasetDir(s.Root), arch); aerr != nil {
			failed("rsi:dataset_archive_failed", aerr)
		}
		if cerr := s.settleCampaignContractOnClose(settleCtx, o); cerr != nil {
			failed("rsi:contract_settle_failed", cerr)
		}
	}
	return ok
}
