package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

const sessionAttributionFile = "active_context_refs.json"

var sessionAttrMu sync.Mutex

type sessionAttributionState struct {
	PendingRefs        []string            `json:"pending_refs,omitempty"`
	ReadKBCards        map[string]bool     `json:"read_kb_cards,omitempty"`
	CreditedSHAs       map[string]bool     `json:"credited_shas,omitempty"`
	BestGainPct        float64             `json:"best_gain_pct,omitempty"`
	HasBestGain        bool                `json:"has_best_gain,omitempty"`
	QuickTentativeRefs map[string][]string `json:"quick_tentative_refs,omitempty"`
}

func loadSessionAttribution(campaignDir string) sessionAttributionState {
	st := sessionAttributionState{
		ReadKBCards:        make(map[string]bool),
		CreditedSHAs:       make(map[string]bool),
		QuickTentativeRefs: make(map[string][]string),
	}
	if campaignDir == "" {
		return st
	}
	b, err := os.ReadFile(filepath.Join(campaignDir, sessionAttributionFile))
	if err != nil {
		return st
	}
	_ = json.Unmarshal(b, &st)
	if st.ReadKBCards == nil {
		st.ReadKBCards = make(map[string]bool)
	}
	if st.CreditedSHAs == nil {
		st.CreditedSHAs = make(map[string]bool)
	}
	if st.QuickTentativeRefs == nil {
		st.QuickTentativeRefs = make(map[string][]string)
	}
	return st
}

func saveSessionAttribution(campaignDir string, st sessionAttributionState) {
	if campaignDir == "" {
		return
	}
	b, err := json.Marshal(st)
	if err != nil {
		return
	}
	p := filepath.Join(campaignDir, sessionAttributionFile)
	tmp := p + ".tmp"
	if os.WriteFile(tmp, b, 0o644) == nil {
		_ = os.Rename(tmp, p)
	}
}

func addPendingSessionRefs(campaignDir string, refs ...string) {
	if campaignDir == "" || len(refs) == 0 {
		return
	}
	sessionAttrMu.Lock()
	defer sessionAttrMu.Unlock()
	st := loadSessionAttribution(campaignDir)
	for _, raw := range refs {
		ref := strings.TrimSpace(raw)
		if ref == "" {
			continue
		}
		if strings.HasPrefix(ref, "kb:") {
			st.ReadKBCards[strings.TrimPrefix(ref, "kb:")] = true
		}
		if !slices.Contains(st.PendingRefs, ref) {
			st.PendingRefs = append(st.PendingRefs, ref)
		}
	}
	if len(st.PendingRefs) > 16 {
		st.PendingRefs = st.PendingRefs[len(st.PendingRefs)-16:]
	}
	saveSessionAttribution(campaignDir, st)
}

func recordRecalledSessionRefs(campaignDir string, lh *longHorizonEngine) {
	if campaignDir == "" || lh == nil {
		return
	}
	var refs []string
	for _, bid := range lh.lastRecalledBulletIDs {
		if strings.TrimSpace(bid) != "" {
			refs = append(refs, strings.TrimSpace(bid))
		}
	}
	for _, pid := range lh.lastRecalledPairIDs {
		if pid > 0 {
			refs = append(refs, fmt.Sprintf("pair:%d", pid))
		}
	}
	addPendingSessionRefs(campaignDir, refs...)
}

func mergeSessionAttributionRefs(campaignDir string, explicit []string) []string {
	var merged []string
	add := func(r string) {
		r = strings.TrimSpace(r)
		if r != "" && !slices.Contains(merged, r) {
			merged = append(merged, r)
		}
	}
	for _, e := range explicit {
		add(e)
	}
	st := loadSessionAttribution(campaignDir)
	for _, p := range st.PendingRefs {
		add(p)
	}
	return merged
}

var _ tools.ContextReadObserver = (*CampaignService)(nil)

// ObserveContextRead records read-only KB/memory lookups inside the active campaign directory
// so subsequent submissions carry automatic white-box attribution even when evidence_refs is omitted.
func (s *CampaignService) ObserveContextRead(ctx context.Context, tool string, rawArgs json.RawMessage) {
	if s == nil || s.Root == "" {
		return
	}
	var args struct {
		Campaign string `json:"campaign"`
		ID       string `json:"id"`
		Query    string `json:"query"`
	}
	_ = json.Unmarshal(rawArgs, &args)
	var ref string
	switch tool {
	case "kb_get":
		if strings.TrimSpace(args.ID) != "" {
			ref = "kb:" + strings.TrimSpace(args.ID)
		}
	case "recall":
		if strings.TrimSpace(args.Query) != "" {
			ref = "recall:" + strings.TrimSpace(args.Query)
		}
	}
	if ref == "" {
		return
	}
	o, closeDB, err := s.open(ctx, args.Campaign)
	if err == nil {
		defer closeDB()
		addPendingSessionRefs(o.Dir, ref)
		return
	}
	if strings.TrimSpace(args.Campaign) == "" {
		db, derr := s.openDB()
		if derr != nil {
			return
		}
		defer db.Close()
		active, aerr := db.ActiveCampaigns(ctx)
		if aerr != nil {
			return
		}
		for _, cid := range active {
			addPendingSessionRefs(filepath.Join(s.Root, cid), ref)
		}
	}
}

func resolveCampaignVerifierRules(root, currentDir string) (dir string, rulesPath string) {
	var candidates []string
	if strings.TrimSpace(currentDir) != "" && !isDisabledMemoryRoot(currentDir) {
		candidates = append(candidates, strings.TrimSpace(currentDir))
	}
	if strings.TrimSpace(root) != "" {
		candidates = append(candidates,
			store.RSIDir(root),
			filepath.Join(harness.LiveHarnessDir(root), "kb"),
		)
	}
	for _, cand := range candidates {
		rp := harness.VerifierRulesPath(cand)
		if _, err := os.Stat(rp); err == nil {
			if absDir, aerr := filepath.Abs(cand); aerr == nil {
				cand = absDir
			}
			if absRP, aerr := filepath.Abs(rp); aerr == nil {
				rp = absRP
			}
			return cand, rp
		}
	}
	return currentDir, ""
}

func (s *CampaignService) activeHintPolicy() harness.HintPolicy {
	if s == nil || s.Root == "" {
		return harness.DefaultHintPolicy()
	}
	_, pol := harness.LoadLiveSurface(harness.LiveHarnessDir(s.Root))
	return pol
}

func warmStartCampaignExperience(ctx context.Context, db *store.DB, campaignID, arch, campaignDir string) {
	if db == nil || strings.TrimSpace(campaignID) == "" {
		return
	}
	_, _ = datarsi.WarmStartCampaignPlaybook(ctx, db, store.PlaybookTransferRequest{
		SourceScopes:     []string{"global"},
		TargetCampaignID: campaignID,
		TargetArch:       arch,
		MaxSelect:        6,
	}, filepath.Join(campaignDir, "workloads.json"))
}

func (s *CampaignService) settleSubmissionAttribution(ctx context.Context, o *openCampaign, sub store.Submission) {
	if o == nil || o.DB == nil || !sub.Terminal() || sub.State != store.SubmissionDone ||
		sub.Purpose == store.PurposeConfirm || sub.Purpose == campaign.PurposeAblate {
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
	sessionAttrMu.Lock()
	defer sessionAttrMu.Unlock()
	refs := mergeSessionAttributionRefs(o.Dir, sub.EvidenceRefs)
	st := loadSessionAttribution(o.Dir)
	if sub.SourceSHA256 != "" && len(st.QuickTentativeRefs[sub.SourceSHA256]) > 0 {
		for _, qr := range st.QuickTentativeRefs[sub.SourceSHA256] {
			qr = strings.TrimSpace(qr)
			if qr != "" && !slices.Contains(refs, qr) {
				refs = append(refs, qr)
			}
		}
	}
	if len(refs) == 0 {
		return
	}
	if sub.SourceSHA256 != "" && st.CreditedSHAs[sub.SourceSHA256] {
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
			st.QuickTentativeRefs[sub.SourceSHA256] = append([]string(nil), refs...)
			saveSessionAttribution(o.Dir, st)
		}
		return
	}

	if !gained && !isHarmful {
		return
	}

	// ProcEvo historical-best progress gate: compare against baseline gain (not parent delta)
	// so a new global champion improving over an earlier champion still earns bump_helpful.
	if sub.Purpose == campaign.PurposeScore && gained {
		baseGain := extractBaselineGainPct(sub.ResultJSON)
		if baseGain <= 0 || (st.HasBestGain && baseGain < st.BestGainPct-1.0) {
			if sub.SourceSHA256 != "" {
				delete(st.QuickTentativeRefs, sub.SourceSHA256)
				st.CreditedSHAs[sub.SourceSHA256] = true
			}
			st.PendingRefs = nil
			saveSessionAttribution(o.Dir, st)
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
	var kbUpdates []string
	for _, ref := range refs {
		ref = strings.TrimSpace(ref)
		switch {
		case strings.HasPrefix(ref, "pb-"):
			// When explicit score attribution already ran in appendAttribution, avoid double-bumping score pb- refs.
			if sub.Purpose == campaign.PurposeScore && slices.Contains(sub.EvidenceRefs, ref) {
				continue
			}
			pbDeltas = append(pbDeltas, store.PlaybookDelta{Action: action, ID: ref})
		case strings.HasPrefix(ref, "pair:"):
			if pid, err := strconv.ParseInt(strings.TrimPrefix(ref, "pair:"), 10, 64); err == nil && pid > 0 {
				_ = o.DB.RecordPairRetrievalOutcome(ctx, pid, compiledOK, gained)
			}
		case strings.HasPrefix(ref, "kb:"):
			kbID := strings.TrimPrefix(ref, "kb:")
			if kbID != "" {
				kbUpdates = append(kbUpdates, kbID)
			}
		}
	}
	if len(pbDeltas) > 0 {
		_ = o.DB.ApplyPlaybookDeltas(ctx, pbDeltas)
		_, _ = o.DB.PrunePlaybook(ctx, o.ID, 24, 2)
		_, _ = o.DB.PrunePlaybook(ctx, "global", 24, 2)
	}
	if len(kbUpdates) > 0 && s != nil && s.Root != "" {
		updateRatchetPool(store.RSIDir(s.Root), kbUpdates, gained)
	}
	if sub.SourceSHA256 != "" {
		delete(st.QuickTentativeRefs, sub.SourceSHA256)
		st.CreditedSHAs[sub.SourceSHA256] = true
	}
	st.PendingRefs = nil
	saveSessionAttribution(o.Dir, st)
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

func updateRatchetPool(rsiDir string, ids []string, passed bool) {
	if rsiDir == "" || len(ids) == 0 {
		return
	}
	_ = os.MkdirAll(rsiDir, 0o755)
	poolPath := filepath.Join(rsiDir, "ratchet_pool.json")
	var items []rsi.RatchetItem
	if b, err := os.ReadFile(poolPath); err == nil {
		_ = json.Unmarshal(b, &items)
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
	kept, _, err := rsi.RatchetEvict(items, rsi.RatchetConfig{}, 0.0)
	if err != nil {
		return
	}
	if b, err := json.MarshalIndent(kept, "", "  "); err == nil {
		_ = os.WriteFile(poolPath, append(b, '\n'), 0o644)
	}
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
	// Only re-wake when a prior submission was measured under a *different* explicit gate signature,
	// or when a prior guardrail-rejected candidate already beat the current floor threshold.
	if strings.Contains(prev.DedupKey, "|gate=") {
		return true
	}
	if !strings.Contains(curGateSig, ":guardrail:") && prev.ResultJSON != "" {
		var res struct {
			Verdict string  `json:"verdict"`
			GainPct float64 `json:"gain_pct"`
		}
		if json.Unmarshal([]byte(prev.ResultJSON), &res) == nil {
			if (res.Verdict == "GUARDRAIL_REJECT" || res.Verdict == "MIXED_EFFECT") && res.GainPct >= curFloorPct {
				return true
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
	purpose, candPath, parentID, parentSHA, family string,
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
	srcBytes, err := os.ReadFile(candPath)
	if err != nil || len(srcBytes) == 0 {
		return nil, false
	}
	candSHA := hashContent(string(srcBytes))
	normCases := append([]int{}, cases...)
	slices.Sort(normCases)
	normCases = slices.Compact(normCases)
	cj, _ := json.Marshal(normCases)
	gateSig := activeGateSignature(o)
	curFloorPct := activeFloorPct(o)
	candDedupKey := strings.Join([]string{purpose, candSHA, parentSHA, string(cj)}, "|")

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
	if prev.SourceSHA256 == candSHA && prev.Purpose == purpose && !isRetryableMeasurementSub(prev) {
		if eligibleForGateRetest(prev, gateSig, curFloorPct) {
			return nil, false
		}
		if !prev.Retryable && (prev.DedupKey == candDedupKey || prev.DedupKey == candDedupKey+"|gate="+gateSig) && hasUserFriction {
			// Idempotent client retry carrying user friction report: let o.Submit deduplicate silently.
			return nil, false
		}
		matched = prev
		sig = "stuck-loop:duplicate-source"
		text = fmt.Sprintf("Resubmitted identical source %s with the same purpose (%s) back-to-back.", prev.ID, purpose)
	} else if len(nonT0) >= 3 {
		b1, b2, b3 := nonT0[len(nonT0)-3], nonT0[len(nonT0)-2], nonT0[len(nonT0)-1]
		if b1.SourceSHA256 != "" && b2.SourceSHA256 != "" && b1.SourceSHA256 != b2.SourceSHA256 &&
			b3.SourceSHA256 == b1.SourceSHA256 && candSHA == b2.SourceSHA256 && !isRetryableMeasurementSub(b2) {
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
	query := strings.TrimSpace(sub.Family + " " + stage + " " + diag + " " + strings.Join(quickErrs.Errors, " "))
	if query == "" {
		query = verdict
	}
	st := loadSessionAttribution(o.Dir)

	cfg, closeAll, err := s.Connect(o.spec)
	if err == nil {
		defer closeAll()
		if cfg.KBStore != nil {
			hits := cfg.KBStore.SearchWithOptions(query, kb.SearchOptions{
				Limit:       4,
				RequireArch: arch,
			})
			if len(hits) == 0 && arch != "" {
				hits = cfg.KBStore.SearchWithOptions(arch, kb.SearchOptions{
					Limit:       4,
					RequireArch: arch,
				})
			}
			for _, h := range hits {
				if st.ReadKBCards[h.ID] {
					continue
				}
				line := fmt.Sprintf("[Micro-KB %s] %s — pull full card on demand via kb_get(id=%q)", h.ID, kb.FormatIndexLine(h), h.ID)
				if len(line) > maxBytes {
					line = line[:maxBytes-3] + "..."
				}
				addPendingSessionRefs(o.Dir, "kb:"+h.ID)
				out.hints = tools.ClampHints(append(out.hints, line))
				return
			}
		}
	}

	if o.DB != nil {
		pairs, perr := o.DB.QuerySlowFastPairsRanked(ctx, store.SlowFastQuery{
			ArchTag:            arch,
			BottleneckTag:      sub.Family,
			StrictHardwareVeto: arch != "",
			Mode:               "q2",
			Limit:              1,
		})
		if perr == nil && len(pairs) > 0 {
			p := pairs[0]
			tok := strings.TrimSpace(strings.ReplaceAll(p.DiffHunk, "\n", " "))
			line := fmt.Sprintf("[Micro-Pair #%d %s %+.1f%%] %s", p.ID, p.BottleneckTag, p.SpeedupPct, tok)
			if len(line) > maxBytes {
				line = line[:maxBytes-3] + "..."
			}
			addPendingSessionRefs(o.Dir, fmt.Sprintf("pair:%d", p.ID))
			out.hints = tools.ClampHints(append(out.hints, line))
		}
	}
}

// runCloseEpochRSI executes idempotent post-campaign Data/Rule RSI curation when a campaign closes:
// positive slow->fast pairs are VaG-masked unless CONFIRMED, while deterministic hard faults and
// repeated source anti-patterns update anti-strategy bullets and zero-FP verifier_rules.json.
func (s *CampaignService) runCloseEpochRSI(ctx context.Context, o *openCampaign) {
	if s == nil || o == nil || o.DB == nil {
		return
	}
	arch := campaignArchName(o.spec.Optimize)
	_, _ = datarsi.IngestCampaignLedger(ctx, o.DB, o.Dir, datarsi.IngestOptions{
		CampaignID:    o.ID,
		ArchTag:       arch,
		OracleVersion: "oracle-v2",
	})
	_, _ = datarsi.CurateOnline(ctx, o.DB, datarsi.OnlineCurateConfig{
		CampaignID:       o.ID,
		Scope:            o.ID,
		ArchTag:          arch,
		MinClusterRepeat: 2,
	})
	if strings.TrimSpace(s.Root) != "" {
		_, _ = harness.EvolveVerifierRules(ctx, o.DB, harness.RuleEvolutionConfig{
			CampaignID: o.ID,
			StateDir:   store.RSIDir(s.Root),
			MinRepeats: 2,
		})
	}
}
