package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// hitSuffix replaces the colon of a reference that the agent was shown but did not open: "note_hit:x". Such a
// reference stays in the audit trail and scores nothing.
const hitSuffix = "_hit:"

// settlementEffects is the part of a decision that lives in files. It is stored with the decision, so every
// delivery writes the same values, whatever has happened to the campaign since.
type settlementEffects struct {
	SourceSHA   string   `json:"source_sha,omitempty"`
	ContextRefs []string `json:"context_refs,omitempty"` // no longer pending for the workers that submitted the source
	Credited    bool     `json:"credited,omitempty"`     // the source has scored, so a resubmission does not
	BestGainPct *float64 `json:"best_gain_pct,omitempty"`
	Gained      bool     `json:"gained,omitempty"`
	MemoryKeys  []string `json:"memory_keys,omitempty"`
	RatchetIDs  []string `json:"ratchet_ids,omitempty"`
}

// settleSubmissionAttribution is the only place where a submission scores the experience that it used. The
// decision and the counters in the database are one transaction. The files follow, and a later call finishes
// what an interrupted one left.
func (s *CampaignService) settleSubmissionAttribution(ctx context.Context, o *openCampaign, sub store.Submission) {
	if o == nil || o.DB == nil {
		return
	}
	ctx = context.WithoutCancel(ctx)
	defer s.deliverSettlements(ctx, o)
	if !sub.Terminal() || sub.State != store.SubmissionDone || sub.SettledAt != "" ||
		sub.Purpose == store.PurposeConfirm || sub.Purpose == campaign.PurposeAblate {
		return
	}
	verdict, stage, _ := parseSubmissionDiag(sub)
	if !settles(verdict) {
		return
	}
	// The lock keeps the decision and the state that it reads together: the evaluation worker and a client that
	// waited for the same result both get here.
	var settleErr error
	err := updateSessionAttribution(ctx, o.Dir, func(st *sessionAttributionState) {
		if _, settleErr = applyPendingToSession(ctx, o, st); settleErr != nil {
			return
		}
		d, eff, final := decideSettlement(st, o.ID, sub, verdict, stage)
		if !final {
			return
		}
		raw, merr := json.Marshal(eff)
		if merr != nil {
			settleErr = merr
			return
		}
		d.EffectsJSON = string(raw)
		if _, settleErr = o.DB.SettleAttribution(ctx, d); settleErr != nil {
			return
		}
		settlementStep("decision")
		if _, settleErr = applyPendingToSession(ctx, o, st); settleErr != nil {
			return
		}
		if len(d.Playbook) > 0 {
			for _, scope := range []string{o.ID, "global"} {
				if _, perr := o.DB.PrunePlaybook(ctx, scope, 24, 2); perr != nil {
					recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:playbook_prune_failed", perr)
				}
			}
		}
	})
	if err = errors.Join(err, settleErr); err != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:session_attribution_failed", err)
	}
}

// settles reports whether a verdict decides anything about the advice that a submission followed.
func settles(verdict string) bool {
	return verdict != "" && verdict != "EVALUATION_ERROR" && !memory.IsUndecidedVerdict(verdict)
}

// decideSettlement judges one submission. It is not final for a quick win, which waits for the full score.
func decideSettlement(st *sessionAttributionState, campaignID string, sub store.Submission, verdict, stage string) (store.AttributionSettlement, settlementEffects, bool) {
	seen := appendRefs(appendRefs(nil, sub.EvidenceRefs...), sub.InjectedContext...)
	// What the quick win of the same source adopted counts as cited here.
	adopted := adoptedRefs(appendRefs(slices.Clone(sub.EvidenceRefs), st.QuickTentativeRefs[sub.SourceSHA256]...), sub.InjectedContext)
	gained := verdict == "GAIN" || verdict == "PASS_FASTER"
	failure := verify.CanonicalVerdict(verdict, stage)
	compiledOK := stage != "T0" && stage != "compile" && failure != "COMPILE_ERROR" && failure != "REJECTED_T0" && failure != "REJECTED_BY_EDIT_RULES"
	d := store.AttributionSettlement{SubmissionID: sub.ID, CampaignID: campaignID, ContextRefs: seen, CompiledOK: compiledOK, Gained: gained}
	eff := settlementEffects{SourceSHA: sub.SourceSHA256, ContextRefs: seen, Gained: gained}
	if sub.SourceSHA256 != "" && st.CreditedSHAs[sub.SourceSHA256] {
		return d, eff, true
	}

	// ProcEvo checklist maturity gate: a single-case quick PASS_FASTER stays tentative. It must not credit the
	// source or its references before the full-suite score.
	if sub.Purpose == campaign.PurposeQuick && gained {
		if sub.SourceSHA256 != "" && len(adopted) > 0 {
			st.QuickTentativeRefs[sub.SourceSHA256] = adopted
		}
		return d, eff, false
	}

	// A pair is a prediction, so every decided outcome scores it, also a small loss.
	for _, ref := range adopted {
		if id, ok := strings.CutPrefix(ref, "pair:"); ok {
			if pid, err := strconv.ParseInt(id, 10, 64); err == nil {
				d.PairIDs = append(d.PairIDs, pid)
			}
		}
	}
	_, _, diag := parseSubmissionDiag(sub)
	harmful := !gained && !memory.IsSourceSlip(failure, diag) && (!compiledOK || failure == "INCORRECT" || extractGainPct(sub.ResultJSON) <= -8.0)
	if !gained && !harmful {
		return d, eff, true
	}
	eff.Credited = sub.SourceSHA256 != "" && len(adopted) > 0

	// ProcEvo historical-best progress gate: compare against the baseline gain, not the parent delta, so a new
	// global champion that improves on an earlier one still counts as helpful. The best also moves for a
	// submission without references, because later ones are compared with it.
	if sub.Purpose == campaign.PurposeScore && gained {
		baseGain := extractBaselineGainPct(sub.ResultJSON)
		if baseGain <= 0 || (st.HasBestGain && baseGain < st.BestGainPct-1.0) {
			return d, eff, true
		}
		if !st.HasBestGain || baseGain > st.BestGainPct {
			eff.BestGainPct = &baseGain
		}
	}

	action := "bump_harmful"
	if gained {
		action = "bump_helpful"
	}
	for _, ref := range adopted {
		kind, id, _ := strings.Cut(ref, ":")
		switch {
		case strings.HasPrefix(ref, "pb-"):
			d.Playbook = append(d.Playbook, store.PlaybookDelta{Action: action, ID: ref, CampaignID: campaignID, SubmissionID: sub.ID})
		case id == "":
		case kind == "kb":
			eff.RatchetIDs = append(eff.RatchetIDs, id)
		case kind == "exp":
			eff.RatchetIDs = append(eff.RatchetIDs, ref)
		case kind == "note" || kind == "ep":
			eff.RatchetIDs = append(eff.RatchetIDs, ref)
			eff.MemoryKeys = append(eff.MemoryKeys, ref)
		}
	}
	return d, eff, true
}

// adoptedRefs selects what a submission is responsible for: what it cites and what the agent opened by ID. Search
// hits and the experience that the engine puts into the prompt (pb-, pair:, exp:) count only when cited.
func adoptedRefs(cited, shown []string) []string {
	var out []string
	for _, ref := range cited {
		out = appendRefs(out, canonicalCitation(ref, shown))
	}
	for _, ref := range shown {
		if isKnowledgeRef(ref) {
			out = appendRefs(out, canonicalCitation(ref, nil))
		}
	}
	return out
}

func isKnowledgeRef(ref string) bool {
	return strings.HasPrefix(ref, "kb:") || strings.HasPrefix(ref, "note:") || strings.HasPrefix(ref, "ep:")
}

// canonicalCitation gives a cited ID the prefix that the counters use. An agent may cite the bare ID that a tool
// printed, so the prefix comes from what the agent was shown.
func canonicalCitation(ref string, shown []string) string {
	ref = strings.TrimSpace(ref)
	if strings.HasPrefix(ref, "note:") || strings.HasSuffix(ref, ".md") && !isKnowledgeRef(ref) {
		return memory.NormalizeUsageKey(ref)
	}
	for _, kind := range []string{"kb", "note", "ep", "exp", "pair"} {
		for _, sep := range []string{":", hitSuffix, "_idx:"} {
			if slices.Contains(shown, kind+sep+ref) {
				return kind + ":" + ref
			}
		}
	}
	return ref
}

// applyPendingToSession brings the session state up to every stored decision and returns the ones that still
// need delivery. The caller holds the state lock.
func applyPendingToSession(ctx context.Context, o *openCampaign, st *sessionAttributionState) ([]store.PendingAttribution, error) {
	pending, err := o.DB.PendingAttributions(ctx, o.ID)
	if err != nil {
		return nil, err
	}
	applied := make(map[string]bool, len(pending)) // forgets the decisions that need no delivery any more
	for _, p := range pending {
		if !st.AppliedDeliveries[p.DeliveryID] {
			var eff settlementEffects
			if err := json.Unmarshal([]byte(p.EffectsJSON), &eff); err != nil {
				return nil, fmt.Errorf("settlement of %s: %w", p.SubmissionID, err)
			}
			st.apply(eff)
		}
		applied[p.DeliveryID] = true
	}
	st.AppliedDeliveries = applied
	return pending, nil
}

func (st *sessionAttributionState) apply(eff settlementEffects) {
	st.consume(eff.SourceSHA, eff.ContextRefs)
	if eff.Credited {
		delete(st.QuickTentativeRefs, eff.SourceSHA)
		st.CreditedSHAs[eff.SourceSHA] = true
	}
	if g := eff.BestGainPct; g != nil && (!st.HasBestGain || *g > st.BestGainPct) {
		st.BestGainPct, st.HasBestGain = *g, true
	}
}

// deliverSettlements writes stored decisions to the session state and to the shared counters. The process may
// stop anywhere: a decision stays pending until all of it is written, and each file recognizes a delivery that
// it already has.
func (s *CampaignService) deliverSettlements(ctx context.Context, o *openCampaign) {
	pending, err := o.DB.PendingAttributions(ctx, o.ID)
	if err == nil && len(pending) > 0 {
		var perr error
		err = updateSessionAttribution(ctx, o.Dir, func(st *sessionAttributionState) {
			pending, perr = applyPendingToSession(ctx, o, st)
		})
		err = errors.Join(err, perr)
	}
	if err != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:session_attribution_failed", err)
		return
	}
	for _, p := range pending {
		if err := s.deliverSettlement(ctx, o, p); err != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "rsi:settlement_delivery_failed", err)
		}
	}
}

func (s *CampaignService) deliverSettlement(ctx context.Context, o *openCampaign, p store.PendingAttribution) error {
	var eff settlementEffects
	if err := json.Unmarshal([]byte(p.EffectsJSON), &eff); err != nil {
		return fmt.Errorf("settlement of %s: %w", p.SubmissionID, err)
	}
	settlementStep("session")
	if len(eff.MemoryKeys) > 0 {
		memDir := strings.TrimSpace(o.spec.Optimize.MemoryRoot)
		if memDir == "" && s.Root != "" {
			memDir = store.MemoryDir(s.Root)
		}
		if memDir != "" && !store.IsDisabledPath(memDir) {
			// Without a memory store there is nothing to count.
			if _, err := os.Stat(memDir); err == nil {
				if err := memory.RecordOutcomeAtRoot(memDir, p.DeliveryID, eff.MemoryKeys, eff.Gained); err != nil {
					return err
				}
			} else if !errors.Is(err, fs.ErrNotExist) {
				return err
			}
		}
	}
	settlementStep("usage")
	var evs []store.RSIEvent
	if len(eff.RatchetIDs) > 0 && s.Root != "" {
		evicted, err := updateRatchetPool(ctx, store.RSIDir(s.Root), p.DeliveryID, eff.RatchetIDs, eff.Gained)
		if err != nil {
			return err
		}
		for _, it := range evicted {
			detail, err := json.Marshal(map[string]any{"rule": it.EvictReason, "trials": it.Trials, "passes": it.Passes, "shadow": it.Shadow})
			if err != nil {
				return err
			}
			evs = append(evs, store.RSIEvent{Layer: store.RSILayerGate, Kind: "evict", SubjectID: it.ID, Scope: o.ID, Delta: 1, Detail: string(detail)})
		}
	}
	settlementStep("ratchet")
	return o.DB.ConfirmAttributionDelivery(ctx, p.DeliveryID, evs...)
}

// settlementStep marks a point where a test stops the process.
var settlementStep = func(string) {}

// updateRatchetPool counts one trial per card and returns the cards that this delivery evicted. Every campaign
// under the root shares the two files. Repeating a delivery changes nothing and returns the same cards.
func updateRatchetPool(ctx context.Context, rsiDir, delivery string, ids []string, passed bool) ([]rsi.RatchetItem, error) {
	if rsiDir == "" || len(ids) == 0 {
		return nil, nil
	}
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		return nil, err
	}
	var evicted []rsi.RatchetItem
	err := withStateLock(ctx, store.RatchetPoolPath(rsiDir), func() error {
		var uerr error
		evicted, uerr = updateRatchetFiles(rsiDir, delivery, ids, passed)
		return uerr
	})
	return evicted, err
}

func readRatchetFile(path string) ([]rsi.RatchetItem, error) {
	b, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) || err == nil && len(strings.TrimSpace(string(b))) == 0 {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var items []rsi.RatchetItem
	if uerr := json.Unmarshal(b, &items); uerr != nil {
		return nil, errors.Join(fmt.Errorf("corrupt ratchet file, backed up as %s.corrupt: %w", path, uerr), os.WriteFile(path+".corrupt", b, 0o644))
	}
	return items, nil
}

func writeRatchetFile(path string, items []rsi.RatchetItem) error {
	b, err := json.MarshalIndent(items, "", "  ")
	if err != nil {
		return err
	}
	return proc.WriteFileAtomic(path, append(b, '\n'), 0o644)
}

func updateRatchetFiles(rsiDir, delivery string, ids []string, passed bool) ([]rsi.RatchetItem, error) {
	poolPath, evictPath := store.RatchetPoolPath(rsiDir), store.RatchetEvictedPath(rsiDir)
	pool, err := readRatchetFile(poolPath)
	if err != nil {
		return nil, err
	}
	gone, err := readRatchetFile(evictPath)
	if err != nil {
		return nil, err
	}
	// An eviction that stopped between the two files left its cards in the pool. A card that started again since
	// then has an outcome that the evicted entry lacks.
	pool = slices.DeleteFunc(pool, func(it rsi.RatchetItem) bool {
		g := slices.IndexFunc(gone, func(g rsi.RatchetItem) bool { return g.ID == it.ID && g.EvictedBy != "" })
		return g >= 0 && len(appendRefs(slices.Clone(gone[g].Deliveries), it.Deliveries...)) == len(gone[g].Deliveries)
	})
	now := time.Now().UTC().Format(time.RFC3339)
	// The shadow verdict only informs, so a missing verifier leaves the settlement and the rule as they are.
	vc, verr := verify.NewClient("")
	if verr != nil {
		vc = nil
	} else {
		defer vc.Close()
	}
	for _, id := range ids {
		byID := func(it rsi.RatchetItem) bool { return it.ID == id }
		i := slices.IndexFunc(pool, byID)
		if slices.ContainsFunc(gone, func(g rsi.RatchetItem) bool { return byID(g) && slices.Contains(g.Deliveries, delivery) }) {
			continue // counted, then evicted
		}
		if i < 0 {
			i = len(pool)
			pool = append(pool, rsi.RatchetItem{ID: id})
		}
		it := &pool[i]
		if slices.Contains(it.Deliveries, delivery) {
			continue
		}
		it.Deliveries = append(it.Deliveries, delivery)
		it.AddOutcome(passed)
		if vc != nil {
			it.UpdateShadow(vc)
		} else {
			it.Shadow = &rsi.RatchetShadow{Trials: len(it.Outcomes), Unavailable: verify.ClipHead(verr.Error(), 200)}
		}
		it.LastUpdated = now
	}
	kept, evicted, err := rsi.RatchetEvict(pool, rsi.RatchetConfig{}, 0.0)
	if err != nil {
		return nil, err
	}
	// The evicted cards are written first, so a stop between the two files loses no card. The next call, for any
	// delivery, finishes the eviction above.
	if len(evicted) > 0 {
		for _, it := range evicted {
			it.EvictedBy = delivery
			if i := slices.IndexFunc(gone, func(g rsi.RatchetItem) bool { return g.ID == it.ID }); i >= 0 {
				it.Deliveries = appendRefs(slices.Clone(gone[i].Deliveries), it.Deliveries...)
				gone[i] = it
			} else {
				gone = append(gone, it)
			}
		}
		if err := writeRatchetFile(evictPath, gone); err != nil {
			return nil, err
		}
		settlementStep("evicted")
	}
	if err := writeRatchetFile(poolPath, kept); err != nil {
		return nil, err
	}
	var out []rsi.RatchetItem
	for _, it := range gone {
		if it.EvictedBy == delivery {
			out = append(out, it)
		}
	}
	return out, nil
}
