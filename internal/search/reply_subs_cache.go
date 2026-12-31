package search

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func filterDoneSubmissions(all []store.Submission) []store.Submission {
	if len(all) == 0 {
		return nil
	}
	out := make([]store.Submission, 0, len(all))
	for _, s := range all {
		if s.State == store.SubmissionDone {
			out = append(out, s)
		}
	}
	return out
}

// loadLedgerSanitizedArchive loads state.json and filters/augments it against the authoritative SQLite ledger
// so unaccepted nodes, confirm-demoted candidates, and confirmed pruned variants are always consistent.
func loadLedgerSanitizedArchive(ctx context.Context, o *openCampaign) (*Archive, error) {
	return loadLedgerSanitizedArchiveWithSubs(ctx, o, nil)
}

func loadLedgerSanitizedArchiveWithSubs(ctx context.Context, o *openCampaign, preloadedAll []store.Submission) (*Archive, error) {
	arch, err := loadRawCampaignArchive(ctx, o)
	if err != nil || arch == nil || o.DB == nil {
		return arch, err
	}
	var done []store.Submission
	if preloadedAll != nil {
		done = filterDoneSubmissions(preloadedAll)
	} else {
		done, err = o.DB.ListSubmissions(ctx, o.ID, store.SubmissionDone)
		if err != nil {
			return nil, err
		}
	}
	vouched, retests, err := collectAcceptedSubmissions(done)
	if err != nil {
		return nil, err
	}
	rebaseArchive(arch, done, o.spec.Optimize.Cases)
	applyLedgerRetests(o, arch, vouched, retests)
	reconcileArchiveCandidates(arch, vouched, retests)
	arch.rebuildDerived()
	arch.RebuildPerCaseBest()
	return arch, nil
}

func loadRawCampaignArchive(ctx context.Context, o *openCampaign) (*Archive, error) {
	if o == nil {
		return nil, errors.New("nil campaign")
	}
	if o.DB != nil {
		if err := commitPendingState(ctx, o.DB, filepath.Join(o.Dir, "state.json")); err != nil {
			return nil, err
		}
	}
	arch, err := LoadArchive(filepath.Join(o.Dir, "state.json"))
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	return arch, nil
}

func collectAcceptedSubmissions(done []store.Submission) (map[string]bool, map[string]RetestedCandidate, error) {
	vouched := make(map[string]bool, len(done))
	retests := make(map[string]RetestedCandidate)
	for _, s := range done {
		vouched[s.ID] = true
		if s.Purpose != store.PurposeConfirm {
			continue
		}
		var out ConfirmOutcome
		if err := json.Unmarshal([]byte(s.ResultJSON), &out); err != nil {
			return nil, nil, fmt.Errorf("submission %s has an unreadable result: %w", s.ID, err)
		}
		for _, t := range out.Retested {
			retests[t.ID] = t
		}
		recordPrunedReplacements(retests, out.Retested)
	}
	return vouched, retests, nil
}

// recordPrunedReplacements lets a confirmed pruned variant take the place of its original, which was not re-tested itself.
func recordPrunedReplacements(retests map[string]RetestedCandidate, retested []RetestedCandidate) {
	for _, t := range retested {
		if _, own := retests[t.PrunedFrom]; t.PrunedFrom != "" && t.Confirmed && !own {
			retests[t.PrunedFrom] = RetestedCandidate{
				ID:     t.PrunedFrom,
				Reason: "replaced by its pruned variant " + t.ID,
			}
		}
	}
}

func applyLedgerRetests(o *openCampaign, arch *Archive, vouched map[string]bool, retests map[string]RetestedCandidate) {
	for _, t := range retests {
		if t.PrunedFrom == "" || !t.Confirmed || !vouched[t.PrunedFrom] {
			continue
		}
		orig := arch.byID[t.PrunedFrom]
		if orig == nil || arch.byID[t.ID] != nil {
			continue
		}
		v := *orig
		v.ID, v.SourceHash, v.Valid, v.EpisodeID, v.StaleSource = t.ID, t.SourceSHA, true, "", ""
		v.SourcePath = o.SourcePath(t.SourceSHA, filepath.Ext(orig.SourcePath))
		if _, serr := os.Stat(v.SourcePath); serr == nil {
			arch.All = append(arch.All, &v)
			arch.byID[v.ID] = &v
			vouched[t.ID] = true
		}
	}
}

// rebaseArchive takes the latencies of scored candidates from the ledger, which holds the baseline of each run. An
// archive that an older version wrote has raw latencies.
func rebaseArchive(arch *Archive, done []store.Submission, cases []int) {
	root := arch.byID["root"]
	if root == nil || !hasCompleteLatencies(root.CaseLatenciesUs, cases) {
		return
	}
	for _, sub := range done {
		c := arch.byID[sub.ID]
		if c == nil || c == root || sub.Purpose != campaign.PurposeScore || len(c.CaseLatenciesUs) == 0 ||
			extractScoreBaselineUs(sub.ResultJSON, cases) == nil {
			continue
		}
		if lats := submissionLatenciesOn(sub.ResultJSON, cases, root.CaseLatenciesUs); lats != nil {
			c.CaseLatenciesUs = lats
		}
	}
	// The ledger has no submission for a pruned variant, which carries the latencies of its original.
	for _, c := range arch.All {
		if orig := arch.byID[prunedFrom(c.ID)]; orig != nil && len(c.CaseLatenciesUs) > 0 {
			c.CaseLatenciesUs = maps.Clone(orig.CaseLatenciesUs)
		}
	}
}

func reconcileArchiveCandidates(arch *Archive, vouched map[string]bool, retests map[string]RetestedCandidate) {
	for _, c := range arch.All {
		if c.ID != "root" && !vouched[c.ID] {
			c.StaleSource = "the ledger has no accepted result for it"
			c.Valid, c.Confirmed, c.CaseVerdicts = false, nil, nil
			continue
		}
		if t, ok := retests[c.ID]; ok {
			c.Confirmed, c.ConfirmGainPct, c.ConfirmReason, c.ConfirmEvidence = &t.Confirmed, &t.GainPct, t.Reason, t.Evidence
			if t.Confirmed && !c.Valid {
				c.Verdict, c.SpeedupPct = "GAIN", t.GainPct
			}
			c.Valid = t.Confirmed
		}
	}
}

func (o *openCampaign) computeInlineNextState(ctx context.Context, current store.Submission, allSubs []store.Submission) *SubmissionNextState {
	trailingBarren := computeTrailingBarren(allSubs)
	minPivotTurns := 2
	if pol := activeHintPolicyForRoot(filepath.Dir(o.Dir)); pol.StagnationPivotTurns > 0 {
		minPivotTurns = pol.StagnationPivotTurns
	}

	arch, err := loadLedgerSanitizedArchiveWithSubs(ctx, o, allSubs)
	if err != nil || arch == nil {
		return &SubmissionNextState{
			ParentID:          "root",
			ParentPath:        o.baseline,
			ResidualDiagnosis: buildOnlineResidualDiagnosis(allSubs, false, trailingBarren, minPivotTurns),
		}
	}
	ns := &SubmissionNextState{
		ParentID:   "root",
		ParentPath: o.baseline,
	}
	ns.DominantBound, ns.PhysicalRooflinePct, ns.SaturatedBuckets = ClassifySubmissionBottleneck(current.ResultJSON)
	root := arch.byID["root"]
	best := arch.Best()
	promotedBest := hasPromotedBest(best)
	if promotedBest {
		ns.ParentID = best.ID
		if best.SourcePath != "" {
			ns.ParentPath = best.SourcePath
		}
		ns.BestID = best.ID
		ns.BestGainPct = round3(best.SpeedupPct)
	}
	cases := o.spec.Optimize.Cases
	ns.LaggingCases = laggingCasesVsRoot(cases, root, best)
	if len(cases) >= 2 && root != nil && best != nil && len(best.CaseLatenciesUs) > 0 {
		ns.ComplementaryWinCases = complementaryWinCases(current, cases, root.CaseLatenciesUs, best.CaseLatenciesUs)
		oracleBest := oracleBestLatencies(allSubs, cases, root.CaseLatenciesUs, best.CaseLatenciesUs)
		ns.SynthesisHeadroomPct = synthesisHeadroomPct(cases, root.CaseLatenciesUs, best.CaseLatenciesUs, oracleBest)
	}
	ns.ArchivePivot = selectHeterogeneousArchivePivot(arch, cases, trailingBarren, minPivotTurns)
	ns.ResidualDiagnosis = buildOnlineResidualDiagnosis(allSubs, promotedBest, trailingBarren, minPivotTurns)
	ns.HotspotProfile, ns.ProfileTier = o.resolveActiveHotspotProfile(allSubs, current, best)
	return ns
}

func hasPromotedBest(best *Candidate) bool {
	return best != nil && best.ID != "" && best.ID != "root"
}

type caseSpeedEntry struct {
	cid int
	spd float64
}

func cmpCaseSpeed(a, b caseSpeedEntry) int {
	if a.spd < b.spd {
		return -1
	}
	if a.spd > b.spd {
		return 1
	}
	return a.cid - b.cid
}

func laggingCasesVsRoot(cases []int, root, best *Candidate) []int {
	if len(cases) <= 1 || root == nil || !hasPromotedBest(best) || len(best.CaseLatenciesUs) == 0 {
		return nil
	}
	var spds []caseSpeedEntry
	for _, cid := range cases {
		bu, cu := root.CaseLatenciesUs[cid], best.CaseLatenciesUs[cid]
		if bu > 0 && cu > 0 {
			spds = append(spds, caseSpeedEntry{cid: cid, spd: bu / cu})
		}
	}
	slices.SortFunc(spds, cmpCaseSpeed)
	out := make([]int, 0, min(4, len(spds)))
	for i := 0; i < min(4, len(spds)); i++ {
		out = append(out, spds[i].cid)
	}
	return out
}

func complementaryWinCases(current store.Submission, cases []int, rootLats, bestLats map[int]float64) []int {
	if current.Purpose != campaign.PurposeScore {
		return nil
	}
	v := resultVerdict(current)
	if !verify.IsSlowerVerdict(v) || !isCorrectMixedScoreResult(current.ResultJSON, len(cases)) {
		return nil
	}
	curLats := submissionLatenciesOn(current.ResultJSON, cases, rootLats)
	if len(curLats) != len(cases) {
		return nil
	}
	var wins []int
	for _, cid := range cases {
		bu, cu := bestLats[cid], curLats[cid]
		if bu > 0 && cu > 0 && cu <= bu*0.95 {
			wins = append(wins, cid)
		}
	}
	return wins
}

func eligibleSynthesisScoreSub(sub store.Submission, numCases int) bool {
	return sub.Purpose == campaign.PurposeScore && !sub.ZeroGPUT0 && isSynthesizableSubmissionVerdict(sub, numCases)
}

func oracleBestLatencies(allSubs []store.Submission, cases []int, rootLats, bestLats map[int]float64) map[int]float64 {
	oracleBest := make(map[int]float64, len(cases))
	for _, cid := range cases {
		if u := bestLats[cid]; u > 0 {
			oracleBest[cid] = u
		}
	}
	for _, sub := range filterDoneSubmissions(allSubs) {
		if !eligibleSynthesisScoreSub(sub, len(cases)) {
			continue
		}
		cl := submissionLatenciesOn(sub.ResultJSON, cases, rootLats)
		if len(cl) != len(cases) {
			continue
		}
		for _, cid := range cases {
			if u := cl[cid]; u > 0 && (oracleBest[cid] <= 0 || u < oracleBest[cid]) {
				oracleBest[cid] = u
			}
		}
	}
	return oracleBest
}

func synthesisHeadroomPct(cases []int, rootLats, bestLats, oracleBest map[int]float64) float64 {
	var champLog, oracleLog float64
	for _, cid := range cases {
		ru, cu, ou := rootLats[cid], bestLats[cid], oracleBest[cid]
		if ru <= 0 || cu <= 0 || ou <= 0 {
			return 0
		}
		champLog += math.Log(ru / cu)
		oracleLog += math.Log(ru / ou)
	}
	champGeo := math.Exp(champLog / float64(len(cases)))
	oracleGeo := math.Exp(oracleLog / float64(len(cases)))
	if champGeo > 0 && oracleGeo > champGeo*1.005 {
		return round3(100.0 * (oracleGeo/champGeo - 1.0))
	}
	return 0
}
