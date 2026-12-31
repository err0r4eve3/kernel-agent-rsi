package datarsi

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

type ledgerSubmissionResult struct {
	Verdict       string   `json:"verdict"`
	Accepted      bool     `json:"accepted"`
	GainPct       float64  `json:"gain_vs_baseline_pct"`
	ParentGainPct float64  `json:"gain_vs_parent_pct"`
	WeightedSOL   float64  `json:"weighted_sol"`
	Stage         string   `json:"stage"`
	ErrorStage    string   `json:"error_stage"`
	Speedup       float64  `json:"objective_speedup"` // quick reports ratios instead of the two gains
	ParentSpeedup float64  `json:"parent_speedup"`
	Reason        string   `json:"reason"`
	Diagnostic    string   `json:"diagnostic"`
	Evidence      string   `json:"evidence"`
	Errors        []string `json:"errors"`
	AnomalyAudit  bool     `json:"anomaly_audit"`
	LibEffPct     float64  `json:"lib_eff_pct"`
	RooflineRho   float64  `json:"roofline_rho"`
	NRegs         *int     `json:"n_regs"`
	NSpills       *int     `json:"n_spills"`
	Cases         []struct {
		Case    int     `json:"case"`
		Verdict string  `json:"verdict"`
		GainPct float64 `json:"gain_pct"`
	} `json:"cases"`
}

// monotone reports whether no case got worse.
func (r ledgerSubmissionResult) monotone() *bool {
	verdicts := make([]string, len(r.Cases))
	for i, c := range r.Cases {
		verdicts[i] = c.Verdict
	}
	return MonotoneCases(verdicts)
}

// needsMoreThan reports whether the compiler counters of r are worse than those of its parent. Counters that
// were not read prove nothing.
func (r ledgerSubmissionResult) needsMoreThan(parent ledgerSubmissionResult) bool {
	worse := func(a, b *int) bool { return a != nil && b != nil && *a > *b }
	return worse(r.NSpills, parent.NSpills) || worse(r.NRegs, parent.NRegs)
}

type ledgerConfirmResult struct {
	SourceSHA  string         `json:"source_sha256"`
	Evidence   sourceEvidence `json:"evidence"`
	Verdict    string         `json:"verdict"`
	Champion   string         `json:"champion"`
	PrunedFrom string         `json:"pruned_from"`
	GainPct    float64        `json:"gain_vs_baseline_pct"`
	Retested   []struct {
		SourceSHA  string         `json:"source_sha256"`
		Evidence   sourceEvidence `json:"evidence"`
		ID         string         `json:"id"`
		PrunedFrom string         `json:"pruned_from"`
		Confirmed  bool           `json:"confirmed"`
		GainPct    float64        `json:"gain_vs_baseline_pct"`
	} `json:"retested"`
}

// IngestCampaignLedger ingests external-agent campaign_submissions and trace-verified
// campaign_frictions directly from SQLite into datarsi_trajectories and datarsi_failure_clusters.
//
// Verification-as-Generation (VaG) isolation: positive candidate trajectories (GAIN / PASS_FASTER)
// remain unmasked ONLY for full-suite `score` submissions in campaigns whose latest `confirm`
// submission succeeded with verdict=="CONFIRMED" (and was not refuted on fresh-seed retest) and that
// passed store.GainGate, which asks for a closed campaign with a supported claim.
// Positive trajectories from unconfirmed or NOT_CONFIRMED campaigns are recorded with
// MaskSample=true, MaskReason="unconfirmed_campaign" so they never leak into slow_fast_pairs,
// kb/curated cards, or RLVR post-training arms B/C/D, while T0/compile/numerical failure steps
// stay unmasked for failure clustering and rule mining.
func IngestCampaignLedger(ctx context.Context, db *store.DB, campaignDir string, opts IngestOptions) (IngestReport, error) {
	if db == nil {
		return IngestReport{}, fmt.Errorf("store db is nil")
	}
	opts = normalizeOpts(opts)

	contract, contractErr := db.GetCampaignContract(ctx, opts.CampaignID)
	if contractErr == nil && opts.ArchTag == "" && strings.TrimSpace(contract.ConfigJSON) != "" {
		var cfgDoc struct {
			ArchSpec struct {
				Name string `json:"name"`
			} `json:"arch_spec"`
			Optimize struct {
				ArchSpec struct {
					Name string `json:"name"`
				} `json:"arch_spec"`
			} `json:"optimize"`
		}
		if json.Unmarshal([]byte(contract.ConfigJSON), &cfgDoc) == nil {
			if name := strings.TrimSpace(cfgDoc.ArchSpec.Name); name != "" {
				opts.ArchTag = name
			} else if name := strings.TrimSpace(cfgDoc.Optimize.ArchSpec.Name); name != "" {
				opts.ArchTag = name
			}
		}
	}

	subs, err := db.ListSubmissions(ctx, opts.CampaignID, "")
	if err != nil {
		return IngestReport{}, err
	}
	frics, err := db.ListFrictions(ctx, opts.CampaignID)
	if err != nil {
		return IngestReport{}, err
	}
	if len(subs) == 0 && len(frics) == 0 {
		return IngestReport{CampaignID: opts.CampaignID}, nil
	}

	gateOK, _, err := db.GainGate(ctx, opts.CampaignID)
	if err != nil {
		return IngestReport{}, err
	}

	subByID := make(map[string]store.Submission, len(subs))
	defaultExt := ""
	var latest ledgerConfirmResult
	results := make(map[string]ledgerSubmissionResult, len(subs))
	for _, s := range subs {
		subByID[s.ID] = s
		if defaultExt == "" {
			defaultExt = s.SourceExt
		}
		if s.Purpose == store.PurposeConfirm {
			if s.State == store.SubmissionDone {
				var conf ledgerConfirmResult
				if json.Unmarshal([]byte(s.ResultJSON), &conf) != nil {
					conf = ledgerConfirmResult{}
				}
				latest = conf
			}
			continue
		}
		var res ledgerSubmissionResult
		_ = json.Unmarshal([]byte(s.ResultJSON), &res)
		if res.GainPct == 0 {
			res.GainPct = memory.ReductionPctFromSpeedup(res.Speedup)
		}
		if res.ParentGainPct == 0 {
			res.ParentGainPct = memory.ReductionPctFromSpeedup(res.ParentSpeedup)
		}
		results[s.ID] = res
	}
	readSource := ledgerSourceReader(ctx, db, opts.CampaignID, campaignDir, defaultExt)
	baselineSHA := contract.BaselineSHA256
	baselineSrc := readSource(baselineSHA, defaultExt)
	rootEpID := opts.CampaignID + ":root"

	// A pruned winner has no submission of its own. Never substitute the
	// original bytes for that winner, or a pruned sibling for an original winner.
	effectiveSHA := func(id string) string {
		sub := subByID[id]
		if id != "" && id == latest.PrunedFrom {
			return sub.PrunedSourceSHA256
		}
		return sub.SourceSHA256
	}
	winner := firstNonEmpty(latest.PrunedFrom, latest.Champion)
	winnerSHA := effectiveSHA(winner)
	campaignConfirmed := false
	if gateOK && latest.Verdict == "CONFIRMED" && latest.Champion != "" {
		camp, cerr := db.GetCampaign(ctx, opts.CampaignID)
		if cerr != nil {
			return IngestReport{}, cerr
		}
		campaignConfirmed = camp.ChampionNodeID != nil && *camp.ChampionNodeID == latest.Champion
	}
	confirmedGain := map[string]float64{}
	refutedIDs := map[string]bool{}
	sourceOK := baselineSrc != "" && latest.Evidence.matches(baselineSHA, winnerSHA, latest.SourceSHA) && readSource(winnerSHA, defaultExt) != ""
	if campaignConfirmed {
		for _, rt := range latest.Retested {
			if rt.ID == latest.Champion {
				sourceOK = sourceOK && rt.Confirmed && rt.Evidence.matches(baselineSHA, winnerSHA, rt.SourceSHA)
				continue
			}
			if rt.PrunedFrom != "" || rt.ID == "" || rt.ID == winner {
				continue
			}
			if rt.Confirmed && rt.Evidence.matches(baselineSHA, subByID[rt.ID].SourceSHA256, rt.SourceSHA) {
				confirmedGain[rt.ID] = rt.GainPct
			} else {
				refutedIDs[rt.ID] = true
			}
		}
		confirmedGain[winner] = latest.GainPct
	}
	steps := confirmedSteps(subByID, results, confirmedGain, refutedIDs)

	trajs := make([]Trajectory, 0, len(subs)+1)
	hasCandidateRows := false
	for _, s := range subs {
		if !s.Terminal() || s.Purpose == store.PurposeConfirm || s.Purpose == campaign.PurposeAblate {
			continue
		}
		if !hasCandidateRows {
			hasCandidateRows = true
			trajs = append(trajs, Trajectory{
				EpisodeID:       rootEpID,
				CampaignID:      opts.CampaignID,
				NodeID:          "root",
				SourceSHA256:    baselineSHA,
				ArchTag:         opts.ArchTag,
				OracleVersion:   opts.OracleVersion,
				Verdict:         "CONTROL_ONLY",
				OriginalVerdict: "CONTROL_ONLY",
				AfterSlice:      baselineSrc,
				Summary:         fmt.Sprintf("campaign=%s baseline_sha=%s", opts.CampaignID, baselineSHA),
			})
		}

		res := results[s.ID]
		rawVerdict := strings.ToUpper(strings.TrimSpace(res.Verdict))
		if rawVerdict == "" {
			switch s.State {
			case store.SubmissionInfra:
				rawVerdict = "INFRA_ERROR"
			case store.SubmissionVoid:
				rawVerdict = "VOID"
			default: // a quick test that a static check stopped has only a stage
				rawVerdict = firstNonEmpty(verify.CanonicalVerdict("", res.ErrorStage), "INCONCLUSIVE")
			}
		}

		verdict := learningVerdict(rawVerdict, "")
		if verdict == "PASS_FASTER" { // masked below
			verdict = "GAIN"
		}
		isPositive := verdict == "GAIN"

		maskSample := false
		maskReason := ""
		if s.State == store.SubmissionInfra || s.State == store.SubmissionVoid {
			maskSample = true
			maskReason = "infra_or_void_submission:" + s.State
		} else if isPositive {
			switch {
			case !campaignConfirmed:
				maskSample = true
				maskReason = "unconfirmed_campaign"
			case refutedIDs[s.ID]:
				maskSample = true
				maskReason = "refuted_by_confirm"
			case s.Purpose != campaign.PurposeScore:
				maskSample = true
				maskReason = "quick_screen_unconfirmed"
			}
		}

		// A step teaches what it added to its parent. On the lineage of the champion that is its share of the re-test.
		step, confirmed := steps[s.ID]
		speedup := res.GainPct
		if confirmed {
			speedup = step.gainPct
		} else if s.ParentID != "" && s.ParentID != "root" {
			if speedup = res.ParentGainPct; speedup == 0 && res.GainPct != 0 { // both are 0 when nothing was timed
				speedup = memory.StepGainPct(results[s.ParentID].GainPct, res.GainPct)
			}
		}

		var cases []string
		for _, c := range res.Cases {
			cases = append(cases, strconv.Itoa(c.Case))
		}
		if len(cases) == 0 && strings.TrimSpace(s.CasesJSON) != "" {
			var cnums []int
			if json.Unmarshal([]byte(s.CasesJSON), &cnums) == nil {
				for _, cn := range cnums {
					cases = append(cases, strconv.Itoa(cn))
				}
			}
		}

		effSourceSHA := effectiveSHA(s.ID)
		afterSrc := readSource(effSourceSHA, s.SourceExt)
		parentSHA := s.ParentSHA256
		if parentSHA == "" && (s.ParentID == "" || s.ParentID == "root") {
			parentSHA = baselineSHA
		} else if parentSHA == "" {
			if psub, ok := subByID[s.ParentID]; ok {
				parentSHA = psub.SourceSHA256
			}
		}
		if confirmed { // the share is relative to the step before, which can lie above a rejected parent
			parentSHA = baselineSHA
			if step.parentID != "" {
				parentSHA = effectiveSHA(step.parentID)
			}
		}
		beforeSrc := readSource(parentSHA, s.SourceExt)
		if isPositive && !maskSample {
			expectedParent := baselineSHA
			if s.ParentID != "" && s.ParentID != "root" {
				expectedParent = subByID[s.ParentID].SourceSHA256
			}
			if !sourceOK || beforeSrc == "" || afterSrc == "" || (s.ParentSHA256 != "" && s.ParentSHA256 != expectedParent) {
				maskSample, maskReason = true, "source_identity_mismatch"
			}
		}
		diff := ""
		if beforeSrc != "" || afterSrc != "" {
			diff = memory.UnifiedDiff("parent", "candidate", beforeSrc, afterSrc)
		}
		if strings.TrimSpace(diff) == "" {
			diff = fmt.Sprintf("submission=%s purpose=%s family=%s sha=%s hypothesis=%s",
				s.ID, s.Purpose, s.Family, s.SourceSHA256, s.Hypothesis)
		}

		traceParts := []string{}
		if s.Reason != "" {
			traceParts = append(traceParts, s.Reason)
		}
		if res.Reason != "" && res.Reason != s.Reason {
			traceParts = append(traceParts, res.Reason)
		}
		if res.Diagnostic != "" {
			traceParts = append(traceParts, res.Diagnostic)
		}
		if len(res.Errors) > 0 {
			traceParts = append(traceParts, strings.Join(res.Errors, "; "))
		}
		trace := strings.Join(traceParts, " | ")

		parentID := s.ParentID
		if parentID == "" || parentID == "root" {
			parentID = rootEpID
		}

		var solScore, solDelta float64
		if !maskSample && res.WeightedSOL > 0 {
			solScore = res.WeightedSOL
			solDelta = solScore - 0.5
			if confirmed || s.ParentID != "" && s.ParentID != "root" {
				// weighted_sol compares with the baseline, and this step with its parent.
				solScore, solDelta = computeSOLFromSpeedup(speedup, opts.SOLFloorFactor, !verify.IsDisqualified(verdict, ""))
			}
		}

		summary := fmt.Sprintf("submission=%s purpose=%s family=%s verdict=%s step_gain=%.2f%% hypothesis=%s",
			s.ID, s.Purpose, s.Family, verdict, speedup, s.Hypothesis)
		createdAt := firstNonEmpty(s.FinishedAt, s.CreatedAt)

		trajs = append(trajs, Trajectory{
			EpisodeID:       s.ID,
			CampaignID:      opts.CampaignID,
			SubmissionID:    s.ID,
			NodeID:          s.ID,
			SourceSHA256:    effSourceSHA,
			ParentID:        parentID,
			Family:          s.Family,
			ArchTag:         opts.ArchTag,
			OracleVersion:   opts.OracleVersion,
			Verdict:         verdict,
			OriginalVerdict: rawVerdict,
			SOLScore:        solScore,
			SOLDelta:        solDelta,
			SpeedupPct:      speedup,
			MaskSample:      maskSample,
			MaskReason:      maskReason,
			Cases:           cases,
			BeforeSlice:     beforeSrc,
			AfterSlice:      afterSrc,
			DiffHunk:        diff,
			TraceExcerpt:    trace,
			Summary:         summary,
			CreatedAt:       createdAt,
			Evidence: TrajectoryEvidence{
				Confirmed:    confirmed && !maskSample && step.gainPct > 0,
				Monotone:     res.monotone(),
				AnomalyAudit: res.AnomalyAudit,
				LibEffPct:    res.LibEffPct,
				RooflineRho:  res.RooflineRho,
				SpreadPct:    spreadOfScreen(campaignDir, s.ID),
				ResourceDrop: res.needsMoreThan(results[s.ParentID]),
				EvidenceRefs: append([]string(nil), s.EvidenceRefs...),
			},
		})
	}

	var rep IngestReport
	if len(trajs) > 0 {
		var ierr error
		rep, ierr = IngestTrajectories(ctx, db, trajs, opts)
		if ierr != nil {
			return IngestReport{}, ierr
		}
	} else {
		rep = IngestReport{CampaignID: opts.CampaignID}
	}

	if len(frics) > 0 {
		added, ferr := foldVerifiedFrictionsIntoClusters(ctx, db, opts.CampaignID, frics, subByID)
		if ferr != nil {
			return rep, ferr
		}
		rep.ClustersUpdated += added
	}
	return rep, nil
}

// confirmedStep is the share of a re-tested gain that one submission earned relative to parentID ("" is the baseline).
type confirmedStep struct {
	parentID string
	gainPct  float64
}

// confirmedSteps shares every re-tested gain among the submissions that led to it, by the rule that the
// search uses for its own experience: refuted and rejected parents are skipped, so that their change counts
// for the next step, and a parent with a re-test of its own starts a new lineage.
func confirmedSteps(subs map[string]store.Submission, results map[string]ledgerSubmissionResult, confirmed map[string]float64, refuted map[string]bool) map[string]confirmedStep {
	out := make(map[string]confirmedStep)
	for _, id := range slices.Sorted(maps.Keys(confirmed)) {
		gain := confirmed[id]
		if _, ok := subs[id]; !ok || refuted[id] {
			continue
		}
		path := []string{id}
		seen := map[string]bool{id: true}
		base := ""
		for p := subs[id].ParentID; p != "" && p != "root" && !seen[p]; p = subs[p].ParentID {
			seen[p] = true
			if _, ok := confirmed[p]; ok && !refuted[p] {
				base = p
				break
			}
			if results[p].Accepted && !refuted[p] {
				path = append(path, p)
			}
		}
		slices.Reverse(path)
		loop := make([]float64, len(path))
		for i, n := range path {
			loop[i] = results[n].GainPct
		}
		if last := len(loop) - 1; loop[last] <= 0 {
			loop[last] = gain // the search missed the gain, so the re-test is its only measurement
		}
		shares := SplitConfirmedGain(loop, results[base].GainPct, confirmed[base], gain)
		prev := base
		for i, n := range path {
			if _, done := out[n]; !done && shares != nil {
				out[n] = confirmedStep{parentID: prev, gainPct: shares[i]}
			}
			prev = n
		}
	}
	return out
}

// spreadOfScreen reads how far the timing pairs of a submission scatter, or nil without raw samples.
func spreadOfScreen(campaignDir, id string) *float64 {
	if strings.TrimSpace(campaignDir) == "" {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join(campaignDir, "eval", "screen-"+id, "paired.json"))
	if err != nil {
		return nil
	}
	return pairedSpreadPct(raw)
}

func foldVerifiedFrictionsIntoClusters(ctx context.Context, db *store.DB, campaignID string, frics []store.Friction, subByID map[string]store.Submission) (int, error) {
	gs := make(frictionGroups)
	gs.add(campaignID, frics, subByID)
	ordered := gs.sorted()
	now := nowUTC()
	added := 0
	err := db.WithTx(ctx, func(conn *sql.Conn) error {
		for _, g := range ordered {
			if !g.TraceVerified || g.Hits <= 0 {
				continue
			}
			keySlug := firstNonEmpty(g.PatternKey, g.Signature)
			cid := fmt.Sprintf("%s:friction:%s", campaignID, keySlug)
			fclass := "friction:" + firstNonEmpty(g.PatternKey, g.Kind)
			epIDs := g.Submissions
			if len(epIDs) == 0 {
				epIDs = []string{campaignID + ":root"}
			}
			traces := make([]string, 0, 1+len(g.Causes))
			if strings.TrimSpace(g.Text) != "" {
				traces = append(traces, clipText(g.Text, maxTraceBytes))
			}
			for _, c := range g.Causes {
				if len(traces) >= maxClusterSamples {
					break
				}
				traces = append(traces, clipText(c, maxTraceBytes))
			}
			epJSON, _ := json.Marshal(epIDs)
			trJSON, _ := json.Marshal(traces)
			if _, err := conn.ExecContext(ctx, `
				INSERT INTO datarsi_failure_clusters (
					cluster_id, campaign_id, fail_class, signature, count,
					episode_ids_json, sample_traces_json, sample_diffs_json, escalated, updated_at
				) VALUES (?, ?, ?, ?, ?, ?, ?, '[]', 0, ?)
				ON CONFLICT(cluster_id) DO UPDATE SET
					fail_class = excluded.fail_class,
					signature = excluded.signature,
					count = excluded.count,
					episode_ids_json = excluded.episode_ids_json,
					sample_traces_json = excluded.sample_traces_json,
					updated_at = excluded.updated_at`,
				cid, campaignID, fclass, clipText(firstNonEmpty(g.Text, g.Signature), 240), int(g.Hits),
				string(epJSON), string(trJSON), now,
			); err != nil {
				return err
			}
			added++
		}
		return nil
	})
	return added, err
}
