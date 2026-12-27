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
)

type ledgerSubmissionResult struct {
	Verdict       string   `json:"verdict"`
	Accepted      bool     `json:"accepted"`
	GainPct       float64  `json:"gain_vs_baseline_pct"`
	ParentGainPct float64  `json:"gain_vs_parent_pct"`
	WeightedSOL   float64  `json:"weighted_sol"`
	Stage         string   `json:"stage"`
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
	Verdict    string  `json:"verdict"`
	Champion   string  `json:"champion"`
	PrunedFrom string  `json:"pruned_from"`
	GainPct    float64 `json:"gain_vs_baseline_pct"`
	Retested   []struct {
		ID         string  `json:"id"`
		PrunedFrom string  `json:"pruned_from"`
		Confirmed  bool    `json:"confirmed"`
		GainPct    float64 `json:"gain_vs_baseline_pct"`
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
	if err := EnsureSchema(ctx, db); err != nil {
		return IngestReport{}, err
	}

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
	frics, _ := db.ListFrictions(ctx, opts.CampaignID)
	if len(subs) == 0 && len(frics) == 0 {
		return IngestReport{CampaignID: opts.CampaignID}, nil
	}

	gateOK, _, err := db.GainGate(ctx, opts.CampaignID)
	if err != nil {
		return IngestReport{}, err
	}

	subByID := make(map[string]store.Submission, len(subs))
	campaignConfirmed := false
	confirmedGain := map[string]float64{}
	refutedIDs := map[string]bool{}
	defaultExt := ""

	for _, s := range subs {
		subByID[s.ID] = s
		if defaultExt == "" && s.SourceExt != "" {
			defaultExt = s.SourceExt
		}
		if s.Purpose != store.PurposeConfirm || s.State != store.SubmissionDone {
			continue
		}
		var conf ledgerConfirmResult
		if json.Unmarshal([]byte(s.ResultJSON), &conf) != nil {
			continue
		}
		v := strings.ToUpper(strings.TrimSpace(conf.Verdict))
		if v == "CONFIRMED" && conf.Champion != "" {
			rejected, rerr := db.RejectedClaim(ctx, opts.CampaignID, conf.Champion)
			if rerr != nil {
				return IngestReport{}, rerr
			}
			if rejected != nil || !gateOK {
				v = "NOT_CONFIRMED"
			}
		}
		switch v {
		case "CONFIRMED":
			campaignConfirmed = true
			confirmedGain = map[string]float64{}
			refutedIDs = map[string]bool{}
			if conf.Champion != "" {
				confirmedGain[conf.Champion] = conf.GainPct
			}
			if conf.PrunedFrom != "" {
				confirmedGain[conf.PrunedFrom] = conf.GainPct
			}
			for _, rt := range conf.Retested {
				id := firstNonEmpty(rt.ID, rt.PrunedFrom)
				if id == "" {
					continue
				}
				if rt.Confirmed {
					confirmedGain[id] = rt.GainPct
				} else {
					refutedIDs[id] = true
				}
			}
		case "NOT_CONFIRMED":
			campaignConfirmed = false
			confirmedGain = map[string]float64{}
		}
	}

	results := make(map[string]ledgerSubmissionResult, len(subs))
	for _, s := range subs {
		var res ledgerSubmissionResult
		_ = json.Unmarshal([]byte(s.ResultJSON), &res)
		results[s.ID] = res
	}
	steps := confirmedSteps(subByID, results, confirmedGain, refutedIDs)

	readSource := func(sha, ext string) string {
		if strings.TrimSpace(sha) == "" {
			return ""
		}
		if strings.TrimSpace(campaignDir) != "" {
			if ext == "" {
				ext = defaultExt
			}
			if ext != "" {
				if b, rerr := os.ReadFile(filepath.Join(campaignDir, "sources", sha+ext)); rerr == nil {
					return string(b)
				}
			}
			matches, _ := filepath.Glob(filepath.Join(campaignDir, "sources", sha+"*"))
			if len(matches) > 0 {
				if b, rerr := os.ReadFile(matches[0]); rerr == nil {
					return string(b)
				}
			}
		}
		if mirrored, ok, merr := db.GetCampaignSource(ctx, opts.CampaignID, sha); merr == nil && ok {
			return mirrored.Content
		}
		return ""
	}

	baselineSHA := ""
	if contractErr == nil {
		baselineSHA = contract.BaselineSHA256
	}
	rootEpID := opts.CampaignID + ":root"
	baselineSrc := readSource(baselineSHA, defaultExt)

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
			default:
				rawVerdict = "INCONCLUSIVE"
			}
		}

		verdict := rawVerdict
		isPositive := rawVerdict == "GAIN" || rawVerdict == "PASS_FASTER"
		if rawVerdict == "PASS_FASTER" {
			verdict = "GAIN"
		} else if rawVerdict == "PASS_SLOWER_ON_TAIL" || rawVerdict == "PASS_SLOWER_THAN_PARENT" {
			verdict = "REGRESSION_VS_PARENT"
		}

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

		effSourceSHA := s.SourceSHA256
		if s.PrunedSourceSHA256 != "" && confirmedGain[s.ID] > 0 {
			effSourceSHA = s.PrunedSourceSHA256
		}
		afterSrc := readSource(effSourceSHA, s.SourceExt)
		if afterSrc == "" && effSourceSHA != s.SourceSHA256 {
			afterSrc = readSource(s.SourceSHA256, s.SourceExt)
		}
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
				parentSHA = subByID[step.parentID].SourceSHA256
			}
		}
		beforeSrc := readSource(parentSHA, s.SourceExt)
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
				solScore, solDelta = computeSOLFromSpeedup(speedup, opts.SOLFloorFactor, !memory.IsAntiHackVerdict(verdict))
			}
		}

		summary := fmt.Sprintf("submission=%s purpose=%s family=%s verdict=%s gain=%.2f%% hypothesis=%s",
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
				Confirmed:    confirmed && step.gainPct > 0,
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
