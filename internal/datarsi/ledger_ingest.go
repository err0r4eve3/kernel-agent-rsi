package datarsi

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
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
	Cases         []struct {
		Case    int     `json:"case"`
		Verdict string  `json:"verdict"`
		GainPct float64 `json:"gain_pct"`
	} `json:"cases"`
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
// submission succeeded with verdict=="CONFIRMED" (and was not refuted on fresh-seed retest).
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
			if rejected != nil {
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

		var res ledgerSubmissionResult
		_ = json.Unmarshal([]byte(s.ResultJSON), &res)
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

		speedup := res.GainPct
		if cg, ok := confirmedGain[s.ID]; ok && cg > 0 {
			speedup = cg
		} else if res.ParentGainPct != 0 && s.ParentID != "" && s.ParentID != "root" {
			speedup = res.ParentGainPct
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
