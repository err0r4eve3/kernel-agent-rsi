package datarsi

import (
	"fmt"
	"math"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	agentStallHardSec          = 420.0
	agentStallOutlierFloorSec  = 240.0
	agentStallOutlierMult      = 4.0
	heavyScoreWallThresholdSec = 120.0
	synthesisHeadroomMinPct    = 1.5
	optimismDriftThresholdPct  = 10.0 // how far the search may overstate the speedup
)

func quickCandidateSpeedup(r rawTrajectoryResult) float64 {
	if r.GeomeanSpeedup > 0 {
		return r.GeomeanSpeedup
	}
	if r.ObjectiveSpeedup > 0 {
		return r.ObjectiveSpeedup
	}
	if ratio, ok := memory.SpeedupFromReductionPct(r.GainVsBaselinePct); ok && ratio > 1 {
		return ratio
	}
	return 0
}

// isAgentStallOutlier compares the longest gap with the median of the other gaps. The longest one must
// not count toward its own yardstick: with one or two gaps it would hide itself. A single long gap is a stall.
func isAgentStallOutlier(sortedGaps []float64) bool {
	if len(sortedGaps) == 0 {
		return false
	}
	others, maxGap := sortedGaps[:len(sortedGaps)-1], sortedGaps[len(sortedGaps)-1]
	if maxGap >= agentStallHardSec {
		return true
	}
	return maxGap >= agentStallOutlierFloorSec && (len(others) == 0 || maxGap >= agentStallOutlierMult*others[len(others)/2])
}

func computeFunnelEfficiency(subs []store.Submission, parsed []rawTrajectoryResult) FunnelEfficiencyStats {
	st := FunnelEfficiencyStats{TotalSubmissions: len(subs)}
	var firstCreated, lastFinished, prevFinished time.Time
	var scoreWallSum, bestScoredSpeedup float64
	var scoreWallN int
	var idleGaps []float64
	seenPurposeSHA := make(map[string]bool)
	scoredSHAs := make(map[string]bool)

	for i, s := range subs {
		if s.Purpose == "score" && s.State == store.SubmissionDone {
			scoredSHAs[s.SourceSHA256] = true
			if parsed[i].Accepted || parsed[i].Verdict == "GAIN" {
				if spd := quickCandidateSpeedup(parsed[i]); spd > bestScoredSpeedup {
					bestScoredSpeedup = spd
				}
			}
		}
	}

	prevID := ""
	for i, s := range subs {
		switch s.Purpose {
		case "quick":
			st.QuickCount++
		case "score":
			st.ScoreCount++
		case "ablate":
			st.AblateCount++
		case store.PurposeConfirm:
			st.ConfirmCount++
		}
		if s.State == store.SubmissionVoid || s.State == store.SubmissionInfra {
			st.VoidOrInfraCount++
		} else if s.SourceSHA256 != "" && s.Purpose != store.PurposeConfirm {
			pk := s.Purpose + "\x00" + s.SourceSHA256
			if seenPurposeSHA[pk] {
				st.DuplicatePurposeEvals++
			}
			seenPurposeSHA[pk] = true
		}
		st.TotalGPUSeconds += float64(s.GPUMillis) / 1000.0
		lockSec := max(0.0, float64(s.GPULockWaitMillis)/1000.0)
		st.TotalLockWaitSeconds += lockSec

		createdTS, okC := parseTS(s.CreatedAt)
		startedTS, okS := parseTS(s.StartedAt)
		finishedTS, okF := parseTS(s.FinishedAt)
		if okC && (firstCreated.IsZero() || createdTS.Before(firstCreated)) {
			firstCreated = createdTS
		}
		if okF && (lastFinished.IsZero() || finishedTS.After(lastFinished)) {
			lastFinished = finishedTS
		}
		// Engine-created closure submissions (confirm and pre-finish auto-promotions/synthesis)
		// are stamped during campaign_finish after pruning or cross-campaign GPU lock waiting,
		// so their CreatedAt gap is not an agent-side thinking/script stall.
		isEngineClosing := s.Purpose == store.PurposeConfirm || s.IsPreFinishScore()
		if !isEngineClosing {
			if okC && !prevFinished.IsZero() && createdTS.After(prevFinished) {
				gap := createdTS.Sub(prevFinished).Seconds()
				idleGaps = append(idleGaps, gap)
				if gap > st.MaxAgentIdleGapSec {
					st.MaxAgentIdleGapSec = gap
					st.MaxAgentIdleBetween = prevID + " -> " + s.ID
				}
			}
			if okF {
				prevFinished = finishedTS
				prevID = s.ID
			}
		}
		if okS && okF && finishedTS.After(startedTS) {
			wall := finishedTS.Sub(startedTS).Seconds()
			netWall := max(0.0, wall-lockSec)
			st.EvalWallSeconds += netWall
			if s.Purpose == "score" && s.State == store.SubmissionDone {
				scoreWallSum += netWall
				scoreWallN++
				if netWall > st.MaxScoreWallSec {
					st.MaxScoreWallSec = netWall
					st.MaxScoreSubmissionID = s.ID
				}
			}
		}
		if s.Purpose == "quick" && s.State == store.SubmissionDone && !scoredSHAs[s.SourceSHA256] {
			if parsed[i].Verdict == "PASS_FASTER" {
				qSpd := quickCandidateSpeedup(parsed[i])
				if bestScoredSpeedup == 0 || (parsed[i].AllCases && qSpd > bestScoredSpeedup*1.01) || (!parsed[i].AllCases && qSpd > bestScoredSpeedup*1.05) {
					st.UnpromotedQuickWinners = append(st.UnpromotedQuickWinners, s.ID)
				}
			}
		}
	}

	if len(idleGaps) > 0 {
		sorted := slices.Clone(idleGaps)
		slices.Sort(sorted)
		st.MedianAgentIdleGapSec = roundAudit(sorted[len(sorted)/2])
		st.AgentStallAlert = isAgentStallOutlier(sorted)
	}

	if !firstCreated.IsZero() && !lastFinished.IsZero() && lastFinished.After(firstCreated) {
		st.CampaignSpanSeconds = lastFinished.Sub(firstCreated).Seconds()
		if st.CampaignSpanSeconds > 0 {
			st.GPUUtilizationPct = roundAudit(100.0 * st.TotalGPUSeconds / st.CampaignSpanSeconds)
			st.EvalSlotOccupancyPct = roundAudit(100.0 * st.EvalWallSeconds / st.CampaignSpanSeconds)
		}
	}
	if scoreWallN > 0 {
		st.MeanScoreWallSec = roundAudit(scoreWallSum / float64(scoreWallN))
	}
	st.TotalGPUSeconds = roundAudit(st.TotalGPUSeconds)
	st.TotalLockWaitSeconds = roundAudit(st.TotalLockWaitSeconds)
	st.EvalWallSeconds = roundAudit(st.EvalWallSeconds)
	st.CampaignSpanSeconds = roundAudit(st.CampaignSpanSeconds)
	st.MaxScoreWallSec = roundAudit(st.MaxScoreWallSec)
	st.MaxAgentIdleGapSec = roundAudit(st.MaxAgentIdleGapSec)
	var esTotalBuckets, esSavedBuckets int
	for i, s := range subs {
		if s.Purpose != "score" || s.State != store.SubmissionDone {
			continue
		}
		r := parsed[i]
		if len(r.Buckets) < 2 || verify.IsDisqualified(r.Verdict, "") || r.Buckets[0].SpeedupVsParent <= 0 {
			continue
		}
		esTotalBuckets += len(r.Buckets)
		if r.Buckets[0].SpeedupVsParent < 0.97 {
			esSavedBuckets += len(r.Buckets) - 1
			if r.Accepted || r.Verdict == "GAIN" {
				st.CounterfactualB0StopKilledGain++
			}
		}
	}
	if esTotalBuckets > 0 {
		st.CounterfactualB0StopSavedPct = roundAudit(100.0 * float64(esSavedBuckets) / float64(esTotalBuckets))
	}
	return st
}

var usdtNoiseRe = regexp.MustCompile(`USDT:[0-9: -]+(?:\[[^\]]*\]\s*)?SyncActivityProfilerHandler\.cpp:[0-9]+\]\s*[A-Za-z_]+\s*`)

func cleanConfirmReason(raw string) string {
	cleaned := usdtNoiseRe.ReplaceAllString(raw, "")
	cleaned = strings.Join(strings.Fields(cleaned), " ")
	return clipText(cleaned, 240)
}

// SpeedupOverstatementPct returns how far the speedup measured during the search lies above the fresh
// re-test, in percent of the re-tested speedup. Both arguments are time reductions in percent, whose
// plain difference hides large errors: 82.1% against 77.9% is 5.58x against 4.52x.
func SpeedupOverstatementPct(inLoopGainPct, confirmedGainPct float64) float64 {
	search, ok1 := memory.SpeedupFromReductionPct(inLoopGainPct)
	fresh, ok2 := memory.SpeedupFromReductionPct(confirmedGainPct)
	if !ok1 || !ok2 || fresh <= 0 {
		return 0
	}
	return 100 * (search/fresh - 1)
}

func analyzeConfirmSubmissions(subs []store.Submission, parsed []rawTrajectoryResult) ConfirmDiagnostic {
	diag := ConfirmDiagnostic{Status: "MISSING"}
	lastIdx := -1
	for i, s := range subs {
		if s.Purpose == store.PurposeConfirm && s.State == store.SubmissionDone {
			lastIdx = i
		}
	}
	if lastIdx < 0 {
		return diag
	}
	s := subs[lastIdx]
	r := parsed[lastIdx]
	diag.ConfirmSubmissionID = s.ID
	diag.Status = r.Verdict
	if diag.Status == "" {
		diag.Status = "UNKNOWN"
	}
	diag.ChampionID = strings.TrimSpace(r.Champion)
	diag.InLoopGainPct = roundAudit(r.InLoopGainPct)
	diag.ConfirmedGainPct = roundAudit(r.GainVsBaselinePct)
	if diag.Status == "CONFIRMED" && diag.InLoopGainPct > 0 {
		diag.OptimismDriftPct = roundAudit(SpeedupOverstatementPct(r.InLoopGainPct, r.GainVsBaselinePct))
	} else if ratio, ok := memory.SpeedupFromReductionPct(diag.InLoopGainPct); diag.Status == "NOT_CONFIRMED" && ok && ratio > 1 {
		diag.ConfirmFallbackLossNats = roundAudit(math.Log(ratio))
	}

	case1Fails := 0
	totalFails := 0
	for _, rt := range r.Retested {
		if rt.Confirmed {
			if diag.ChampionID == "" {
				diag.ChampionID = rt.ID
			}
			continue
		}
		totalFails++
		diag.FailedRetestedIDs = append(diag.FailedRetestedIDs, rt.ID)
		if diag.PrimaryFailureReason == "" && rt.Reason != "" {
			diag.PrimaryFailureReason = cleanConfirmReason(rt.Reason)
		}
		low := strings.ToLower(rt.Reason)
		if strings.Contains(rt.Reason, "SyncActivityProfilerHandler") {
			diag.ProfilerStderrPollution = true
		}
		if strings.Contains(low, "case=1") && !strings.Contains(low, "case=10") && !strings.Contains(low, "case=11") &&
			!strings.Contains(low, "case=12") && !strings.Contains(low, "case=13") && !strings.Contains(low, "case=14") &&
			!strings.Contains(low, "case=15") && !strings.Contains(low, "case=16") && !strings.Contains(low, "case=17") &&
			!strings.Contains(low, "case=18") && !strings.Contains(low, "case=19") {
			case1Fails++
		}
		if strings.Contains(low, "near-tie") || strings.Contains(low, "integer elements mismatch") || strings.Contains(low, "1-ulp") {
			diag.NearTieSeedFlip = true
		}
	}
	if totalFails >= 2 && case1Fails == totalFails {
		diag.FirstCaseAttributionBias = true
	}
	if diag.PrimaryFailureReason == "" {
		diag.PrimaryFailureReason = cleanConfirmReason(firstNonEmpty(r.Reason, r.Diagnostic, s.Reason))
	}
	return diag
}

func effectiveCaseUs(candUs, gpuUs float64) float64 {
	if gpuUs > 0 {
		return gpuUs
	}
	return candUs
}

func analyzeShapeTrajectories(subs []store.Submission, parsed []rawTrajectoryResult, confirmedChampID string) ShapeTrajectoryAnalysis {
	var out ShapeTrajectoryAnalysis
	type scoredNode struct {
		id       string
		accepted bool
		gainPct  float64
		baseUs   map[int]float64
		candUs   map[int]float64
		verdicts map[int]string
	}
	var validNodes []scoredNode
	champIdx := -1

	for i, s := range subs {
		if s.Purpose != "score" || s.State != store.SubmissionDone {
			continue
		}
		r := parsed[i]
		if verify.IsDisqualified(r.Verdict, "") || len(r.Cases) == 0 {
			continue
		}
		n := scoredNode{
			id:       s.ID,
			accepted: r.Accepted || r.Verdict == "GAIN",
			gainPct:  r.GainVsBaselinePct,
			baseUs:   make(map[int]float64, len(r.Cases)),
			candUs:   make(map[int]float64, len(r.Cases)),
			verdicts: make(map[int]string, len(r.Cases)),
		}
		for _, c := range r.Cases {
			cu := effectiveCaseUs(c.CandidateUs, c.GPUEventUs)
			if c.BaselineUs > 0 && cu > 0 {
				n.baseUs[c.Case] = c.BaselineUs
				n.candUs[c.Case] = cu
			}
			n.verdicts[c.Case] = strings.ToUpper(strings.TrimSpace(c.Verdict))
		}
		if len(n.candUs) == 0 {
			continue
		}
		idx := len(validNodes)
		validNodes = append(validNodes, n)
		if confirmedChampID != "" && s.ID == confirmedChampID {
			champIdx = idx
		}
	}
	if len(validNodes) == 0 {
		return out
	}
	if champIdx < 0 {
		for i, n := range validNodes {
			if n.accepted && (champIdx < 0 || n.gainPct >= validNodes[champIdx].gainPct) {
				champIdx = i
			}
		}
	}
	if champIdx < 0 {
		ref := validNodes[len(validNodes)-1]
		cases := make([]int, 0, len(ref.baseUs))
		for cid := range ref.baseUs {
			cases = append(cases, cid)
		}
		slices.Sort(cases)
		out.TotalCases = len(cases)
		for _, cid := range cases {
			if v := ref.verdicts[cid]; v == "INCONCLUSIVE" || v == "NOISY" {
				out.InconclusiveCases++
			}
		}
		if len(cases) >= 2 {
			var logOracleSum float64
			anyBeatBase := false
			for _, cid := range cases {
				bu := ref.baseUs[cid]
				bestUs := bu
				for _, other := range validNodes {
					if ou := other.candUs[cid]; ou > 0 && ou < bestUs {
						bestUs = ou
						anyBeatBase = true
					}
				}
				logOracleSum += math.Log(bu / bestUs)
			}
			if anyBeatBase {
				out.OracleSynthesizedSpeedup = roundAudit(math.Exp(logOracleSum / float64(len(cases))))
				out.SynthesisHeadroomPct = roundAudit(100.0 * (out.OracleSynthesizedSpeedup - 1.0))
			}
		}
		return out
	}

	champ := validNodes[champIdx]
	out.ChampionSubmissionID = champ.id
	cases := make([]int, 0, len(champ.candUs))
	for cid := range champ.candUs {
		cases = append(cases, cid)
	}
	slices.Sort(cases)
	out.TotalCases = len(cases)

	var logChampSum, logOracleSum float64
	worstSpd := math.MaxFloat64
	for _, cid := range cases {
		bu := champ.baseUs[cid]
		cu := champ.candUs[cid]
		if v := champ.verdicts[cid]; v == "INCONCLUSIVE" || v == "NOISY" {
			out.InconclusiveCases++
		}
		spd := bu / cu
		logChampSum += math.Log(spd)
		if spd < worstSpd {
			worstSpd = spd
			out.WorstCaseID = cid
		}
		if spd < 0.99 {
			out.RegressedVsBaselineCases = append(out.RegressedVsBaselineCases, cid)
		}
		bestUs := cu
		bestID := champ.id
		for _, other := range validNodes {
			if ou := other.candUs[cid]; ou > 0 && ou < bestUs {
				bestUs = ou
				bestID = other.id
			}
		}
		logOracleSum += math.Log(bu / bestUs)
		if bestID != champ.id && bestUs/cu < 0.98 {
			out.LaggingVsArchive = append(out.LaggingVsArchive, ArchiveCaseGap{
				Case:             cid,
				ChampionUs:       roundAudit(cu),
				ArchiveBestUs:    roundAudit(bestUs),
				FasterSubmission: bestID,
				SpeedupRatio:     roundAudit(cu / bestUs),
			})
		}
	}
	if len(cases) > 0 {
		out.ChampionGeomeanSpeedup = roundAudit(math.Exp(logChampSum / float64(len(cases))))
		out.OracleSynthesizedSpeedup = roundAudit(math.Exp(logOracleSum / float64(len(cases))))
		if out.ChampionGeomeanSpeedup > 0 {
			out.SynthesisHeadroomPct = roundAudit(100.0 * (out.OracleSynthesizedSpeedup/out.ChampionGeomeanSpeedup - 1.0))
			if out.OracleSynthesizedSpeedup > 0 {
				out.SynthesisHeadroomNats = roundAudit(math.Log(out.OracleSynthesizedSpeedup / out.ChampionGeomeanSpeedup))
			}
		}
		if worstSpd < math.MaxFloat64 {
			out.WorstCaseSpeedupVsRoot = roundAudit(worstSpd)
		}
	}
	slices.SortFunc(out.LaggingVsArchive, func(a, b ArchiveCaseGap) int {
		if a.SpeedupRatio > b.SpeedupRatio {
			return -1
		}
		if a.SpeedupRatio < b.SpeedupRatio {
			return 1
		}
		return a.Case - b.Case
	})
	return out
}

func alreadySynthesizedChampion(subs []store.Submission, shapes ShapeTrajectoryAnalysis) bool {
	if shapes.ChampionSubmissionID == "" || len(shapes.RegressedVsBaselineCases) > 0 {
		return false
	}
	subByID := make(map[string]store.Submission, len(subs))
	for _, s := range subs {
		subByID[s.ID] = s
	}
	champ, ok := subByID[shapes.ChampionSubmissionID]
	if !ok || champ.Family != "bucket_router_synthesis" {
		return false
	}
	for _, gap := range shapes.LaggingVsArchive {
		other, exists := subByID[gap.FasterSubmission]
		if !exists || other.Seq >= champ.Seq {
			return false
		}
	}
	return true
}

func synthesizeFrameworkActions(
	cid string,
	subs []store.Submission,
	t0 []T0RuleSignal,
	gaps []QuickScoreGateGap,
	funnel FunnelEfficiencyStats,
	shapes ShapeTrajectoryAnalysis,
	confirm ConfirmDiagnostic,
	wb *CampaignWhiteBoxAudit,
) []FrameworkRSIAction {
	var actions []FrameworkRSIAction
	for _, sig := range t0 {
		if sig.SuspectFalsePositive {
			actions = append(actions, FrameworkRSIAction{
				Layer:       "lint",
				Category:    "t0-false-positive",
				TargetOwner: "crates/karsi-core/src/lint.rs",
				Summary:     fmt.Sprintf("Tighten %s lexical pattern (%s; excerpt: %q)", sig.RuleID, sig.Note, sig.SampleExcerpt),
				EvidenceIDs: sig.SubmissionIDs,
			})
		} else if sig.SubmissionHits >= 2 {
			actions = append(actions, FrameworkRSIAction{
				Layer:       "guard",
				Category:    "t0-repeated-collision",
				TargetOwner: "internal/search",
				Summary:     fmt.Sprintf("Surface %s constraint in first-screen t0_redlines (%d submissions collided)", sig.RuleID, sig.SubmissionHits),
				EvidenceIDs: sig.SubmissionIDs,
			})
		}
	}
	for _, g := range gaps {
		actions = append(actions, FrameworkRSIAction{
			Layer:       "gate",
			Category:    "quick-score-gate-gap",
			TargetOwner: "internal/search",
			Summary:     fmt.Sprintf("Run %s oracle/correctness check inside purpose=quick so bad candidates fail before score promotion (%s)", g.ScoreVerdict, g.Diagnostic),
			EvidenceIDs: []string{g.QuickSubmission, g.ScoreSubmission},
		})
	}
	if funnel.AgentStallAlert {
		actions = append(actions, FrameworkRSIAction{
			Layer:       "guard",
			Category:    "agent-stall-gap",
			TargetOwner: "internal/proc",
			Summary:     fmt.Sprintf("Investigate %.1fs agent-side stall (median %.1fs, %s): forbid ad-hoc probe scripts or hung custom launcher calls in redlines/sandbox", funnel.MaxAgentIdleGapSec, funnel.MedianAgentIdleGapSec, funnel.MaxAgentIdleBetween),
			EvidenceIDs: []string{cid},
		})
	}
	if funnel.MaxScoreWallSec >= heavyScoreWallThresholdSec {
		occ := funnel.EvalSlotOccupancyPct
		if occ <= 0 {
			occ = funnel.GPUUtilizationPct
		}
		actions = append(actions, FrameworkRSIAction{
			Layer:       "gate",
			Category:    "heavy-t2-score-cost",
			TargetOwner: "internal/funnel",
			Summary:     fmt.Sprintf("Reduce score evaluation wall time (max %.1fs on %s, eval-slot occupancy %.1f%%; likely cold subprocess startup or full header recompile) via resident precheck cache, precompiled FFI object cache, and selective T2 top-up", funnel.MaxScoreWallSec, funnel.MaxScoreSubmissionID, occ),
			EvidenceIDs: []string{funnel.MaxScoreSubmissionID},
		})
	}
	if len(funnel.UnpromotedQuickWinners) > 0 {
		actions = append(actions, FrameworkRSIAction{
			Layer:       "prose",
			Category:    "unpromoted-quick-winner",
			TargetOwner: "skills/kernel-agent-rsi",
			Summary:     fmt.Sprintf("Promote %d PASS_FASTER quick winner(s) to free same-hash purpose=score before ending campaign", len(funnel.UnpromotedQuickWinners)),
			EvidenceIDs: funnel.UnpromotedQuickWinners,
		})
	}
	if shapes.TotalCases >= 2 && !alreadySynthesizedChampion(subs, shapes) && (shapes.SynthesisHeadroomPct >= synthesisHeadroomMinPct || (shapes.ChampionSubmissionID != "" && len(shapes.RegressedVsBaselineCases) > 0)) {
		var ev []string
		if shapes.ChampionSubmissionID != "" {
			ev = append(ev, shapes.ChampionSubmissionID)
		} else {
			ev = append(ev, cid)
		}
		if len(shapes.LaggingVsArchive) > 0 {
			ev = append(ev, shapes.LaggingVsArchive[0].FasterSubmission)
		}
		actions = append(actions, FrameworkRSIAction{
			Layer:       "guard",
			Category:    "per-shape-regression-or-synthesis",
			TargetOwner: "internal/search",
			Summary:     fmt.Sprintf("Run zero-remeasurement bucket router synthesis before finish (headroom +%.2f%%, %d regressed vs root, %d lagging vs archive)", shapes.SynthesisHeadroomPct, len(shapes.RegressedVsBaselineCases), len(shapes.LaggingVsArchive)),
			EvidenceIDs: ev,
		})
	}
	if confirm.Status == "NOT_CONFIRMED" {
		if confirm.FirstCaseAttributionBias {
			actions = append(actions, FrameworkRSIAction{
				Layer:       "gate",
				Category:    "confirm-case1-attribution-bias",
				TargetOwner: "internal/adapter",
				Summary:     "Fix batch check-multi attribution: all failed confirmation candidates blamed case=1",
				EvidenceIDs: append([]string{confirm.ConfirmSubmissionID}, confirm.FailedRetestedIDs...),
			})
		}
		if confirm.NearTieSeedFlip {
			actions = append(actions, FrameworkRSIAction{
				Layer:       "gate",
				Category:    "confirm-near-tie-flip",
				TargetOwner: "internal/adapter",
				Summary:     fmt.Sprintf("Resolve fresh-seed integer top-k tie flip (%s): enforce monotonic pre-exp logit selection and bit-identical reference tie disambiguation", confirm.PrimaryFailureReason),
				EvidenceIDs: append([]string{confirm.ConfirmSubmissionID}, confirm.FailedRetestedIDs...),
			})
		}
		if confirm.ProfilerStderrPollution {
			actions = append(actions, FrameworkRSIAction{
				Layer:       "gate",
				Category:    "adapter-stderr-noise",
				TargetOwner: "internal/adapter",
				Summary:     "Strip Kineto/USDT profiler chatter from adapter check stderr so failure reasons are not truncated",
				EvidenceIDs: []string{confirm.ConfirmSubmissionID},
			})
		}
		if !confirm.FirstCaseAttributionBias && !confirm.NearTieSeedFlip {
			actions = append(actions, FrameworkRSIAction{
				Layer:       "gate",
				Category:    "confirm-failure",
				TargetOwner: "internal/funnel",
				Summary:     fmt.Sprintf("Block export of NOT_CONFIRMED campaign and diagnose fresh-seed failure: %s", confirm.PrimaryFailureReason),
				EvidenceIDs: []string{confirm.ConfirmSubmissionID},
			})
		}
	} else if confirm.OptimismDriftPct >= optimismDriftThresholdPct {
		actions = append(actions, FrameworkRSIAction{
			Layer:       "gate",
			Category:    "in-loop-optimism-drift",
			TargetOwner: "internal/funnel",
			Summary:     fmt.Sprintf("The search overstated the speedup by %.1f%% (time reduction %.2f%%, re-test %.2f%%); compare the per-case timings of screen and confirm, small shapes first", confirm.OptimismDriftPct, confirm.InLoopGainPct, confirm.ConfirmedGainPct),
			EvidenceIDs: []string{confirm.ConfirmSubmissionID},
		})
	}
	if wb != nil && wb.DeadlineVoidWinnerID != "" {
		actions = append(actions, FrameworkRSIAction{
			Layer:       "guard",
			Category:    "deadline-void-score-cutoff",
			TargetOwner: "internal/search",
			Summary:     fmt.Sprintf("Reserve confirm/score buffer before hard wall deadline: quick winner %s (%.2fx) lost its auto-promoted score run as void (confirmed %.2fx)", wb.DeadlineVoidWinnerID, wb.DeadlineVoidLostSpeedup, wb.ConfirmedOrChampSpeedup),
			EvidenceIDs: []string{wb.DeadlineVoidWinnerID},
		})
	}
	if wb != nil && wb.ReactiveSpillMismatchID != "" {
		actions = append(actions, FrameworkRSIAction{
			Layer:       "guard",
			Category:    "reactive-kb-spill-mismatch",
			TargetOwner: "internal/search",
			Summary:     fmt.Sprintf("Reactive KB injection on high-spill step %s did not include dynamic tiling/spill-elimination guidance; pin spill-card routing ahead of lexical matches", wb.ReactiveSpillMismatchID),
			EvidenceIDs: []string{wb.ReactiveSpillMismatchID},
		})
	}
	slices.SortStableFunc(actions, func(a, b FrameworkRSIAction) int {
		return retroLayerRank(a.Layer) - retroLayerRank(b.Layer)
	})
	return actions
}
