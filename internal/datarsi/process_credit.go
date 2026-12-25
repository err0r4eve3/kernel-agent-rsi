package datarsi

import (
	"math"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

const (
	procevoDeadbandEps     = 0.02
	procevoNegAlpha        = 0.20
	procevoBestBeta        = 0.12
	procevoBestMarginDelta = 0.01
	procevoChecklistEta    = 0.05
	procevoChecklistBudget = 0.30
	procevoStateAdvWeight  = 0.25
)

type stepProcessCredit struct {
	stateProgress      float64
	gatedStateProgress float64
	checklistGain      float64
	processCredit      float64
	semanticRegression bool
	suppressedSelfCert bool
}

type processAttributionSummary struct {
	credits                          map[string]stepProcessCredit
	verifiedProgressSteps            int
	failedChainsWithVerifiedProgress int
	successChainsWithSemanticRegress int
	suppressedSelfCertSteps          int
}

// normalizedStateQuality maps a trajectory step to q in [-1, 1] following ProcEvo App. A.7.
func normalizedStateQuality(verdict string, solScore, speedupPct float64) float64 {
	v := strings.ToUpper(strings.TrimSpace(verdict))
	switch v {
	case "CONTROL_ONLY":
		return 0.0
	case "COMPILE_ERROR", "REJECTED_T0":
		return -0.25
	case "SANITIZER_ERROR", "INCORRECT":
		return -0.45
	case "CHECK_MEASUREMENT", "SUSPICIOUS_TOO_FAST":
		return -0.60
	case "INCONCLUSIVE", "NOISY", "INFRA_ERROR", "VOID":
		return 0.0
	default:
		spd := speedupPct / 100.0
		if spd < -0.5 {
			spd = -0.5
		} else if spd > 2.0 {
			spd = 2.0
		}
		return math.Tanh((solScore-0.5)*4.0 + 0.5*spd)
	}
}

func hasObjectiveToolEvidence(trace string) bool {
	low := strings.ToLower(trace)
	for _, tok := range []string{"regs:", "spill:", "occ:", "roofline", "sol", "ir_diff", "ir-diff", "profile", "latency_us"} {
		if strings.Contains(low, tok) {
			return true
		}
	}
	return false
}

// checklistMaturities returns (t0_legality, t1_oracle_correctness, hw_mechanism_evidence) in {0, 0.5, 1.0}.
// Weights match ProcEvo App. B.5: t0_legality=1, t1_oracle_correctness=3, hw_mechanism_evidence=2 (max potential=6).
func checklistMaturities(t Trajectory, seenTemplate bool) (mT0, mT1, mHW float64, suppressed bool) {
	v := strings.ToUpper(strings.TrimSpace(t.Verdict))
	switch v {
	case "COMPILE_ERROR", "REJECTED_T0":
		return 0.0, 0.0, 0.0, seenTemplate
	case "CONTROL_ONLY", "INFRA_ERROR", "VOID":
		return 0.0, 0.0, 0.0, false
	default:
		mT0 = 1.0
	}

	switch v {
	case "INCORRECT", "SANITIZER_ERROR", "CHECK_MEASUREMENT", "SUSPICIOUS_TOO_FAST":
		mT1 = 0.0
	case "NOISY", "INCONCLUSIVE":
		mT1 = 0.5
	case "GAIN":
		if strings.Contains(strings.ToLower(t.MaskReason), "quick") {
			mT1 = 0.5
		} else {
			mT1 = 1.0
		}
	default:
		mT1 = 0.5
	}

	// Anti-self-certification: repeated template hashes or prose-only summaries cannot advance maturity.
	if seenTemplate {
		return mT0, mT1, 0.0, true
	}
	if v == "GAIN" && t.SpeedupPct >= 2.0 {
		mHW = 1.0
	} else if (mT1 >= 0.5 && strings.TrimSpace(t.DiffHunk) != "" && v != "REGRESSION" && v != "REGRESSION_VS_PARENT") || hasObjectiveToolEvidence(t.TraceExcerpt) {
		mHW = 0.5
	} else {
		mHW = 0.0
	}
	return mT0, mT1, mHW, false
}

func checklistPotential(mT0, mT1, mHW float64) float64 {
	return 1.0*mT0 + 3.0*mT1 + 2.0*mHW
}

func sigmoid(z float64) float64 {
	if z >= 0 {
		ez := math.Exp(-z)
		return 1.0 / (1.0 + ez)
	}
	ez := math.Exp(z)
	return ez / (1.0 + ez)
}

// computeProcessAttribution computes ProcEvo dual-channel deterministic process attribution
// across chains: deadband + historical-best state progress gated by trajectory-relative score,
// plus checklist maturity potential with anti-self-certification and semantic regression flags.
func computeProcessAttribution(trajs []Trajectory) processAttributionSummary {
	res := processAttributionSummary{
		credits: make(map[string]stepProcessCredit, len(trajs)),
	}
	if len(trajs) == 0 {
		return res
	}

	byChain := make(map[string][]Trajectory)
	for _, t := range trajs {
		cid := t.ChainID
		if cid == "" {
			cid, _ = inferChainAndTurn(t)
		}
		byChain[cid] = append(byChain[cid], t)
	}

	type chainResult struct {
		cid       string
		score     float64
		succeeded bool
		steps     []struct {
			epID       string
			baseReturn float64
			sc         stepProcessCredit
		}
	}
	chainOrder := make([]string, 0, len(byChain))
	for cid := range byChain {
		chainOrder = append(chainOrder, cid)
	}
	sort.Strings(chainOrder)

	chainResults := make([]chainResult, 0, len(chainOrder))
	for _, cid := range chainOrder {
		items := byChain[cid]
		sort.SliceStable(items, func(i, j int) bool {
			if items[i].TurnIndex != items[j].TurnIndex {
				return items[i].TurnIndex < items[j].TurnIndex
			}
			return items[i].EpisodeID < items[j].EpisodeID
		})

		qPrev := 0.0
		qBest := 0.0
		phiPrev := 0.0
		seenTpl := make(map[string]bool)
		rawGains := make([]float64, len(items))
		stepCredits := make([]stepProcessCredit, len(items))
		sumRawGain := 0.0
		sumStepRew := 0.0
		termRew := 0.0
		succeeded := false
		hasVerifiedProg := false
		hasSemanticReg := false

		for i, t := range items {
			isQuickUnconfirmed := strings.HasPrefix(t.MaskReason, "quick_screen_unconfirmed")
			if t.MaskSample && !isQuickUnconfirmed {
				continue
			}
			qCur := normalizedStateQuality(t.Verdict, t.SOLScore, t.SpeedupPct)
			// Clamp recovery baseline at 0.0 when climbing out of a negative-quality step without surpassing qBest,
			// so partial recovery never earns higher stateProgress than the original breakthrough step.
			refPrev := qPrev
			if qPrev < 0 && qCur <= qBest {
				refPrev = 0.0
			}
			rawDelta := qCur - refPrev
			delta := rawDelta
			if math.Abs(rawDelta) < procevoDeadbandEps {
				delta = 0.0
			}
			localPos := math.Max(0.0, delta)
			localNeg := math.Max(0.0, -delta)
			bestBonus := math.Max(0.0, qCur-qBest-procevoBestMarginDelta)
			pt := localPos - procevoNegAlpha*localNeg + procevoBestBeta*bestBonus
			qPrev = qCur
			if qCur > qBest {
				qBest = qCur
			}

			isDupTpl := false
			if t.TemplateHash != "" {
				isDupTpl = seenTpl[t.TemplateHash]
				seenTpl[t.TemplateHash] = true
			}
			mT0, mT1, mHW, suppressed := checklistMaturities(t, isDupTpl)
			rawG := 0.0
			semReg := false
			if !suppressed {
				phiCur := checklistPotential(mT0, mT1, mHW)
				netPhi := phiCur - phiPrev
				semReg = netPhi < -1e-9
				rawG = math.Max(0.0, netPhi)
				phiPrev = phiCur
			}

			u := procevoChecklistEta * rawG
			rawGains[i] = u
			sumRawGain += u
			stepCredits[i] = stepProcessCredit{
				stateProgress:      pt,
				semanticRegression: semReg,
				suppressedSelfCert: suppressed,
			}
			if suppressed {
				res.suppressedSelfCertSteps++
			}
			if semReg {
				hasSemanticReg = true
			}
			rStep := immediateReward(t.Verdict, t.SOLDelta, t.SpeedupPct)
			sumStepRew += rStep
			termRew = rStep
			if strings.ToUpper(strings.TrimSpace(t.Verdict)) == "GAIN" && !isQuickUnconfirmed {
				succeeded = true
			}
		}

		gammaTraj := 0.0
		if sumRawGain > 0 {
			gammaTraj = math.Min(1.0, procevoChecklistBudget/sumRawGain)
		}
		cr := chainResult{cid: cid, succeeded: succeeded}
		for i, t := range items {
			sc := stepCredits[i]
			if !t.MaskSample || strings.HasPrefix(t.MaskReason, "quick_screen_unconfirmed") {
				sc.checklistGain = gammaTraj * rawGains[i]
				if sc.checklistGain > 1e-9 {
					res.verifiedProgressSteps++
					hasVerifiedProg = true
				}
			}
			sumStepRew += sc.checklistGain
			cr.steps = append(cr.steps, struct {
				epID       string
				baseReturn float64
				sc         stepProcessCredit
			}{epID: t.EpisodeID, baseReturn: t.DiscountedSOLReturn, sc: sc})
		}
		lenFrac := math.Min(1.0, float64(len(items))/6.0)
		cr.score = 0.70*sumStepRew + 0.30*termRew - 0.10*lenFrac
		if !succeeded && hasVerifiedProg {
			res.failedChainsWithVerifiedProgress++
		}
		if succeeded && hasSemanticReg {
			res.successChainsWithSemanticRegress++
		}
		chainResults = append(chainResults, cr)
	}

	meanS := 0.0
	for _, cr := range chainResults {
		meanS += cr.score
	}
	meanS /= float64(len(chainResults))
	varS := 0.0
	for _, cr := range chainResults {
		d := cr.score - meanS
		varS += d * d
	}
	stdS := math.Sqrt(varS / float64(len(chainResults)))

	for _, cr := range chainResults {
		z := 0.0
		if stdS > 1e-9 {
			z = (cr.score - meanS) / stdS
		}
		gate := sigmoid(z)
		for _, st := range cr.steps {
			sc := st.sc
			sc.gatedStateProgress = gate * sc.stateProgress
			sc.processCredit = st.baseReturn + sc.checklistGain + procevoStateAdvWeight*sc.gatedStateProgress
			res.credits[st.epID] = sc
		}
	}
	return res
}

// summarizeSubmissionProcessCredit computes compact ProcEvo process metrics directly on campaign submissions.
func summarizeSubmissionProcessCredit(subs []store.Submission, parsed []rawTrajectoryResult) ProcessAttributionStats {
	parentByID := make(map[string]string, len(subs))
	for _, s := range subs {
		parentByID[s.ID] = s.ParentID
	}
	resolveRootChain := func(id string) string {
		cur := id
		seen := make(map[string]bool)
		for {
			if cur == "" || cur == "root" {
				return id
			}
			seen[cur] = true
			p := parentByID[cur]
			if p == "" || p == "root" || seen[p] {
				return cur
			}
			cur = p
		}
	}

	var trajs []Trajectory
	for i, s := range subs {
		if !s.Terminal() || s.Purpose == store.PurposeConfirm {
			continue
		}
		r := parsed[i]
		v := strings.ToUpper(strings.TrimSpace(r.Verdict))
		if v == "PASS_FASTER" {
			v = "GAIN"
		} else if v == "PASS_SLOWER_ON_TAIL" || v == "PASS_SLOWER_THAN_PARENT" {
			v = "REGRESSION_VS_PARENT"
		}
		spd := r.GainVsBaselinePct
		solScore, solDelta := computeSOLFromSpeedup(spd, defaultSOLFloorFactor, v == "GAIN" || strings.HasPrefix(v, "PASS_"))
		cid := resolveRootChain(s.ID)
		mask := s.State == store.SubmissionInfra || s.State == store.SubmissionVoid
		maskReason := ""
		if s.Purpose == "quick" && v == "GAIN" {
			mask = true
			maskReason = "quick_screen_unconfirmed"
		}
		trajs = append(trajs, Trajectory{
			EpisodeID:    s.ID,
			ChainID:      cid,
			TurnIndex:    i,
			ParentID:     s.ParentID,
			Verdict:      v,
			SOLScore:     solScore,
			SOLDelta:     solDelta,
			SpeedupPct:   spd,
			TemplateHash: s.SourceSHA256,
			TraceExcerpt: r.Diagnostic + " " + r.Reason,
			MaskSample:   mask,
			MaskReason:   maskReason,
		})
	}
	summary := computeProcessAttribution(trajs)
	return ProcessAttributionStats{
		VerifiedProgressSteps:            summary.verifiedProgressSteps,
		FailedChainsWithVerifiedProgress: summary.failedChainsWithVerifiedProgress,
		SuccessChainsWithSemanticRegress: summary.successChainsWithSemanticRegress,
		SuppressedSelfCertSteps:          summary.suppressedSelfCertSteps,
	}
}
