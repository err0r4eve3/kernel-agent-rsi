package datarsi

import (
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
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
	switch learningVerdict(verdict, "") {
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
	v := learningVerdict(t.Verdict, "")
	switch verify.OutcomeOf(v, "") {
	case verify.OutcomeNotBuilt:
		return 0.0, 0.0, 0.0, seenTemplate
	case verify.OutcomeControl, verify.OutcomeBrokeOff, verify.OutcomeVoided:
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
	} else if (mT1 >= 0.5 && strings.TrimSpace(t.DiffHunk) != "" && !verify.IsSlowerVerdict(v)) || hasObjectiveToolEvidence(t.TraceExcerpt) {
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

func isQuickUnconfirmed(t Trajectory) bool {
	return strings.HasPrefix(t.MaskReason, "quick_screen_unconfirmed")
}

// stepProgress is what one step added to the steps that led to it.
type stepProgress struct {
	counted   bool // masked steps add nothing
	checklist float64
	credit    stepProcessCredit
}

// continued reports whether a later step that counts builds on step i, directly or through masked steps.
func (l lineage) continued(i int, progress []stepProgress) bool {
	for _, c := range l.children[i] {
		if progress[c].counted || l.continued(c, progress) {
			return true
		}
	}
	return false
}

// progress compares every step with its own ancestors, never with a sibling.
func (l lineage) progress(trajs []Trajectory) []stepProgress {
	type state struct {
		qPrev, qBest, phi float64
		templates         []string
	}
	after := make([]state, len(trajs))
	out := make([]stepProgress, len(trajs))
	for _, i := range l.order {
		t := trajs[i]
		var st state
		if p := l.parent[i]; p >= 0 {
			st = after[p]
			st.templates = slices.Clip(st.templates)
		}
		if t.MaskSample && !isQuickUnconfirmed(t) {
			after[i] = st
			continue
		}
		qCur := normalizedStateQuality(t.Verdict, t.SOLScore, t.SpeedupPct)
		// Clamp recovery baseline at 0.0 when climbing out of a negative-quality step without surpassing qBest,
		// so partial recovery never earns higher stateProgress than the original breakthrough step.
		refPrev := st.qPrev
		if st.qPrev < 0 && qCur <= st.qBest {
			refPrev = 0.0
		}
		delta := qCur - refPrev
		if math.Abs(delta) < procevoDeadbandEps {
			delta = 0.0
		}
		bestBonus := math.Max(0.0, qCur-st.qBest-procevoBestMarginDelta)
		pt := math.Max(0.0, delta) - procevoNegAlpha*math.Max(0.0, -delta) + procevoBestBeta*bestBonus
		st.qPrev = qCur
		st.qBest = math.Max(st.qBest, qCur)

		isDupTpl := t.TemplateHash != "" && slices.Contains(st.templates, t.TemplateHash)
		if t.TemplateHash != "" && !isDupTpl {
			st.templates = append(st.templates, t.TemplateHash)
		}
		mT0, mT1, mHW, suppressed := checklistMaturities(t, isDupTpl)
		rawG, semReg := 0.0, false
		if !suppressed {
			phi := checklistPotential(mT0, mT1, mHW)
			semReg = phi-st.phi < -1e-9
			rawG = math.Max(0.0, phi-st.phi)
			st.phi = phi
		}
		after[i] = st
		out[i] = stepProgress{
			counted: true, checklist: procevoChecklistEta * rawG,
			credit: stepProcessCredit{stateProgress: pt, semanticRegression: semReg, suppressedSelfCert: suppressed},
		}
	}
	return out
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

	trajs = slices.Clone(trajs)
	byChain := make(map[string][]int)
	for i := range trajs {
		if trajs[i].ChainID == "" {
			trajs[i].ChainID, trajs[i].TurnIndex = inferChainAndTurn(trajs[i])
		}
		byChain[trajs[i].ChainID] = append(byChain[trajs[i].ChainID], i)
	}
	links := linkLineage(trajs)
	progress := links.progress(trajs)

	type chainResult struct {
		score float64
		steps []struct {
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
		rawGains := make([]float64, len(items))
		stepCredits := make([]stepProcessCredit, len(items))
		sumRawGain := 0.0
		sumStepRew := 0.0
		termRew := math.Inf(-1) // of the best step that nothing in the chain continues
		succeeded := false
		hasVerifiedProg := false
		hasSemanticReg := false

		for i, idx := range items {
			t, pr := trajs[idx], progress[idx]
			if !pr.counted {
				continue
			}
			rawGains[i] = pr.checklist
			sumRawGain += pr.checklist
			stepCredits[i] = pr.credit
			if pr.credit.suppressedSelfCert {
				res.suppressedSelfCertSteps++
			}
			hasSemanticReg = hasSemanticReg || pr.credit.semanticRegression
			rStep := immediateReward(t.Verdict, t.SOLDelta, t.SpeedupPct)
			sumStepRew += rStep
			if !links.continued(idx, progress) {
				termRew = math.Max(termRew, rStep)
			}
			if strings.ToUpper(strings.TrimSpace(t.Verdict)) == "GAIN" && !isQuickUnconfirmed(t) {
				succeeded = true
			}
		}
		if math.IsInf(termRew, -1) {
			termRew = 0
		}

		gammaTraj := 0.0
		if sumRawGain > 0 {
			gammaTraj = math.Min(1.0, procevoChecklistBudget/sumRawGain)
		}
		var cr chainResult
		for i, idx := range items {
			t, sc := trajs[idx], stepCredits[i]
			if progress[idx].counted {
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
		v := learningVerdict(r.Verdict, r.ErrorStage)
		if v == "PASS_FASTER" { // a quick one is masked below
			v = "GAIN"
		}
		spd := r.GainVsBaselinePct
		if spd == 0 { // quick reports a ratio instead
			spd = memory.ReductionPctFromSpeedup(r.ObjectiveSpeedup)
		}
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
