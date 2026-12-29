package funnel

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Promotion rules. Strict is the default: one NOISY case rejects the candidate. Guardrail asks for a
// significant gain of the objective (weighted total time or geomean), and for every case only a proof that it did not slow
// down by more than GuardrailPct.
const (
	RuleStrict    = "strict"
	RuleGuardrail = "guardrail"

	defaultGuardrailPct      = 3.0
	defaultGuardrailMaxPairs = 16
	guardrailMinCasePairs    = 4 // below this a case bound is not trusted
)

// CheckPromotionRule rejects unknown rule names. An empty name means the default.
func CheckPromotionRule(rule string) error {
	switch rule {
	case "", RuleStrict, RuleGuardrail:
		return nil
	}
	return fmt.Errorf("unknown promotion rule %q (want %s or %s)", rule, RuleStrict, RuleGuardrail)
}

// GuardrailReport is the evidence behind a guardrail decision.
type GuardrailReport struct {
	Passed           bool    `json:"passed"`
	Reason           string  `json:"reason"`
	Rejected         bool    `json:"rejected,omitempty"` // more pairs cannot help
	PrimaryGainPct   float64 `json:"primary_gain_pct"`
	PrimaryMarginPct float64 `json:"primary_margin_pct"`
	PrimaryPassed    bool    `json:"primary_passed"`
	GuardPct         float64 `json:"guard_pct"`
	Looks            int     `json:"looks"`                     // planned looks; every bound is corrected for them
	UndecidedCases   []int   `json:"undecided_cases,omitempty"` // may still be slower than the guardrail
}

// guardrailTargets lists the pair counts at which the data may be judged.
func guardrailTargets(initial, maxPairs int) []int {
	targets := []int{initial}
	for _, n := range []int{8, 16, 32} {
		if n > initial && n <= maxPairs {
			targets = append(targets, n)
		}
	}
	return targets
}

// guardrailOptions corrects the per-case bounds for all cases and all planned looks.
func guardrailOptions(opts verify.VerdictOptions, looks int) verify.VerdictOptions {
	opts.FWERComparisons = max(1, opts.FWERComparisons) * max(1, looks)
	return opts
}

// evaluateGuardrail judges the rows measured so far. verdicts must come from the same rows with
// options from guardrailOptions, and index i of both slices must describe the same case.
func evaluateGuardrail(rows []map[string]any, verdicts []verify.VerdictResult, weights map[int]float64, mode string, guardPct float64, opts verify.VerdictOptions, looks int) GuardrailReport {
	if guardPct <= 0 {
		guardPct = defaultGuardrailPct
	}
	g := GuardrailReport{GuardPct: guardPct, Looks: looks}
	reject := func(format string, args ...any) GuardrailReport {
		g.Rejected = true
		g.Reason = fmt.Sprintf(format, args...)
		return g
	}
	if len(rows) == 0 || len(rows) != len(verdicts) {
		return reject("no complete timing rows")
	}
	for _, v := range verdicts {
		switch v.Verdict {
		case "INCORRECT", "CHECK_MEASUREMENT", "REGRESSION":
			return reject("case %v is %s", v.Case, v.Verdict)
		case "NOISY":
			joined := strings.Join(v.Reasons, " ")
			if strings.Contains(joined, "prior valid run") {
				return reject("case %v contradicts an earlier valid run", v.Case)
			}
			if isResidentEnvJitterReason(joined) {
				return reject("case %v tainted by environment jitter or clock drift", v.Case)
			}
		case "GAIN", "CONTROL_ONLY":
			continue
		}
		id, ok := caseIDOf(v.Case)
		if !ok {
			return reject("case %v has no numeric ID", v.Case)
		}
		if v.NPairs < guardrailMinCasePairs || v.MeanReductionPct == nil || v.MarginPct == nil ||
			*v.MeanReductionPct-*v.MarginPct <= -guardPct {
			g.UndecidedCases = append(g.UndecidedCases, id)
		}
	}
	objective, estimate := "weighted total time", primaryGain
	if strings.EqualFold(strings.TrimSpace(mode), "geomean") {
		objective, estimate = "geomean time", geomeanGain
	}
	gain, margin, err := estimate(rows, weights, guardrailZ(opts.SigmaMult, looks))
	if err != nil {
		return reject("%v", err)
	}
	floor := opts.FloorPct
	if floor <= 0 {
		floor = 0.5
	}
	g.PrimaryGainPct, g.PrimaryMarginPct = gain, margin
	g.PrimaryPassed = gain-margin > floor
	switch {
	case gain <= 0:
		return reject("%s did not improve (%.2f%%)", objective, gain)
	case !g.PrimaryPassed:
		g.Reason = fmt.Sprintf("%s gain %.2f%% ±%.2f%% is not significant", objective, gain, margin)
	case len(g.UndecidedCases) > 0:
		g.Reason = fmt.Sprintf("cases %v may be more than %.1f%% slower", g.UndecidedCases, guardPct)
	default:
		g.Passed = true
		g.Reason = fmt.Sprintf("%s gain %.2f%% ±%.2f%%; no case is more than %.1f%% slower", objective, gain, margin, guardPct)
	}
	return g
}

// primaryGain estimates the weighted total-time reduction and its margin with a ratio estimator.
// One process times several cases, so their errors are correlated. Adding the standard errors
// (instead of the variances) is an upper bound for every possible correlation.
func primaryGain(rows []map[string]any, weights map[int]float64, z float64) (gainPct, marginPct float64, err error) {
	type caseStat struct {
		w            float64
		pairs        [][2]float64
		meanC, meanD float64
	}
	var stats []caseStat
	var totC, totD float64
	for _, row := range rows {
		pairs, perr := rowPairs(row)
		if perr != nil {
			return 0, 0, perr
		}
		if len(pairs) < 2 {
			return 0, 0, fmt.Errorf("case %v has %d timing pairs, want at least 2", row["case"], len(pairs))
		}
		st := caseStat{w: 1, pairs: pairs}
		if id, ok := caseIDOf(row["case"]); ok {
			st.w = CaseWeight(weights, id)
		}
		for _, p := range pairs {
			st.meanC += p[0] / float64(len(pairs))
			st.meanD += p[1] / float64(len(pairs))
		}
		totC += st.w * st.meanC
		totD += st.w * st.meanD
		stats = append(stats, st)
	}
	if !(totC > 0) || math.IsInf(totC, 0) || math.IsNaN(totD) {
		return 0, 0, fmt.Errorf("timing pairs have no positive finite total")
	}
	ratio := totD / totC
	se := 0.0
	for _, st := range stats {
		n := float64(len(st.pairs))
		ss := 0.0
		for _, p := range st.pairs {
			e := (p[1] - ratio*p[0]) - (st.meanD - ratio*st.meanC)
			ss += e * e
		}
		se += st.w * math.Sqrt(ss/(n-1)/n)
	}
	return 100 * (1 - ratio), 100 * z * se / totC, nil
}

// geomeanGain is primaryGain for the geomean objective: the weighted mean of the log time ratios. It
// adds standard errors for the same reason.
func geomeanGain(rows []map[string]any, weights map[int]float64, z float64) (gainPct, marginPct float64, err error) {
	var sum, se, total float64
	for _, row := range rows {
		pairs, perr := rowPairs(row)
		if perr != nil {
			return 0, 0, perr
		}
		n := float64(len(pairs))
		if n < 2 {
			return 0, 0, fmt.Errorf("case %v has %d timing pairs, want at least 2", row["case"], len(pairs))
		}
		w := 1.0
		if id, ok := caseIDOf(row["case"]); ok {
			w = CaseWeight(weights, id)
		}
		logs, mean, ss := make([]float64, 0, len(pairs)), 0.0, 0.0
		for _, p := range pairs {
			l := math.Log(p[1] / p[0])
			if !(p[0] > 0) || !(p[1] > 0) || math.IsInf(l, 0) || math.IsNaN(l) {
				return 0, 0, fmt.Errorf("case %v has a non-positive timing pair", row["case"])
			}
			logs = append(logs, l)
			mean += l / n
		}
		for _, l := range logs {
			ss += (l - mean) * (l - mean)
		}
		sum += w * mean
		se += w * math.Sqrt(ss/(n-1)/n)
		total += w
	}
	ratio := math.Exp(sum / total)
	return 100 * (1 - ratio), 100 * ratio * math.Expm1(z*se/total), nil
}

// guardrailZ is the Go copy of bonferroni_z in verdict.rs, for the one bound that Rust does not compute.
func guardrailZ(base float64, looks int) float64 {
	if base <= 0 {
		base = 3
	}
	if looks <= 1 {
		return base
	}
	tail := func(z float64) float64 { return 0.5 * math.Erfc(z/math.Sqrt2) }
	target := tail(base) / float64(looks)
	lo, hi := base, 20.0
	for range 80 {
		if mid := (lo + hi) / 2; tail(mid) > target {
			lo = mid
		} else {
			hi = mid
		}
	}
	return hi
}

// rowPairs reads pairs_us from a live row or from one decoded from JSON.
func rowPairs(row map[string]any) ([][2]float64, error) {
	var out [][2]float64
	switch raw := row["pairs_us"].(type) {
	case [][]float64:
		for _, p := range raw {
			if len(p) != 2 {
				return nil, fmt.Errorf("case %v has a malformed timing pair", row["case"])
			}
			out = append(out, [2]float64{p[0], p[1]})
		}
	case []any:
		for _, item := range raw {
			p, _ := item.([]any)
			if len(p) != 2 {
				return nil, fmt.Errorf("case %v has a malformed timing pair", row["case"])
			}
			a, okA := p[0].(float64)
			b, okB := p[1].(float64)
			if !okA || !okB {
				return nil, fmt.Errorf("case %v has a non-numeric timing pair", row["case"])
			}
			out = append(out, [2]float64{a, b})
		}
	}
	return out, nil
}

// guardrailLooks judges, extends the cases that can still change the decision, and judges again.
func guardrailLooks(targets, allCases []int, judge func() (GuardrailReport, error), extend func(cases []int, pairs int) error) (GuardrailReport, error) {
	g, err := judge()
	for _, target := range targets[1:] {
		if err != nil || g.Passed || g.Rejected {
			break
		}
		cases := g.UndecidedCases
		if !g.PrimaryPassed {
			cases = allCases
		}
		if err = extend(cases, target); err == nil {
			g, err = judge()
		}
	}
	return g, err
}

// judgeGuardrail is judge for RuleGuardrail.
func (s *screenRun) judgeGuardrail(base verify.VerdictOptions) (Aggregate, error) {
	cfg, rep := &s.cfg, &s.rep
	targets := guardrailTargets(s.effectiveProcs, cfg.GuardrailMaxPairs)
	opts := guardrailOptions(base, len(targets))
	s.usedOpts = opts
	var agg Aggregate
	judge := func() (GuardrailReport, error) {
		s.buildRows()
		vres, err := cfg.Verifier.Verdict(s.rows, opts)
		if err != nil {
			return GuardrailReport{}, err
		}
		if s.residentT2 {
			downgradeResidentEnvJitterToNoisy(s.rows, vres.Verdicts)
		}
		applyOrderBiasGuard(vres.Verdicts, s.schedule, opts.FloorPct)
		s.vres, rep.StageReached, rep.T2Rows, rep.Verdicts = vres, "T2", s.rows, vres.Verdicts
		agg = AggregateVerdictsWithMode(vres.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode)
		return evaluateGuardrail(s.rows, vres.Verdicts, cfg.CaseWeights, cfg.ObjectiveMode, cfg.GuardrailPct, opts, len(targets)), nil
	}
	g, err := guardrailLooks(targets, cfg.Cases, judge, s.extendCases)
	if err != nil {
		return Aggregate{}, err
	}
	agg.Guardrail = &g
	return agg, nil
}

// extendCases times only the given cases until each has the wanted number of pairs. Cases with the
// same count share processes. Each case keeps a prefix of the common balanced schedule.
func (s *screenRun) extendCases(cases []int, pairs int) error {
	groups := map[int][]*pairedCase{}
	for _, p := range s.paired {
		if n := len(p.runs[0]); n < pairs && slices.Contains(cases, p.caseID) {
			groups[n] = append(groups[n], p)
		}
	}
	counts := make([]int, 0, len(groups))
	for n := range groups {
		counts = append(counts, n)
	}
	slices.Sort(counts)
	allCases, allPaired := s.cfg.Cases, s.paired
	defer func() { s.cfg.Cases, s.paired = allCases, allPaired }()
	for _, n := range counts {
		sched := BalancedOrderOffset(pairs-n, 2*n)
		s.paired, s.cfg.Cases = groups[n], nil
		for _, p := range groups[n] {
			s.cfg.Cases = append(s.cfg.Cases, p.caseID)
		}
		if err := s.timeExtra(sched); err != nil {
			return err
		}
		if 2*pairs > len(s.schedule) {
			s.schedule = BalancedOrder(pairs)
		}
		s.rep.PromotionStats.T2ProcsExecuted += len(sched)
		s.rep.PromotionStats.T2AdaptiveEscalated = true
		s.rep.PromotionStats.T2ProcsSaved = 0
	}
	return nil
}
