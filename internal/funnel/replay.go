package funnel

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ReplayPolicy is a promotion policy to try on recorded samples.
type ReplayPolicy struct {
	Name         string  `json:"name"`
	Rule         string  `json:"rule"`
	GuardrailPct float64 `json:"guardrail_pct,omitempty"`
	Looks        []int   `json:"looks,omitempty"` // pair counts at which the data is judged; empty = all pairs at once
	SigmaMult    float64 `json:"sigma_mult,omitempty"`
	FloorPct     float64 `json:"floor_pct,omitempty"`
}

// ReplayOutcome is one policy's decision about one recorded screen.
type ReplayOutcome struct {
	ID             string `json:"id"`
	RecordedPassed bool   `json:"recorded_passed"`
	Passed         bool   `json:"passed"`
	Reason         string `json:"reason,omitempty"`
	CasePairs      int    `json:"case_pairs"`            // timing pairs used, summed over cases
	OutOfData      bool   `json:"out_of_data,omitempty"` // the policy wanted more pairs than were recorded
	Confirmed      *bool  `json:"confirmed,omitempty"`   // result of the independent re-test, when one exists
	Ambiguous      bool   `json:"ambiguous,omitempty"`   // matching re-tests disagree, so Confirmed is unset
}

// ReplayPolicyReport summarizes one policy.
type ReplayPolicyReport struct {
	Policy          ReplayPolicy    `json:"policy"`
	Screens         int             `json:"screens"`
	Passed          int             `json:"passed"`
	Changed         int             `json:"changed"` // decisions that differ from the recorded ones
	ConfirmedPasses int             `json:"confirmed_passes"`
	RefutedPasses   int             `json:"refuted_passes"` // passed here, failed the independent re-test
	UntestedPasses  int             `json:"untested_passes"`
	OutOfData       int             `json:"out_of_data"`
	CasePairs       int             `json:"case_pairs"`
	Outcomes        []ReplayOutcome `json:"outcomes"`
}

// ReplayReport is the result of replaying recordings.
type ReplayReport struct {
	Records    int                  `json:"records"`
	Replayable int                  `json:"replayable"` // records with raw T2 samples
	Mismatches []string             `json:"mismatches"` // the recorded rule gave another decision than recorded
	Policies   []ReplayPolicyReport `json:"policies"`
}

// DefaultReplayPolicies compares the two promotion rules on the recorded data.
func DefaultReplayPolicies() []ReplayPolicy {
	return []ReplayPolicy{
		{Name: "strict", Rule: RuleStrict},
		{Name: "guardrail", Rule: RuleGuardrail, GuardrailPct: defaultGuardrailPct, Looks: []int{4, 8, 16}},
	}
}

// LoadRecording reads a recording.jsonl or a single paired.json from an older run.
func LoadRecording(path string) ([]ScreenRecord, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var old struct {
		Schema   string                 `json:"schema"` // an older run wrote none
		Rows     []map[string]any       `json:"rows"`
		Verdicts []verify.VerdictResult `json:"verdicts"`
	}
	if json.Unmarshal(raw, &old) == nil && old.Schema == "" && len(old.Rows) > 0 {
		agg := AggregateVerdicts(old.Verdicts, nil)
		return []ScreenRecord{{ID: path, Stage: "T2", Rows: old.Rows, Verdicts: old.Verdicts, Aggregate: &agg, Passed: agg.Pass()}}, nil
	}
	var out []ScreenRecord
	rd := bufio.NewReader(bytes.NewReader(raw))
	for n := 1; ; n++ {
		line, rerr := rd.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			var rec ScreenRecord
			if err := json.Unmarshal(line, &rec); err != nil {
				return nil, fmt.Errorf("%s line %d: %w", path, n, err)
			}
			if rec.Schema != recordingSchema {
				return nil, fmt.Errorf("%s line %d: unsupported schema %q", path, n, rec.Schema)
			}
			out = append(out, rec)
		}
		if errors.Is(rerr, io.EOF) {
			return out, nil
		}
		if rerr != nil {
			return nil, rerr
		}
	}
}

// Replay judges recorded screens under other policies. It can only reveal samples that were recorded:
// it says nothing about candidates that another policy would have proposed next.
func Replay(vc *verify.Client, records []ScreenRecord, policies []ReplayPolicy) (ReplayReport, error) {
	rep := ReplayReport{Records: len(records), Mismatches: []string{}}
	retests := map[string]retestResult{}
	for _, r := range records {
		key, ok := retestKeyOf(r)
		if !r.Confirmation || !ok {
			continue
		}
		res, seen := retests[key]
		if !seen {
			res.passed = r.Passed
		}
		res.ambiguous = res.ambiguous || res.passed != r.Passed
		retests[key] = res
	}
	var usable []ScreenRecord
	for _, r := range records {
		if len(r.Rows) == 0 {
			continue
		}
		usable = append(usable, r)
		if r.Schema != "" {
			agg, _, err := rejudge(vc, r)
			if err != nil {
				return rep, fmt.Errorf("replay %s: %w", r.ID, err)
			}
			if agg.Pass() != r.Passed {
				rep.Mismatches = append(rep.Mismatches, r.ID)
			}
		}
	}
	rep.Replayable = len(usable)
	for _, pol := range policies {
		if err := CheckPromotionRule(pol.Rule); err != nil {
			return rep, err
		}
		pr := ReplayPolicyReport{Policy: pol}
		for _, r := range usable {
			if r.Confirmation {
				continue // the re-test is the reference, not a decision to compare
			}
			out, err := replayOne(vc, r, pol)
			if err != nil {
				return rep, fmt.Errorf("replay %s under %s: %w", r.ID, pol.Name, err)
			}
			if key, ok := retestKeyOf(r); ok {
				if res, tested := retests[key]; tested {
					if res.ambiguous {
						out.Ambiguous = true
					} else {
						out.Confirmed = &res.passed
					}
				}
			}
			pr.Screens++
			pr.CasePairs += out.CasePairs
			// A decision that lacked samples is listed but not compared with other policies.
			if out.OutOfData {
				pr.OutOfData++
				pr.Outcomes = append(pr.Outcomes, out)
				continue
			}
			if out.Passed != r.Passed {
				pr.Changed++
			}
			if out.Passed {
				pr.Passed++
				switch {
				case out.Confirmed == nil:
					pr.UntestedPasses++
				case *out.Confirmed:
					pr.ConfirmedPasses++
				default:
					pr.RefutedPasses++
				}
			}
			pr.Outcomes = append(pr.Outcomes, out)
		}
		rep.Policies = append(rep.Policies, pr)
	}
	return rep, nil
}

type retestResult struct{ passed, ambiguous bool }

// retestKeyOf is false for records that predate a part of the identity; they match nothing.
func retestKeyOf(r ScreenRecord) (string, bool) {
	if r.Run == "" || r.ControlSHA256 == "" || r.CandidateSHA256 == "" || len(r.Cases) == 0 || r.Protocol == "" {
		return "", false
	}
	cases := slices.Clone(r.Cases)
	slices.Sort(cases)
	return strings.Join([]string{r.Run, r.ControlSHA256, r.CandidateSHA256, fmt.Sprint(cases), r.Protocol}, "\x00"), true
}

// rejudge repeats the recorded decision with the recorded options and all samples.
func rejudge(vc *verify.Client, r ScreenRecord) (Aggregate, []verify.VerdictResult, error) {
	vres, err := vc.Verdict(r.Rows, r.Options)
	if err != nil {
		return Aggregate{}, nil, err
	}
	applyOrderBiasGuard(vres.Verdicts, longestSchedule(r.Rows), r.Options.FloorPct)
	restoreVetoes(r, vres.Verdicts)
	if isResidentRecord(r) {
		downgradeResidentEnvJitterToNoisy(r.Rows, vres.Verdicts)
	}
	agg := AggregateVerdictsWithMode(vres.Verdicts, r.CaseWeights, r.ObjectiveMode)
	if r.Rule == RuleGuardrail {
		g := evaluateGuardrail(r.Rows, vres.Verdicts, r.CaseWeights, r.ObjectiveMode, r.GuardrailPct, r.Options, r.Looks)
		agg.Guardrail = &g
	}
	return agg, vres.Verdicts, nil
}

// isResidentRecord reports whether a recorded screen ran under resident T2 (or already
// recorded a resident-only env-jitter/clock-drift downgrade in its verdicts).
func isResidentRecord(r ScreenRecord) bool {
	if r.ResidentT2 {
		return true
	}
	for _, v := range r.Verdicts {
		for _, reason := range v.Reasons {
			if strings.Contains(reason, "cross-slot SM clock drift") || (v.Verdict == "NOISY" && isResidentEnvJitterReason(reason)) {
				return true
			}
		}
	}
	return false
}

// restoreVetoes keeps a recorded CHECK_MEASUREMENT: the physics limits behind it are not part of the
// samples, and no policy may override it.
func restoreVetoes(r ScreenRecord, verdicts []verify.VerdictResult) {
	for i, v := range r.Verdicts {
		if v.Verdict == "CHECK_MEASUREMENT" && i < len(verdicts) {
			verdicts[i].Verdict = v.Verdict
		}
	}
}

func replayOne(vc *verify.Client, r ScreenRecord, pol ReplayPolicy) (ReplayOutcome, error) {
	out := ReplayOutcome{ID: r.ID, RecordedPassed: r.Passed}
	avail := make([]int, len(r.Rows))
	have := make([]int, len(r.Rows))
	cases := make([]int, len(r.Rows))
	longest := 0
	for i, row := range r.Rows {
		pairs, err := rowPairs(row)
		if err != nil {
			return out, err
		}
		avail[i] = len(pairs)
		longest = max(longest, len(pairs))
		cases[i], _ = caseIDOf(row["case"])
	}
	looks := slices.Clone(pol.Looks)
	if len(looks) == 0 {
		looks = []int{longest}
	}
	slices.Sort(looks)
	reveal := func(ids []int, pairs int) (int, error) {
		grew := 0
		for i := range have {
			if !slices.Contains(ids, cases[i]) {
				continue
			}
			if pairs > avail[i] {
				out.OutOfData = true
			}
			if n := min(pairs, avail[i]); n > have[i] {
				have[i] = n
				grew++
			}
		}
		if grew == 0 && pairs != looks[0] {
			return 0, errNoMoreSamples
		}
		return grew, nil
	}
	if _, err := reveal(cases, looks[0]); err != nil {
		return out, err
	}
	base := verify.VerdictOptions{SigmaMult: pol.SigmaMult, FloorPct: pol.FloorPct, MinPairs: minVerdictPairs, ExpectedFlushBytes: r.Options.ExpectedFlushBytes, AllowIdenticalCases: r.Options.AllowIdenticalCases}
	if base.FloorPct <= 0 {
		base.FloorPct = 0.5
	}
	if len(cases) > 1 {
		base.FWERComparisons = len(cases)
	}
	judge := func(opts verify.VerdictOptions) ([]map[string]any, []verify.VerdictResult, error) {
		rows := make([]map[string]any, len(r.Rows))
		for i, row := range r.Rows {
			rows[i] = truncateRow(row, have[i])
		}
		vres, err := vc.Verdict(rows, opts)
		if err != nil {
			return nil, nil, err
		}
		applyOrderBiasGuard(vres.Verdicts, longestSchedule(rows), opts.FloorPct)
		restoreVetoes(r, vres.Verdicts)
		if isResidentRecord(r) {
			downgradeResidentEnvJitterToNoisy(rows, vres.Verdicts)
		}
		return rows, vres.Verdicts, nil
	}
	if pol.Rule == RuleGuardrail {
		opts := guardrailOptions(base, len(looks))
		var last GuardrailReport
		_, err := guardrailLooks(looks, cases, func() (GuardrailReport, error) {
			rows, verdicts, err := judge(opts)
			if err == nil {
				last = evaluateGuardrail(rows, verdicts, r.CaseWeights, r.ObjectiveMode, pol.GuardrailPct, opts, len(looks))
			}
			return last, err
		}, func(ids []int, pairs int) error {
			_, err := reveal(ids, pairs)
			return err
		})
		if err != nil && !errors.Is(err, errNoMoreSamples) {
			return out, err
		}
		out.Passed, out.Reason = last.Passed, last.Reason
		return withPairs(out, have), nil
	}
	cumFWER := base.FWERComparisons
	for i, look := range looks {
		if i > 0 {
			grew, rerr := reveal(cases, look)
			if errors.Is(rerr, errNoMoreSamples) {
				break
			}
			if rerr != nil {
				return out, rerr
			}
			cumFWER = TopUpFWERComparisons(cumFWER, grew)
		}
		opts := base
		opts.FWERComparisons = cumFWER
		_, verdicts, err := judge(opts)
		if err != nil {
			return out, err
		}
		agg := AggregateVerdictsWithMode(verdicts, r.CaseWeights, r.ObjectiveMode)
		out.Passed, out.Reason = agg.Pass(), "worst verdict "+agg.WorstVerdict
		if out.Passed || agg.HasBad {
			break
		}
	}
	return withPairs(out, have), nil
}

var errNoMoreSamples = errors.New("no more recorded samples")

func withPairs(out ReplayOutcome, have []int) ReplayOutcome {
	out.CasePairs = 0
	for _, n := range have {
		out.CasePairs += n
	}
	return out
}

func longestSchedule(rows []map[string]any) []int {
	var longest []int
	for _, row := range rows {
		var sched []int
		switch raw := row["schedule"].(type) {
		case []int:
			sched = raw
		case []any:
			for _, v := range raw {
				f, _ := v.(float64)
				sched = append(sched, int(f))
			}
		}
		if len(sched) > len(longest) {
			longest = sched
		}
	}
	return longest
}

// truncateRow keeps the first n pairs and the protocol entries that belong to them.
func truncateRow(row map[string]any, n int) map[string]any {
	out := maps.Clone(row)
	for _, key := range []string{"pairs_us", "wall_pairs_us"} {
		switch p := row[key].(type) {
		case []any:
			out[key] = p[:min(n, len(p))]
		case [][]float64:
			out[key] = p[:min(n, len(p))]
		}
	}
	if sched := longestSchedule([]map[string]any{row}); len(sched) > 0 {
		out["schedule"] = sched[:min(2*n, len(sched))]
	}
	for _, key := range []string{"cold_protocols", "environment_protocols"} {
		sides, ok := row[key].(map[string]any)
		if !ok {
			continue
		}
		cut := make(map[string]any, len(sides))
		for side, v := range sides {
			switch list := v.(type) {
			case []any:
				v = list[:min(n, len(list))]
			case []map[string]any:
				v = list[:min(n, len(list))]
			}
			cut[side] = v
		}
		out[key] = cut
	}
	return out
}
