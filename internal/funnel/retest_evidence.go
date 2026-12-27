package funnel

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Why a re-test stopped sampling.
const (
	stopFullPlan  = "full_plan"
	stopHugeGain  = "unanimous_huge_gain" // see unanimousHugeConfirmGain
	stopGuardrail = "guardrail_decided"
)

// RetestEvidence freezes what a passed re-test was decided on, so that a later reader can tell whether the raw
// samples in paired.json are still the ones that were judged, and can judge them again.
type RetestEvidence struct {
	PairedSHA256    string                `json:"paired_sha256"`
	ControlSHA256   string                `json:"control_sha256"`
	CandidateSHA256 string                `json:"candidate_sha256"`
	Mode            string                `json:"mode"`
	TimingMode      string                `json:"timing_mode"`
	PlannedPairs    int                   `json:"planned_pairs"`
	Pairs           map[int]int           `json:"pairs"` // measured pairs by case
	StopReason      string                `json:"stop_reason"`
	GainPct         float64               `json:"gain_pct"`
	Rule            string                `json:"rule,omitempty"`
	GuardrailPct    float64               `json:"guardrail_pct,omitempty"`
	Looks           int                   `json:"looks,omitempty"`
	Options         verify.VerdictOptions `json:"options"`
	ObjectiveMode   string                `json:"objective_mode,omitempty"`
	CaseWeights     map[int]float64       `json:"case_weights,omitempty"`
}

// RetestMismatch says that the raw samples do not support the frozen re-test.
type RetestMismatch struct{ Reason string }

func (e *RetestMismatch) Error() string { return e.Reason }

func mismatch(format string, args ...any) error {
	return &RetestMismatch{Reason: fmt.Sprintf(format, args...)}
}

// minRetestPairs is the first look of a two-stage re-test; no early stop has fewer pairs.
func minRetestPairs(planned int) int { return max(4, planned/2) }

// freezeRetest describes the finished T2 stage whose samples are in paired.
func (s *screenRun) freezeRetest(paired []byte) *RetestEvidence {
	cfg, rep := &s.cfg, &s.rep
	sum := sha256.Sum256(paired)
	ev := &RetestEvidence{
		PairedSHA256: hex.EncodeToString(sum[:]), Mode: cfg.Mode, TimingMode: cfg.TimingMode,
		PlannedPairs: max(cfg.PairedProcs, s.confirmFullProcs), Pairs: make(map[int]int, len(s.paired)), StopReason: stopFullPlan,
		Rule: cfg.PromotionRule, Options: s.usedOpts, ObjectiveMode: cfg.ObjectiveMode, CaseWeights: cfg.CaseWeights,
	}
	for _, p := range s.paired {
		ev.ControlSHA256, ev.CandidateSHA256 = p.pre[0].SourceSHA256, p.pre[1].SourceSHA256
		n := min(len(p.runs[0]), len(p.runs[1]))
		ev.Pairs[p.caseID] = n
		if n < ev.PlannedPairs {
			ev.StopReason = stopHugeGain
		}
	}
	if rep.Aggregate != nil {
		ev.GainPct = rep.Aggregate.GainPct
		if g := rep.Aggregate.Guardrail; g != nil {
			ev.GuardrailPct, ev.Looks = g.GuardPct, g.Looks
			if ev.StopReason != stopFullPlan {
				ev.StopReason = stopGuardrail
			}
		}
	}
	return ev
}

// Verify checks paired.json against the frozen evidence and repeats the decision on its samples. It returns the
// smallest number of pairs of any case. A *RetestMismatch refutes the evidence; another error means that the
// check itself could not run.
func (e *RetestEvidence) Verify(vc *verify.Client, paired []byte) (int, error) {
	if vc == nil {
		return 0, errors.New("no verifier to repeat the re-test decision")
	}
	if sum := sha256.Sum256(paired); hex.EncodeToString(sum[:]) != e.PairedSHA256 {
		return 0, mismatch("paired.json changed after the re-test was judged")
	}
	var doc struct {
		Rows     []map[string]any       `json:"rows"`
		Verdicts []verify.VerdictResult `json:"verdicts"`
	}
	if err := json.Unmarshal(paired, &doc); err != nil {
		return 0, mismatch("paired.json is unreadable: %v", err)
	}
	if len(doc.Rows) == 0 || len(doc.Rows) != len(e.Pairs) || e.ControlSHA256 == "" || e.CandidateSHA256 == "" {
		return 0, mismatch("paired.json has %d cases and the re-test measured %d", len(doc.Rows), len(e.Pairs))
	}
	least := math.MaxInt
	seen := make(map[int]bool, len(doc.Rows))
	for _, row := range doc.Rows {
		id, ok := caseIDOf(row["case"])
		if !ok || seen[id] {
			return 0, mismatch("paired.json case %v is invalid or repeated", row["case"])
		}
		seen[id] = true
		if row["correct"] != true {
			return 0, mismatch("case %d is not marked correct", id)
		}
		for key, want := range map[string]string{
			"control_source_sha256": e.ControlSHA256, "candidate_source_sha256": e.CandidateSHA256,
			"mode": e.Mode, "timing_mode": e.TimingMode,
		} {
			if got, _ := row[key].(string); got != want {
				return 0, mismatch("case %d has %s %q, not %q", id, key, got, want)
			}
		}
		pairs, err := rowPairs(row)
		if err != nil {
			return 0, mismatch("case %d: %v", id, err)
		}
		if want, ok := e.Pairs[id]; !ok || len(pairs) != want {
			return 0, mismatch("case %d has %d pairs, not the %d that were judged", id, len(pairs), want)
		}
		least = min(least, len(pairs))
	}
	if least < minRetestPairs(e.PlannedPairs) {
		return 0, mismatch("%d pairs are too few for a plan of %d", least, e.PlannedPairs)
	}
	agg, verdicts, err := rejudge(vc, ScreenRecord{
		Rule: e.Rule, GuardrailPct: e.GuardrailPct, Looks: e.Looks, Options: e.Options,
		ObjectiveMode: e.ObjectiveMode, CaseWeights: e.CaseWeights, Rows: doc.Rows, Verdicts: doc.Verdicts,
	})
	if err != nil {
		return 0, fmt.Errorf("repeat the re-test decision: %w", err)
	}
	if !agg.Pass() {
		why := ""
		for _, v := range verdicts {
			if v.Verdict == agg.WorstVerdict && len(v.Reasons) > 0 {
				why = ": " + v.Reasons[0]
				break
			}
		}
		return 0, mismatch("the samples do not pass when judged again: worst verdict %s%s", agg.WorstVerdict, why)
	}
	if math.Abs(agg.GainPct-e.GainPct) > 0.01 {
		return 0, mismatch("the samples give %.2f%%, not the recorded %.2f%%", agg.GainPct, e.GainPct)
	}
	// The strict rule may stop before the full plan only on a gain that is huge in every case.
	if least < e.PlannedPairs && e.Rule != RuleGuardrail && !unanimousHugeConfirmGain(verdicts, agg) {
		return 0, mismatch("%d of %d planned pairs without the gain that allows an early stop", least, e.PlannedPairs)
	}
	return least, nil
}
