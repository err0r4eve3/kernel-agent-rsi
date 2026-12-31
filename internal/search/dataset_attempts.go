package search

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// datasetAttempts lists the attempts of other run roots and machines that q permits. inLedger holds the ID of
// every submission in the local ledger, also of those that q hides: the dataset has copies of them.
//
// It takes no dataset lock. A writer replaces each table as a whole, and an archive run would block the search.
func (s *CampaignService) datasetAttempts(onlyID string, q tools.AttemptQuery, inLedger map[string]bool) ([]attempt, error) {
	if q.Options.HoldoutTask != "" {
		return nil, nil // many dataset rows name their campaign as the operator, so nothing tells which to hold out
	}
	hidden := make(map[string]bool)
	for _, ids := range []map[string]bool{inLedger, q.Skip, q.Options.ExcludedIDs} {
		for id, on := range ids {
			if on {
				hidden[datarsi.PublicID(strings.TrimPrefix(strings.TrimPrefix(id, "ep:"), "exp:"))] = true
			}
		}
	}
	onlyID = datarsi.PublicID(onlyID)
	var out []attempt
	var errs []error
	for _, dir := range store.DatasetDirs(s.Root) {
		steps, err := datarsi.ReadCorpusSteps(dir, datarsi.VisibilityPublic)
		if err != nil {
			errs = append(errs, fmt.Errorf("dataset: %w", err))
			continue
		}
		type source struct{ run, sha string }
		sourceOf := func(st datarsi.CorpusStep) source { return source{st.RunID, cmp.Or(st.SourceSHA256, st.StepID)} }
		retests, veiled, shown := make(map[source]string), make(map[source]bool), make(map[source]datarsi.CorpusStep)
		var order []source
		for _, st := range steps {
			src := sourceOf(st)
			if isRetestVerdict(st.Verdict) {
				retests[src] = st.Verdict
			}
			veiled[src] = veiled[src] || hidden[st.StepID]
			if onlyID != "" && st.StepID != onlyID || !isDatasetAttempt(st) {
				continue
			}
			if arch := q.Options.Arch; arch != "" && !verify.SameArch(st.ArchTag, arch) {
				continue
			}
			if _, ok := shown[src]; !ok {
				order = append(order, src)
			}
			shown[src] = st // the last test of a source says most
		}
		for _, st := range steps {
			hidden[st.StepID] = true // the next dataset may hold a copy
		}
		for _, src := range order {
			if !veiled[src] {
				out = append(out, datasetAttempt(dir, shown[src], retests[src]))
			}
		}
	}
	return out, errors.Join(errs...)
}

// isDatasetAttempt reports whether an agent made the step to test an idea and the step got a judgement.
func isDatasetAttempt(st datarsi.CorpusStep) bool {
	if st.Visibility != datarsi.VisibilityPublic || st.OriginRegime != datarsi.OriginAutonomousAgent || st.State != store.SubmissionDone ||
		st.Purpose != "quick" && st.Purpose != "score" || st.Hypothesis == "" && st.Family == "" {
		return false
	}
	switch st.Verdict {
	case "", "DONE", "VOID", "INFRA", "INFRA_ERROR", "NOISY", "INCONCLUSIVE":
		return false
	}
	return true
}

func datasetAttempt(dir string, st datarsi.CorpusStep, retest string) attempt {
	facts := make(map[string]any)
	for name, v := range map[string]float64{"objective_speedup": st.SpeedupVsBase, "gain_vs_baseline_pct": st.GainVsBasePct,
		"gain_vs_parent_pct": st.GainVsParentPct} {
		if v != 0 {
			facts[name] = v
		}
	}
	for name, v := range map[string]*int{"n_regs": st.NRegs, "n_spills": st.NSpills, "shared_bytes": st.SharedBytes} {
		if v != nil {
			facts[name] = *v
		}
	}
	result, _ := json.Marshal(facts) // finite numbers from JSON always encode
	return attempt{
		Submission: store.Submission{ID: st.StepID, CampaignID: st.RunID, ParentID: st.ParentStepID, Purpose: st.Purpose, Family: st.Family,
			Hypothesis: st.Hypothesis, SourceSHA256: st.SourceSHA256, SourceExt: st.SourceExt, CreatedAt: st.CreatedAt},
		arch: st.ArchTag, task: st.OperatorID, view: SubmissionView{Result: result, Failure: st.Failure},
		verdict: st.Verdict, diagnostic: strings.ReplaceAll(st.FailClass, "_", " "), retest: retest,
		datasetDir: dir, blob: st.BlobRelPath, diff: st.DiffHunk,
	}
}

// datasetMachine gives the public name of the machine that measured the run, or "".
func datasetMachine(dir, runID string) (string, error) {
	runs, err := datarsi.ReadCorpusRuns(dir, datarsi.VisibilityPublic)
	if err != nil {
		return "", fmt.Errorf("dataset: %w", err)
	}
	for _, r := range runs {
		if r.RunID == runID {
			return r.MachineID, nil
		}
	}
	return "", nil
}
