package datarsi

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// measurementKind says what one kind of measurement row is about.
type measurementKind struct {
	run    string                                         // the kind of a run that holds such rows
	passed func(m CorpusMeasurement) (passed, known bool) // whether the row passed a correctness check; nil when its source records none
}

// measurementKinds is closed. The writer labels a run by the rows that it holds and takes a pass only from here, so the
// reader of a new file format can neither mislabel its runs nor claim a check that the source does not record.
var measurementKinds = map[string]measurementKind{
	"abba_case":          {RecordKindABBAJudge, recordedCheck},
	"abba_row_array":     {RecordKindABBAJudge, nil},
	"timing_bias":        {RecordKindTimingControl, nil},
	"rank_reversal":      {RecordKindTimingControl, nil},
	"preload_ramp":       {RecordKindTimingControl, nil},
	"tracelens_amdahl":   {RecordKindProfilerBench, nil},
	"probe_event":        {RecordKindHardwareEvidence, recordedCheck},
	"hw_evidence":        {RecordKindHardwareEvidence, nil},
	"kb_evidence":        {RecordKindHardwareEvidence, nil},
	"memory_episode":     {RecordKindHardwareEvidence, episodeCheck},
	"experiment_log_row": {RecordKindExperimentLog, nil},
	"workload_case":      {RecordKindWorkloadSuite, nil},
}

// recordedCheck takes the result that the source file states for the row.
func recordedCheck(m CorpusMeasurement) (passed, known bool) {
	return m.Passed != nil && *m.Passed, m.Passed != nil
}

// episodeCheck reads the verdict of the experiment that an episode is about.
func episodeCheck(m CorpusMeasurement) (passed, known bool) {
	verdict := asString(m.Metrics["verdict"])
	switch verify.OutcomeOf(verdict, "") {
	case verify.OutcomeFaster, verify.OutcomeSlower, verify.OutcomeMixed, verify.OutcomeUndecided, verify.OutcomeUntimed:
		return true, true
	}
	return false, verify.IsBrokenSource(verdict, "")
}

// settleMeasurements gives each run the kind of its rows and each row the pass that its kind allows. Rows that an older
// version wrote go through it too. It reports a row that no kind or no run explains.
func (c *corpusCollector) settleMeasurements() {
	labelled := make(map[string]string)
	for _, id := range slices.Sorted(maps.Keys(c.meas)) {
		m := c.meas[id]
		kind, known := measurementKinds[m.Kind]
		b := c.runs[m.RunID]
		switch before := labelled[m.RunID]; {
		case !known:
			c.unparsed = append(c.unparsed, fmt.Sprintf("%s: measurementKinds has no kind %q", id, m.Kind))
			continue
		case b == nil:
			c.unparsed = append(c.unparsed, fmt.Sprintf("%s: the dataset has no run %q", id, m.RunID))
			continue
		case before != "" && before != kind.run:
			c.unparsed = append(c.unparsed, fmt.Sprintf("%s: run %q holds rows of a %s and of a %s", id, m.RunID, before, kind.run))
			continue
		}
		labelled[m.RunID], b.run.RecordKind = kind.run, kind.run
		m.Passed = kind.passOf(m)
		c.meas[id] = m
	}
}

// passOf returns the result of the correctness check that the row records, and nil when it records none.
func (k measurementKind) passOf(m CorpusMeasurement) *bool {
	if k.passed == nil {
		return nil
	}
	passed, known := k.passed(m)
	if !known {
		return nil
	}
	return &passed
}

// checkContract reports the first row that the writer of this version would have changed. Such a row comes from an older
// version or from a hand edit, and the next harvest repairs it.
func checkContract(runs []CorpusRun, steps []CorpusStep, meas []CorpusMeasurement) error {
	const repair = "; run `kernel-agent-rsi rsi harvest` on this dataset"
	kindOf := make(map[string]string, len(runs))
	for _, r := range runs {
		kindOf[r.RunID] = r.RecordKind
	}
	for _, m := range meas {
		kind, known := measurementKinds[m.Kind]
		if !known {
			return fmt.Errorf("measurement %q has the unknown kind %q"+repair, m.MeasID, m.Kind)
		}
		if got := kindOf[m.RunID]; got != kind.run {
			return fmt.Errorf("run %q of kind %q holds the %s row %q, which belongs to a %s"+repair, m.RunID, got, m.Kind, m.MeasID, kind.run)
		}
		if want := kind.passOf(m); (want == nil) != (m.Passed == nil) || want != nil && *want != *m.Passed {
			return fmt.Errorf("measurement %q states a pass that a %s row does not record"+repair, m.MeasID, m.Kind)
		}
	}
	for _, st := range steps {
		if hasSpeedOfNothing(st) {
			return fmt.Errorf("step %q with the verdict %s has a speed"+repair, st.StepID, st.Verdict)
		}
	}
	return nil
}

// InvalidRunsFile lists, relative to the workspace, the experiments whose setup made their results worthless.
const InvalidRunsFile = "docs/dataset-invalid-runs.json"

// readInvalidRuns returns the reason for each public run ID in InvalidRunsFile, and nil for a workspace without the file.
func readInvalidRuns(wsRoot string) (map[string]string, error) {
	raw, err := os.ReadFile(filepath.Join(wsRoot, filepath.FromSlash(InvalidRunsFile)))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var list []struct {
		RunID    string `json:"run_id"`
		Reason   string `json:"reason"`
		Evidence string `json:"evidence"`
	}
	if err := json.Unmarshal(raw, &list); err != nil {
		return nil, fmt.Errorf("%s: %w", InvalidRunsFile, err)
	}
	out := make(map[string]string, len(list))
	for _, e := range list {
		if e.RunID == "" || e.Reason == "" || e.Evidence == "" {
			return nil, fmt.Errorf("%s: the entry %+v needs a run_id, a reason and evidence", InvalidRunsFile, e)
		}
		out[PublicID(e.RunID)] = e.Reason
	}
	return out, nil
}

// markInvalidRuns puts the reason on the runs that the workspace lists and returns the listed runs that the dataset does
// not hold. Without a list, which is normal for the project of another operator, each run keeps its mark.
func (c *corpusCollector) markInvalidRuns() (unmatched []string, err error) {
	reasons, err := readInvalidRuns(c.wsRoot)
	if err != nil || reasons == nil {
		return nil, err
	}
	for id, b := range c.runs {
		b.run.Invalid = reasons[id]
	}
	for _, id := range slices.Sorted(maps.Keys(reasons)) {
		if c.runs[id] == nil {
			unmatched = append(unmatched, id)
		}
	}
	return unmatched, nil
}

// fileRunID names a run after the path of its file, for a file that holds no ID of its own.
func (c *corpusCollector) fileRunID(name, originPath string) string {
	id := name + "-" + sha256HexBytes([]byte(originPath))[:8]
	c.namedByPath[PublicID(id)] = true
	return id
}

// joinCopies drops a new run whose rows the dataset already holds under another ID, and notes its file as a second
// source. fileRunID gives a moved or copied file a new ID, which would count the same experiment again.
func (c *corpusCollector) joinCopies() {
	isNew := func(id string) bool { return c.namedByPath[strings.TrimSuffix(id, "-private")] && !c.preloaded[id] }
	ids := slices.Sorted(maps.Keys(c.runs))
	if !slices.ContainsFunc(ids, isNew) {
		return
	}
	rows := make(map[string][]string)
	for _, id := range slices.Sorted(maps.Keys(c.meas)) {
		rows[c.meas[id].RunID] = append(rows[c.meas[id].RunID], id)
	}
	holder := make(map[string]string) // content of a run -> the run that keeps it
	for _, fresh := range []bool{false, true} {
		for _, id := range ids {
			b := c.runs[id]
			if isNew(id) != fresh || b.run.RecordKind == RecordKindCampaign || len(b.steps)+len(rows[id]) == 0 {
				continue
			}
			content := c.contentOf(b, rows[id])
			keep, held := holder[content]
			if !held {
				holder[content] = id
			}
			if !held || !fresh {
				continue // the public dataset may hold an experiment twice already
			}
			kept := &c.runs[keep].run
			for _, p := range b.run.ProvenanceSources {
				if !slices.Contains(kept.ProvenanceSources, p) {
					kept.ProvenanceSources = append(kept.ProvenanceSources, p)
				}
			}
			for _, m := range rows[id] {
				delete(c.meas, m)
			}
			delete(c.runs, id)
		}
	}
}

// contentOf identifies what a run measured: its steps and rows without the fields that follow from the path of its file.
// The visibility is a part of it, because a join publishes the path of the run that it drops.
func (c *corpusCollector) contentOf(b *runBundle, rowIDs []string) string {
	type row struct {
		Step *CorpusStep        `json:"step,omitempty"`
		Meas *CorpusMeasurement `json:"meas,omitempty"`
	}
	visibility := c.visibilityOf(b)
	content := []row{}
	for _, st := range b.steps {
		content = append(content, row{Step: &CorpusStep{
			Seq: st.Seq, Purpose: st.Purpose, Verdict: st.Verdict, SpeedupVsBase: st.SpeedupVsBase, GainVsBasePct: st.GainVsBasePct,
			BaselineGeomeanUs: st.BaselineGeomeanUs, CandidateGeomeanUs: st.CandidateGeomeanUs,
			PerCaseBaseUs: st.PerCaseBaseUs, PerCaseCandUs: st.PerCaseCandUs, WeightedSOL: st.WeightedSOL,
		}})
	}
	for _, id := range rowIDs {
		m := c.meas[id]
		if visibility != VisibilityPrivate {
			m.Protocol, m.Metrics = sanitizePublicText(m.Protocol), sanitizePublicMap(c.wsRoot, m.Metrics)
		}
		m.Schema, m.MeasID, m.RunID, m.Visibility, m.Invalid = "", "", "", "", ""
		m.ArchTag, m.MachineID, m.OperatorID, m.SourceFile = "", "", "", ""
		content = append(content, row{Meas: &m})
	}
	raw, err := json.Marshal(content)
	if err != nil { // a row that JSON cannot hold does not reach the tables either
		return b.run.RunID
	}
	return visibility + " " + b.run.RecordKind + " " + sha256HexBytes(raw)
}

// hasSpeedOfNothing is true for a step that gives a speed for a kernel that is wrong, refused, or measured with a broken
// protocol. The timing of such a kernel compares nothing, and a reader takes the number for a gain.
func hasSpeedOfNothing(st CorpusStep) bool {
	return verify.IsDisqualified(st.Verdict, "") && (st.SpeedupVsBase != 0 || st.GainVsBasePct != 0 || st.GainVsParentPct != 0)
}

func settleStep(st *CorpusStep) {
	if hasSpeedOfNothing(*st) {
		st.SpeedupVsBase, st.GainVsBasePct, st.GainVsParentPct = 0, 0, 0
	}
}
