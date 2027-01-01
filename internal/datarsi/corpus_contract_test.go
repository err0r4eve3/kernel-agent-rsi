package datarsi

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// corpusWorkspace is a workspace with experiment records under scratch/ and a dataset.
type corpusWorkspace struct {
	t  *testing.T
	ws string
}

func (w corpusWorkspace) write(rel, text string) {
	w.t.Helper()
	path := filepath.Join(w.ws, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		w.t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		w.t.Fatal(err)
	}
}

func (w corpusWorkspace) dataset() string { return filepath.Join(w.ws, "dataset") }

func (w corpusWorkspace) harvest() CorpusCatalog {
	w.t.Helper()
	cat, err := HarvestCorpus(context.Background(), HarvestOptions{
		WorkspaceRoot: w.ws, DatasetDir: w.dataset(), ScanRoots: []string{filepath.Join(w.ws, "scratch")},
	})
	if err != nil {
		w.t.Fatal(err)
	}
	return cat
}

func (w corpusWorkspace) tables() ([]CorpusRun, []CorpusStep, []CorpusMeasurement) {
	w.t.Helper()
	if err := VerifyCorpusIntegrity(w.dataset()); err != nil {
		w.t.Fatal(err)
	}
	runs, steps, meas, err := readPublicTables(w.dataset())
	if err != nil {
		w.t.Fatal(err)
	}
	return runs, steps, meas
}

// ledger writes a closed campaign with one score submission per result.
func (w corpusWorkspace) ledger(campaign string, results ...string) {
	w.t.Helper()
	w.ledgerIn(campaign, campaign, "", results...)
}

// ledgerIn is ledger for a folder of another name and a given start.
func (w corpusWorkspace) ledgerIn(folder, campaign, startedAt string, results ...string) {
	w.t.Helper()
	ctx := context.Background()
	db, err := store.Open(filepath.Join(w.ws, "scratch", folder, "campaigns.db"))
	if err != nil {
		w.t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: campaign}); err != nil {
		w.t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: campaign, ConfigJSON: "{}", BaselineSHA256: "b", StartedAt: startedAt}); err != nil {
		w.t.Fatal(err)
	}
	for i, result := range results {
		sha := folder + "-" + string(rune('a'+i))
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID: campaign, DedupKey: sha, Purpose: "score", SourceSHA256: sha, SourceExt: ".py",
		})
		if err != nil {
			w.t.Fatal(err)
		}
		done, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: result})
		if err != nil || !done {
			w.t.Fatalf("submission %s: finished=%v, %v", sub.ID, done, err)
		}
	}
}

// Of the rows that the dataset labelled timing_control, 294 of 308 runs were logs of other experiments, and 45 kernels
// with wrong results were marked as passed.
func TestEachRunAndPassSaysWhatItsSourceSays(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	w.write("scratch/log/stall.jsonl", `{"turn":1,"stalled":true}`+"\n")
	w.write("scratch/shapes/cases.jsonl", `{"definition":"rms_norm","workload":{"n":8}}`+"\n")
	w.write("scratch/timer/rows.jsonl", `{"op":"rms_norm","proto":"GT_HOT","cand_id":"a","samples_us":[5,null,7]}`+"\n")
	w.write("scratch/bench/abba_tokens.json", `[{"case":1,"speedup":1.5},{"case":2,"speedup":1.5}]`)
	w.write("scratch/bench/pair_abba.jsonl", `{"exp_id":"e1","base_us":4,"cand_us":2,"speedup":2,"correctness":{"passed":false}}`+"\n")
	w.write("scratch/prof/profile_op.json", `{"kernels":[{"name":"k"}]}`)
	w.write("scratch/kb/evidence.jsonl", `{"id":"k1","card_ids":["c"],"metric":"bw","arch":"gfx1100","operator":"rms_norm"}`+"\n")
	w.write("scratch/day0.json", `{"schema":"karsi-evidence/v1","episode_id":"day0","device":{"arch":"gfx1100"}}`)
	episodes := ""
	for id, verdict := range map[string]string{"fast": "GAIN", "wrong": "INCORRECT", "refused": "REJECTED_T1", "note": "OBSERVATION"} {
		episodes += `{"schema":"karsi-episode/v1","id":"` + id + `","kind":"experiment","family":"fusion","verdict":"` + verdict + `"}` + "\n"
	}
	w.write("scratch/mem/episodes.jsonl", episodes)
	yes, no := "passed", "failed"
	want := map[string]string{ // measurement kind, or episode -> kind of the run, and the check that the source records
		"experiment_log_row": RecordKindExperimentLog, "workload_case": RecordKindWorkloadSuite, "timing_bias": RecordKindTimingControl,
		"abba_row_array": RecordKindABBAJudge, "abba_case": RecordKindABBAJudge + " " + no, "tracelens_amdahl": RecordKindProfilerBench,
		"kb_evidence": RecordKindHardwareEvidence, "hw_evidence": RecordKindHardwareEvidence,
		"episode-fast": RecordKindHardwareEvidence + " " + yes, "episode-wrong": RecordKindHardwareEvidence + " " + no,
		"episode-refused": RecordKindHardwareEvidence, "episode-note": RecordKindHardwareEvidence,
	}
	for pass := 1; pass <= 2; pass++ {
		w.harvest()
		runs, steps, meas := w.tables()
		kinds := make(map[string]string)
		for _, r := range runs {
			kinds[r.RunID] = r.RecordKind
		}
		got := make(map[string]string)
		for _, m := range meas {
			key, value := m.Kind, kinds[m.RunID]
			if m.Kind == "memory_episode" {
				key = m.RunID
			}
			if m.Passed != nil && *m.Passed {
				value += " " + yes
			} else if m.Passed != nil {
				value += " " + no
			}
			got[key] = value
			if m.Kind == "timing_bias" && !slices.Equal(m.SamplesUs, []float64{5, 7}) {
				t.Errorf("a missing sample became a time: %v", m.SamplesUs)
			}
		}
		for key, value := range want {
			if got[key] != value {
				t.Errorf("harvest %d: %s is %q, want %q", pass, key, got[key], value)
			}
		}
		if len(got) != len(want) {
			t.Errorf("harvest %d: got %v", pass, got)
		}
		for _, st := range steps {
			if st.Accepted || st.Verdict != "ABBA_MEASURED" {
				t.Errorf("speeds alone made step %s %s, accepted=%v", st.StepID, st.Verdict, st.Accepted)
			}
		}
	}
}

// A new reader must add its kind to measurementKinds and its run to the dataset.
func TestARowWithoutAKindOrARunIsReported(t *testing.T) {
	t.Parallel()
	for name, m := range map[string]CorpusMeasurement{
		`no kind "guess"`:       {MeasID: "m", RunID: "r", Kind: "guess"},
		`no run "lost"`:         {MeasID: "m", RunID: "lost", Kind: "abba_case"},
		"rows of a abba_judge ": {MeasID: "m", RunID: "r", Kind: "timing_bias"},
	} {
		c := newCorpusCollector(t.TempDir(), t.TempDir())
		c.runs["r"] = &runBundle{run: CorpusRun{RunID: "r"}}
		c.meas["a"] = CorpusMeasurement{MeasID: "a", RunID: "r", Kind: "abba_case"}
		c.meas["m"] = m
		cat, err := c.finalizeAndWrite(nil)
		if err != nil {
			t.Fatal(err)
		}
		if len(cat.UnparsedErrors) != 1 || !strings.Contains(cat.UnparsedErrors[0], name) {
			t.Errorf("want one error with %q, got %q", name, cat.UnparsedErrors)
		}
	}
}

// 26 steps with wrong results or a broken timing carried a speedup, up to 114x.
func TestAFailedKernelHasNoSpeed(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	w.ledger("c1",
		`{"verdict":"FAIL_CHECK","geomean_speedup":114.1,"gain_vs_baseline_pct":99.1,"gain_vs_parent_pct":3}`,
		`{"verdict":"SUSPICIOUS_TOO_FAST","geomean_speedup":8.5}`,
		`{"verdict":"REGRESSION","geomean_speedup":0.9}`,
		`{"verdict":"GAIN","accepted":true,"geomean_speedup":2}`)
	w.harvest()
	_, steps, _ := w.tables()
	var speeds []float64
	for _, st := range steps {
		speeds = append(speeds, st.SpeedupVsBase)
		if st.SpeedupVsBase == 0 && (st.GainVsBasePct != 0 || st.GainVsParentPct != 0) {
			t.Errorf("step %s keeps a gain: %+v", st.StepID, st)
		}
	}
	if want := []float64{0, 0, 0.9, 2}; !slices.Equal(speeds, want) {
		t.Errorf("speeds %v, want %v", speeds, want)
	}
}

// A ledger row that does not decode lost its verdict without a word.
func TestAnUnreadableResultIsReported(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	w.ledger("c1", `{"verdict":"GAIN","errors":"one line"}`)
	if cat := w.harvest(); len(cat.UnparsedErrors) != 1 || !strings.Contains(cat.UnparsedErrors[0], "result of c1-s0001") {
		t.Errorf("unparsed errors %q", cat.UnparsedErrors)
	}
}

// The report of an operator names its champion in the conclusion and the result of each draft in its own row. A later
// file with the same campaign ID is from an attempt that was given up.
func TestAReportGivesEachDraftItsOwnResult(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	const head = `{"campaign_id":"op1","operator":"rms_norm","geomean_us":{"reference":10,`
	report := head + `"karsi_confirmed":0.1},"confirmation":"CONFIRMED","conclusion":"op1-s3 takes 99% less time","submissions":[
		{"id":"op1-s1","parent":"root","verdict":null,"speedup":null}, {"id":"op1-s2","verdict":"FAIL_CHECK","speedup":300},
		{"id":"op1-s3","verdict":null,"speedup":null}, {"id":"op1-s4","purpose":"quick","verdict":"PASS_FASTER","speedup":90}]}`
	// An older version wrote the rows of this dataset.
	w.write("dataset/public/measurements.jsonl", "")
	w.write("dataset/public/runs.jsonl", `{"run_id":"op1","record_kind":"campaign","state":"closed","verdict":"CONFIRMED","champion_id":"op1-s4","speedup_vs_base":100,"submission_count":4}`+"\n")
	old := ""
	for _, id := range []string{"1", "2", "3", "4"} {
		old += `{"step_id":"op1-s` + id + `","run_id":"op1","seq":` + id + `,"verdict":"CONFIRMED","accepted":true,"speedup_vs_base":100}` + "\n"
	}
	w.write("dataset/public/steps.jsonl", old)
	w.write("scratch/results/rms_norm/op_report.json", report)
	w.write("scratch/results/rms_norm_before_fix/op_report.json", head+`"karsi_confirmed":12},"confirmation":"MISSING",
		"submissions":[{"id":"op1-s1"},{"id":"op1-s2"},{"id":"op1-s3"},{"id":"op1-s4"}]}`)
	w.harvest()
	runs, steps, _ := w.tables()
	if len(runs) != 1 || runs[0].Verdict != "CONFIRMED" || runs[0].ChampionID != "op1-s3" || runs[0].SpeedupVsBase != 100 {
		t.Errorf("run %+v", runs)
	}
	type result struct {
		verdict, purpose string
		accepted         bool
		speedup          float64
	}
	want := []result{{"DONE", "score", false, 0}, {"FAIL_CHECK", "score", false, 0}, {"CONFIRMED", "score", true, 100}, {"PASS_FASTER", "quick", false, 90}}
	var got []result
	for _, st := range steps {
		got = append(got, result{st.Verdict, st.Purpose, st.Accepted, st.SpeedupVsBase})
	}
	if !slices.Equal(got, want) {
		t.Errorf("steps %+v, want %+v", got, want)
	}
}

// 200 of the 1,658 runs were a copy of another run, because the ID of a run comes from the path of its file.
func TestAMovedFileIsNoSecondExperiment(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	log := `{"turn":1,"ratio":1.5,"file":"/` + `Users/someone/a.py"}` + "\n"
	w.write("scratch/first/log.jsonl", log)
	w.write("scratch/first/other.jsonl", `{"turn":1,"ratio":2.5}`+"\n")
	w.harvest()
	before, _, _ := w.tables()
	if err := os.Rename(filepath.Join(w.ws, "scratch", "first"), filepath.Join(w.ws, "scratch", "moved")); err != nil {
		t.Fatal(err)
	}
	w.write("scratch/copy/log.jsonl", log)
	w.harvest()
	after, _, meas := w.tables()
	if len(before) != 2 || len(after) != 2 || len(meas) != 2 {
		t.Fatalf("2 experiments became %d, then %d with %d rows", len(before), len(after), len(meas))
	}
	for i, r := range after {
		if r.RunID != before[i].RunID {
			t.Errorf("run %s became %s", before[i].RunID, r.RunID)
		}
		if want := map[bool]int{true: 3, false: 2}[strings.Contains(r.RunID, "-log-")]; len(r.ProvenanceSources) != want {
			t.Errorf("%s: %d sources, want %d: %v", r.RunID, len(r.ProvenanceSources), want, r.ProvenanceSources)
		}
	}
}

// Five campaigns ran with the spec of another operator or with a wrong oracle. Their rows stay public with the reason,
// and nothing counts them.
func TestAnInvalidRunKeepsItsRowsAndLeavesEveryReader(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	w.ledger("bad", `{"verdict":"GAIN","geomean_speedup":9}`)
	w.ledger("good", `{"verdict":"GAIN","geomean_speedup":2}`)
	const list = `[{"run_id":"bad","reason":"ran with the spec of another operator","evidence":"its failures"},{"run_id":"gone","reason":"r","evidence":"e"}]`
	for _, tc := range []struct {
		name, list    string
		invalid, seen int
	}{
		{"without a list", "", 0, 2},
		{"listed", list, 1, 1},
		{"in a workspace without the list", "", 1, 1},
		{"no longer listed", "[]", 0, 2},
	} {
		w.write(InvalidRunsFile, tc.list)
		if tc.list == "" {
			if err := os.Remove(filepath.Join(w.ws, filepath.FromSlash(InvalidRunsFile))); err != nil {
				t.Fatal(err)
			}
		}
		cat := w.harvest()
		runs, steps, _ := w.tables()
		if cat.DedupedRuns != 2 || cat.TotalSteps != 2 || cat.InvalidRuns != tc.invalid || len(runs) != tc.seen || len(steps) != tc.seen {
			t.Errorf("%s: %d runs and %d steps, %d invalid; the readers return %d and %d", tc.name, cat.DedupedRuns, cat.TotalSteps, cat.InvalidRuns, len(runs), len(steps))
		}
		if tc.list == list && !slices.Equal(cat.InvalidRunsNotHeld, []string{"gone"}) {
			t.Errorf("listed runs that the dataset lacks: %v", cat.InvalidRunsNotHeld)
		}
	}
	w.write(InvalidRunsFile, `[{"run_id":"bad","reason":"a hunch"}]`)
	if _, err := HarvestCorpus(context.Background(), HarvestOptions{WorkspaceRoot: w.ws, DatasetDir: w.dataset(), ScanRoots: []string{w.ws}}); err == nil {
		t.Error("an entry without evidence was accepted")
	}
}

func TestTheListOfInvalidRunsIsReadable(t *testing.T) {
	t.Parallel()
	if reasons, err := readInvalidRuns(filepath.Join("..", "..")); err != nil || len(reasons) == 0 {
		t.Errorf("%d reasons, %v", len(reasons), err)
	}
}

// An older program read the rows, did not know the field that held the reason of a failure, and wrote them without it.
func TestAWriterRefusesAFieldThatItWouldDrop(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	w.ledger("c1", `{"verdict":"GAIN"}`)
	w.harvest()
	table := filepath.Join(w.dataset(), "public", "runs.jsonl")
	raw, err := os.ReadFile(table)
	if err != nil {
		t.Fatal(err)
	}
	newer := strings.Replace(string(raw), `"run_id"`, `"field_of_a_newer_version":1,"run_id"`, 1)
	w.write("dataset/public/runs.jsonl", newer)
	_, err = HarvestCorpus(context.Background(), HarvestOptions{WorkspaceRoot: w.ws, DatasetDir: w.dataset(), ScanRoots: []string{w.ws}})
	if err == nil || !strings.Contains(err.Error(), "field_of_a_newer_version") {
		t.Errorf("error %v", err)
	}
	if kept, err := os.ReadFile(table); err != nil || string(kept) != newer {
		t.Errorf("the table changed: %s %v", kept, err)
	}
	if _, err := ReadCorpusRuns(w.dataset(), VisibilityPublic); err != nil {
		t.Errorf("a reader needs no knowledge of the field: %v", err)
	}
}

// A dataset from an older version stays readable, but the integrity check names the row that the next harvest repairs.
func TestTheIntegrityCheckNamesARowThatBreaksTheContract(t *testing.T) {
	t.Parallel()
	pass := true
	runs := []CorpusRun{{RunID: "r", RecordKind: RecordKindTimingControl}, {RunID: "j", RecordKind: RecordKindABBAJudge}}
	for want, rows := range map[string]struct {
		step CorpusStep
		meas CorpusMeasurement
	}{
		"": {
			CorpusStep{StepID: "s", Verdict: "REGRESSION", SpeedupVsBase: 0.9},
			CorpusMeasurement{MeasID: "m", RunID: "j", Kind: "abba_case", Passed: &pass},
		},
		`unknown kind "guess"`:                {meas: CorpusMeasurement{MeasID: "m", RunID: "r", Kind: "guess"}},
		"belongs to a abba_judge":             {meas: CorpusMeasurement{MeasID: "m", RunID: "r", Kind: "abba_case"}},
		"a timing_bias row does not record":   {meas: CorpusMeasurement{MeasID: "m", RunID: "r", Kind: "timing_bias", Passed: &pass}},
		"with the verdict FAIL_CHECK has a s": {step: CorpusStep{StepID: "s", Verdict: "FAIL_CHECK", GainVsBasePct: 12}},
	} {
		if rows.meas.MeasID == "" {
			rows.meas = CorpusMeasurement{MeasID: "m", RunID: "r", Kind: "timing_bias"}
		}
		err := checkContract(runs, []CorpusStep{rows.step}, []CorpusMeasurement{rows.meas})
		if want == "" && err != nil || want != "" && (err == nil || !strings.Contains(err.Error(), want) || !strings.Contains(err.Error(), "rsi harvest")) {
			t.Errorf("want %q, got %v", want, err)
		}
	}
}

// A repeated round with the name of the first one replaced it, and its steps were gone from the dataset. Harvesting twice
// and then finishing the second round must leave both.
func TestTwoCampaignsOfOneNameKeepTheirSteps(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	gain := `{"verdict":"GAIN","accepted":true,"geomean_speedup":2}`
	w.ledgerIn("round1", "camp", "2026-12-28T01:00:00Z", gain)
	w.ledgerIn("round2", "camp", "2026-12-29T02:00:00.5Z", gain, gain)
	if err := os.CopyFS(filepath.Join(w.ws, "scratch", "round2-copy"), os.DirFS(filepath.Join(w.ws, "scratch", "round2"))); err != nil {
		t.Fatal(err)
	}
	finish := func() {
		dir := filepath.Join(w.ws, "scratch", "round2")
		db, err := store.Open(store.CampaignsDBPath(dir))
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		if err := ArchiveCampaignToDataset(context.Background(), db, "camp", dir, w.dataset(), ""); err != nil {
			t.Fatal(err)
		}
	}
	for i, write := range []func(){func() { w.harvest() }, func() { w.harvest() }, finish} {
		write()
		runs, steps, _ := w.tables()
		perRun := map[string]int{}
		for _, s := range steps {
			perRun[s.RunID]++
		}
		if len(runs) != 2 || perRun["camp"] != 1 || perRun["camp-20261229T020000"] != 2 {
			t.Errorf("write %d: %d runs, steps per run = %v", i+1, len(runs), perRun)
		}
	}
}

// A private copy of a public experiment would put its path among the sources of the public run.
func TestAPrivateCopyOfAPublicExperimentStaysApart(t *testing.T) {
	t.Parallel()
	w := corpusWorkspace{t, t.TempDir()}
	log := `{"turn":1,"ratio":1.5}` + "\n"
	w.write("scratch/open/log.jsonl", log)
	w.harvest()
	w.write("scratch/nda-private/log.jsonl", log)
	cat := w.harvest()
	runs, _, _ := w.tables()
	if cat.PublicRuns != 1 || cat.PrivateRuns != 1 || len(runs) != 1 {
		t.Fatalf("public=%d private=%d, want one of each", cat.PublicRuns, cat.PrivateRuns)
	}
	if got := strings.Join(runs[0].ProvenanceSources, " "); strings.Contains(got, "private") {
		t.Errorf("the public run names the private file: %s", got)
	}
}

// A report names its campaign only by the name, which two campaigns can share.
func TestAReportConfirmsOnlyTheCampaignThatHoldsItsChampion(t *testing.T) {
	t.Parallel()
	for name, tc := range map[string]struct {
		champion  string
		confirmed bool
	}{
		"its own":       {`"champion":"camp-s001","source_sha256":"round1-a"`, true},
		"of a namesake": {`"champion":"camp-s007","source_sha256":"round2-g"`, false},
		"not named":     {`"champion":""`, false},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			w := corpusWorkspace{t, t.TempDir()}
			w.ledgerIn("round1", "camp", "2026-12-28T01:00:00Z", `{"verdict":"GAIN","accepted":true,"geomean_speedup":2}`)
			w.write("scratch/round2/report.json", `{"campaign":"camp","state":"closed","conclusion":"done","champion":{"verdict":"CONFIRMED",`+
				tc.champion+`,"gain_vs_baseline_pct":80}}`)
			w.harvest()
			runs, steps, _ := w.tables()
			if len(runs) != 1 || len(steps) != 1 {
				t.Fatalf("%d runs, %d steps: %+v", len(runs), len(steps), runs)
			}
			if got := runs[0].Verdict == "CONFIRMED"; got != tc.confirmed {
				t.Errorf("confirmed = %v, want %v: %+v (step %s)", got, tc.confirmed, runs[0], steps[0].StepID)
			}
			if !tc.confirmed && (runs[0].SpeedupVsBase > 3 || runs[0].ChampionID == "camp-s007") {
				t.Errorf("the run took the result of its namesake: %+v", runs[0])
			}
		})
	}
}
