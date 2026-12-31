package datarsi

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func readPublicTables(dir string) ([]CorpusRun, []CorpusStep, []CorpusMeasurement, error) {
	runs, rerr := ReadCorpusRuns(dir, VisibilityPublic)
	steps, serr := ReadCorpusSteps(dir, VisibilityPublic)
	meas, merr := ReadCorpusMeasurements(dir, VisibilityPublic)
	return runs, steps, meas, errors.Join(rerr, serr, merr)
}

// A harvested dataset that lies in a scanned folder or archive repeats experiments that have their own originals.
func TestHarvestDoesNotReadADatasetCopyAsAnExperiment(t *testing.T) {
	t.Parallel()
	ws := t.TempDir()
	record := `{"lesson":"stall","arch":["gfx1100"],"operators":"wanted_op","evidence":"x"}` + "\n"
	tables := map[string]string{
		"public/runs.jsonl":         `{"schema":"karsi-corpus/v1","run_id":"lost-run"}` + "\n",
		"public/steps.jsonl":        `{"schema":"karsi-corpus/v1","run_id":"lost-run","step_id":"lost-run-s1"}` + "\n",
		"public/measurements.jsonl": `{"schema":"karsi-corpus/v1","run_id":"lost-run","meas_id":"m1","kind":"abba"}` + "\n",
		"tables/tasks.jsonl":        `{"schema":"karsi-bench-suite/v1","task_id":"t1"}` + "\n",
		"tables/tasks.json":         `[{"schema":"karsi-bench-suite/v1","task_id":"t1"}]`,
	}
	packed := map[string]string{"host/lessons.jsonl": record}
	for name, text := range tables {
		packed["host/any_name/"+name] = text
		path := filepath.Join(ws, "scratch", "proof", name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeTarGzFixture(t, filepath.Join(ws, "scratch", "remote.tar.gz"), packed)

	out := filepath.Join(ws, "out")
	cat, err := HarvestCorpus(context.Background(), HarvestOptions{
		WorkspaceRoot: ws, DatasetDir: out, ScanRoots: []string{filepath.Join(ws, "scratch")},
	})
	if err != nil {
		t.Fatal(err)
	}
	runs, _, meas, err := readPublicTables(out)
	if err != nil {
		t.Fatal(err)
	}
	if len(runs) != 1 || !strings.Contains(runs[0].RunID, "lessons") || len(meas) != 1 {
		t.Errorf("want only the record next to the copies, got %d runs %+v and %d measurements", len(runs), runs, len(meas))
	}
	if len(cat.DatasetCopies) != 2*len(tables) {
		t.Errorf("want each skipped table named, got %v", cat.DatasetCopies)
	}
	if !slices.Equal(cat.RunsOnlyInCopies, []string{"lost-run"}) {
		t.Errorf("want the run that only a copy holds, got %v", cat.RunsOnlyInCopies)
	}
}

// The submissions tell whether a campaign is a control. The name of its file does not.
func TestOriginOfAnAAControlComesFromItsSubmissions(t *testing.T) {
	t.Parallel()
	for name, tc := range map[string]struct {
		hypotheses []string
		want       string
	}{
		"control":        {[]string{"A/A healthy: unused constant only", "a/a crash: unused constant only"}, OriginCalibrationControl},
		"agent_with_aa":  {[]string{"A/A check of the timer", "fuse the two loops"}, OriginAutonomousAgent},
		"agent_mentions": {[]string{"comment-only edit for identical-binary check, like an A/A run"}, OriginAutonomousAgent},
		"undeclared":     {[]string{""}, OriginAutonomousAgent},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			ctx, ws := context.Background(), t.TempDir()
			scan := filepath.Join(ws, "scan")
			db, err := store.Open(filepath.Join(scan, "campaigns.db"))
			if err != nil {
				t.Fatal(err)
			}
			defer db.Close()
			if err := db.CreateCampaign(ctx, store.Campaign{ID: "c1"}); err != nil {
				t.Fatal(err)
			}
			if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c1", ConfigJSON: "{}", BaselineSHA256: "b"}); err != nil {
				t.Fatal(err)
			}
			subs := []store.Submission{{ID: "confirm", Purpose: store.PurposeConfirm, QuotaExempt: true}}
			for i, h := range tc.hypotheses {
				subs = append(subs, store.Submission{ID: string(rune('a' + i)), Purpose: "score", Hypothesis: h})
			}
			for _, s := range subs {
				s.CampaignID, s.DedupKey, s.Attempt, s.SourceSHA256, s.SourceExt = "c1", s.ID, 1, s.ID, ".py"
				if _, _, err := db.ReserveSubmission(ctx, s); err != nil {
					t.Fatal(err)
				}
				if _, err := db.FinishSubmission(ctx, s.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{}`}); err != nil {
					t.Fatal(err)
				}
			}

			harvested, archived := filepath.Join(ws, "harvested"), filepath.Join(ws, "archived")
			if _, err := HarvestCorpus(ctx, HarvestOptions{WorkspaceRoot: ws, DatasetDir: harvested, ScanRoots: []string{scan}}); err != nil {
				t.Fatal(err)
			}
			if err := ArchiveCampaignToDataset(ctx, db, "c1", scan, archived, ""); err != nil {
				t.Fatal(err)
			}
			for _, dir := range []string{harvested, archived} {
				runs, steps, _, err := readPublicTables(dir)
				if err != nil {
					t.Fatal(err)
				}
				if len(runs) != 1 || runs[0].OriginRegime != tc.want {
					t.Errorf("%s: want one %s run, got %+v", filepath.Base(dir), tc.want, runs)
				}
				if len(steps) != len(subs) {
					t.Errorf("%s: want %d steps, got %d", filepath.Base(dir), len(subs), len(steps))
				}
				for _, st := range steps {
					if st.OriginRegime != tc.want {
						t.Errorf("%s: step %s is %s", filepath.Base(dir), st.StepID, st.OriginRegime)
					}
				}
			}
		})
	}
}
