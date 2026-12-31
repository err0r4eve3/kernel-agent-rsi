package harness

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

// writeRegradeArtifact stores the new verdicts as a regrade artifact file and returns its path.
func writeRegradeArtifact(t *testing.T, newVerdicts map[string]string) string {
	t.Helper()
	b, err := json.Marshal(memory.RegradeArtifact{NewVerdicts: newVerdicts})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "regrade.json")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// A gain that the current oracle rejects must leave nothing behind, whether this cycle or an earlier one met it.
func TestFlywheelRegradesBeforeItLearns(t *testing.T) {
	for _, learnedBefore := range []bool{false, true} {
		ctx, db := t.Context(), openHarnessTestDB(t)
		if _, err := datarsi.IngestTrajectories(ctx, db, []datarsi.Trajectory{{
			EpisodeID: "g", ParentID: "root", Family: "tiling", ArchTag: "gfx1100", Verdict: "GAIN", SpeedupPct: 40, BeforeSlice: "slow", AfterSlice: "fast", DiffHunk: "+ tile",
			Evidence: datarsi.TrajectoryEvidence{Monotone: new(true)},
		}}, datarsi.IngestOptions{CampaignID: "c"}); err != nil {
			t.Fatal(err)
		}
		if learnedBefore {
			rep, err := datarsi.CurateOnline(ctx, db, datarsi.OnlineCurateConfig{CampaignID: "c"})
			if err != nil || rep.PairsAdded != 1 {
				t.Fatalf("setup: %+v err=%v", rep, err)
			}
		}
		rep, err := RunFlywheelCycle(ctx, db, FlywheelConfig{
			RunID: "fw", CampaignID: "c", StateDir: t.TempDir(), OutDir: filepath.Join(t.TempDir(), "out"),
			RegradeArtifactPath: writeRegradeArtifact(t, map[string]string{"g": "CHECK_MEASUREMENT"}),
		})
		if err != nil {
			t.Fatal(err)
		}
		pairs, err := db.QuerySlowFastPairs(ctx, "c", "", "", 10)
		if err != nil || len(pairs) != 0 || rep.CurateReport.PairsAdded != 0 {
			t.Errorf("learned before=%v: %d pairs left, err=%v", learnedBefore, len(pairs), err)
		}
		edges, err := db.QueryExperienceEdges(ctx, "c", "", "gain", 10)
		if err != nil || len(edges) != 0 {
			t.Errorf("learned before=%v: %d gain edges left, err=%v", learnedBefore, len(edges), err)
		}
		for _, scope := range []string{"c", "global"} {
			bullets, err := db.ListActivePlaybookBullets(ctx, scope, 20)
			if err != nil {
				t.Fatal(err)
			}
			for _, b := range bullets {
				if b.Section == "win" {
					t.Errorf("learned before=%v: %s keeps %q", learnedBefore, scope, b.Content)
				}
			}
		}
	}
}
