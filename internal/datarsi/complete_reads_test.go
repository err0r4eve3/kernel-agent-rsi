package datarsi

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func TestClipLeavesOutASecretThatTheLimitSplits(t *testing.T) {
	t.Parallel()
	key := "sk-" + "abcdefghijklmnopqrstuvwxyz012345"
	if got := clipUnredacted(strings.Repeat("x", 90)+" "+key+" tail", 100); strings.Contains(got, "sk-") || len(got) != 91 {
		t.Fatalf("a part of the secret is left: %q", got)
	}
	if got := clipUnredacted(key+strings.Repeat(" x", 90), 100); !strings.HasPrefix(got, key) || len(got) != 100 {
		t.Fatalf("a whole secret must stay for the redaction: %q", got)
	}
}

// The hints of the rewritten arm come from two tables. A table that cannot be read must stop the export.
func TestRewrittenArmFailsWhenItsHintsCannotBeRead(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	for _, table := range []string{"slow_fast_pairs", "experience_edges"} {
		db := openTestDB(t)
		opts := ExportArmOptions{CampaignID: "c", Arm: ArmRewritten, OutPath: filepath.Join(t.TempDir(), "d.jsonl")}
		if _, err := IngestTrajectories(ctx, db, []Trajectory{{CampaignID: "c", EpisodeID: "e", ChainID: "k", Verdict: "GAIN", SpeedupPct: 20}}, IngestOptions{}); err != nil {
			t.Fatal(err)
		}
		if _, err := ExportDatasetArm(ctx, db, opts); err != nil {
			t.Fatal(err)
		}
		if _, err := db.Raw().Exec(`ALTER TABLE ` + table + ` RENAME COLUMN sol_delta TO damaged`); err != nil {
			t.Fatal(err)
		}
		if _, err := ExportDatasetArm(ctx, db, opts); err == nil {
			t.Errorf("an unreadable %s gave a dataset without an error", table)
		}
	}
}
