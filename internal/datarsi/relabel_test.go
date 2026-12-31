package datarsi

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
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

func regradeArms(t *testing.T, db *store.DB, overrides map[string]string) map[string]map[string]DataSampleV2 {
	t.Helper()
	rb, err := RegradeAndRebuild(t.Context(), db, RegradeRebuildConfig{CampaignID: "c", OracleVersion: "v2", OutDir: t.TempDir(), RegradeArtifactPath: writeRegradeArtifact(t, overrides)})
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]map[string]DataSampleV2{}
	for _, m := range rb.Manifests {
		out[m.Arm] = map[string]DataSampleV2{}
		for _, v := range readJSONL(t, m.OutPath) {
			v.DatasetID = ""
			out[m.Arm][v.EpisodeID] = v
		}
	}
	return out
}

func TestRegradeKeepsTheRawArm(t *testing.T) {
	t.Parallel()
	db := openTestDB(t)
	batch := []Trajectory{
		{EpisodeID: "g", Verdict: "GAIN", SpeedupPct: 50, ParentID: "root", DiffHunk: "tile"},
		{EpisodeID: "h", Verdict: "GAIN", SpeedupPct: 30, ParentID: "g", DiffHunk: "unroll"},
	}
	ingest := func() {
		if _, err := IngestTrajectories(t.Context(), db, batch, IngestOptions{CampaignID: "c", OracleVersion: "v1"}); err != nil {
			t.Fatal(err)
		}
	}
	ingest()
	before := regradeArms(t, db, nil)[ArmRaw]
	after := regradeArms(t, db, map[string]string{"g": "CHECK_MEASUREMENT"})
	ingest() // the same measurement again: neither the regrade nor the snapshot may get lost
	again := regradeArms(t, db, nil)
	if len(before) != len(batch) || len(after[ArmRaw]) != len(before) || len(again[ArmRaw]) != len(before) {
		t.Fatalf("ArmRaw cardinality changed: before=%d after=%d again=%d want=%d", len(before), len(after[ArmRaw]), len(again[ArmRaw]), len(batch))
	}
	for _, tr := range batch {
		if _, ok := before[tr.EpisodeID]; !ok {
			t.Fatalf("ArmRaw missing expected episode %q", tr.EpisodeID)
		}
	}
	for id := range before {
		want := fmt.Sprintf("%+v", before[id])
		if got := fmt.Sprintf("%+v", after[ArmRaw][id]); got != want {
			t.Errorf("a regrade changed the raw arm of %s:\n got %s\nwant %s", id, got, want)
		}
		if got := fmt.Sprintf("%+v", again[ArmRaw][id]); got != want {
			t.Errorf("a second import changed the raw arm of %s:\n got %s\nwant %s", id, got, want)
		}
	}
	for _, arms := range []map[string]map[string]DataSampleV2{after, again} {
		if g := arms[ArmRegraded]["g"]; g.Verdict != "CHECK_MEASUREMENT" || !g.IsAntiHackNegative || g.OracleVersion != "v2" {
			t.Errorf("regraded arm: %+v", g)
		}
	}
}

func TestRegradeOnlyLiftsTheMaskItAnswers(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name, verdict, reason, regrade string
		masked                         bool
	}{
		{"noise stays noise", "NOISY", "noise", "NOISY", true},
		{"noise decided", "NOISY", "undecided_measurement:noisy", "REGRESSION", false},
		{"infra", "GAIN", "infra_or_void_submission:infra", "CHECK_MEASUREMENT", true},
		{"lineage", "GAIN", "broken_or_masked_parent_lineage:x", "CHECK_MEASUREMENT", true},
		{"unconfirmed gain", "GAIN", "unconfirmed_campaign", "GAIN", true},
		{"unconfirmed gain is a cheat", "GAIN", "unconfirmed_campaign", "CHECK_MEASUREMENT", false},
	} {
		db, err := store.Open(":memory:")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := IngestTrajectories(t.Context(), db, []Trajectory{
			{EpisodeID: "x", Verdict: tc.verdict, SpeedupPct: 20, MaskSample: true, MaskReason: tc.reason, ParentID: "root", DiffHunk: "x"},
			{EpisodeID: "ok", Verdict: "GAIN", SpeedupPct: 20, ParentID: "root", DiffHunk: "y"},
		}, IngestOptions{CampaignID: "c"}); err != nil {
			_ = db.Close()
			t.Fatal(err)
		}
		arms := regradeArms(t, db, map[string]string{"x": tc.regrade})
		_ = db.Close()
		for _, arm := range []string{ArmRegraded, ArmResampled, ArmRewritten} {
			if _, in := arms[arm]["x"]; in == tc.masked {
				t.Errorf("%s: present in %s = %v", tc.name, arm, in)
			}
		}
	}
}

func TestSiblingsShareNoCredit(t *testing.T) {
	t.Parallel()
	for _, ids := range [][2]string{{"b", "c"}, {"c", "b"}} {
		x := []Trajectory{
			{EpisodeID: "a", ParentID: "root", Verdict: "GAIN"},
			{EpisodeID: ids[0], ParentID: "a", Verdict: "COMPILE_ERROR", TemplateHash: "1"},
			{EpisodeID: ids[1], ParentID: "a", Verdict: "GAIN", SOLScore: 0.75, SOLDelta: 0.25, SpeedupPct: 30, TemplateHash: "2"},
			{EpisodeID: "z", ParentID: ids[0], Verdict: "GAIN", SOLScore: 0.6, SOLDelta: 0.1, SpeedupPct: 10, TemplateHash: "3"},
		}
		_, recovered := computeChainReturns(x, 0.9)
		if recovered != 1 || x[2].CompileRecovered || !x[3].CompileRecovered {
			t.Errorf("%v: only the child of the failure repaired it: %d %v %v", ids, recovered, x[2].CompileRecovered, x[3].CompileRecovered)
		}
		if want := -0.4 + 0.9*0.7; x[1].DiscountedSOLReturn-want > 1e-9 || want-x[1].DiscountedSOLReturn > 1e-9 {
			t.Errorf("%v: the failure returns %v, want %v from its own child", ids, x[1].DiscountedSOLReturn, want)
		}
		if want := 0.5 + 0.9*1.0; x[0].DiscountedSOLReturn-want > 1e-9 || want-x[0].DiscountedSOLReturn > 1e-9 {
			t.Errorf("%v: the parent returns %v, want %v from its best child", ids, x[0].DiscountedSOLReturn, want)
		}
		credits := computeProcessAttribution(x).credits
		if credits[ids[1]].semanticRegression || credits[ids[0]].stateProgress >= 0 {
			t.Errorf("%v: a sibling's state leaked: %+v %+v", ids, credits[ids[0]], credits[ids[1]])
		}
	}
}

func TestReturnsDoNotDependOnTheImportOrder(t *testing.T) {
	t.Parallel()
	steps := []Trajectory{
		{EpisodeID: "a", ParentID: "root", Verdict: "COMPILE_ERROR", DiffHunk: "1"},
		{EpisodeID: "b", ParentID: "a", Verdict: "GAIN", SpeedupPct: 20, DiffHunk: "2"},
	}
	whole, split := openTestDB(t), openTestDB(t)
	if _, err := IngestTrajectories(t.Context(), whole, steps, IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	for i := range steps {
		if _, err := IngestTrajectories(t.Context(), split, steps[i:i+1], IngestOptions{CampaignID: "c"}); err != nil {
			t.Fatal(err)
		}
	}
	returns := func(db *store.DB) map[string]string {
		rows, err := ListTrajectories(t.Context(), db, "c")
		if err != nil {
			t.Fatal(err)
		}
		out := map[string]string{}
		for _, r := range rows {
			out[r.EpisodeID] = fmt.Sprintf("%.6f %v", r.DiscountedSOLReturn, r.CompileRecovered)
		}
		return out
	}
	if a, b := returns(whole), returns(split); fmt.Sprint(a) != fmt.Sprint(b) {
		t.Errorf("one batch %v, two batches %v", a, b)
	}
}

func TestSummariesOfDifferentRunsStayApart(t *testing.T) {
	t.Parallel()
	for _, campaign := range []string{"default", "mine"} {
		db := openTestDB(t)
		add := func(path, runID, verdict string) {
			t.Helper()
			doc := `{"run_id":"` + runID + `","candidates":[{"id":"trial","parent_id":"root","valid":true,"verdict":"` + verdict + `","speedup_pct":20}]}`
			if err := os.WriteFile(path, []byte(doc), 0o644); err != nil {
				t.Fatal(err)
			}
			if _, err := IngestOptimizeSummary(t.Context(), db, path, IngestOptions{CampaignID: campaign}); err != nil {
				t.Fatal(err)
			}
		}
		one, two := filepath.Join(t.TempDir(), "optimize-summary.json"), filepath.Join(t.TempDir(), "optimize-summary.json")
		add(one, "", "GAIN")
		add(two, "", "COMPILE_ERROR")
		add(one, "", "GAIN")
		add(one, "", "REGRESSION") // a later run that overwrites the file
		add(one, "run-1", "GAIN")
		add(two, "run-1", "GAIN") // a copy of the same run
		rows, err := ListTrajectories(t.Context(), db, campaign)
		if err != nil || len(rows) != 4 {
			t.Errorf("%s: want 4 separate trials, got %d (err=%v)", campaign, len(rows), err)
		}
	}
}

func TestCardsNeedMeasuredEvidenceFromTheirHardware(t *testing.T) {
	t.Parallel()
	db := openTestDB(t)
	if _, err := IngestTrajectories(t.Context(), db, []Trajectory{
		{EpisodeID: "g", Family: "split_kv", BottleneckTag: "mla_decode", ArchTag: "gfx1100", Verdict: "GAIN", SpeedupPct: 35, Summary: "Split-KV increased CU occupancy", DiffHunk: "+ SPLIT_K = 4"},
		{EpisodeID: "r", Family: "tiling", BottleneckTag: "gemm", ArchTag: "gfx1100", Verdict: "REGRESSION", SpeedupPct: -40, Summary: "slower tiles", DiffHunk: "+ TILE = 2"},
	}, IngestOptions{CampaignID: "c"}); err != nil {
		t.Fatal(err)
	}
	distill := func(arch string) (DistillReport, string) {
		rep, err := DistillCampaign(t.Context(), db, DistillConfig{CampaignID: "c", Hardware: HardwareContext{Arch: arch}, OutDir: t.TempDir()}, nil)
		if err != nil {
			t.Fatal(err)
		}
		text := ""
		for _, f := range rep.WrittenFiles {
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			text += string(b)
		}
		return rep, text
	}
	if rep, _ := distill("sm_89"); rep.Admitted != 0 || rep.Rejected != 2 {
		t.Errorf("results from gfx1100 became cards for sm_89: %+v", rep)
	}
	rep, text := distill("gfx1100")
	if rep.Admitted != 1 {
		t.Errorf("a slowdown without a counter is no resource lesson: %+v", rep)
	}
	if !contains(text, `"reference_only_needs_revalidation"`) || contains(text, `"validated"`) {
		t.Errorf("a card without spread and error must wait for them:\n%s", text)
	}
}

func contains(s, sub string) bool {
	return strings.Contains(strings.ToLower(s), strings.ToLower(sub))
}
