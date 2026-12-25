package datarsi

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestRSIConvergenceStates(t *testing.T) {
	for _, tc := range []struct {
		changes []float64
		tol     float64
		want    string
	}{
		{nil, 0, RSIStateNoHistory},
		{[]float64{0, 0, 0, 0, 0}, 0, RSIStateWarming}, // five quiet rounds prove nothing yet
		{[]float64{4, 0, 0, 0, 0, 0}, 0, RSIStateSettled},
		{[]float64{4, 4, 1, 0, 1, 0, 0, 1}, 0, RSIStateNarrowing},
		{[]float64{4, 0, 0, 0, 0, 0, 3}, 0, RSIStateActive}, // a late change reopens a settled layer
		{[]float64{3.92, 0, 0, 0, 0, 0.004, 0.004}, 0.01, RSIStateSettled},
	} {
		if _, _, got := rsiConvergence(tc.changes, tc.tol); got != tc.want {
			t.Errorf("%v: got %s want %s", tc.changes, got, tc.want)
		}
	}
}

// rsiLedger writes submissions, playbook edits, failure scans, a harness round and gate rounds through production code.
func rsiLedger(t *testing.T) string {
	t.Helper()
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "campaigns.db")
	db, err := store.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	must(db.EnsureCampaign(ctx, "c1", "c1"))
	must(db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c1", BaselineSHA256: "b"}))
	for i, res := range []string{
		`{"verdict":"GAIN","accepted":true,"geomean_speedup":2}`, `{"verdict":"GAIN","accepted":true,"geomean_speedup":3}`,
		`{"verdict":"REGRESSION"}`, `{"verdict":"REGRESSION"}`, `{"verdict":"REGRESSION"}`, `{"verdict":"REGRESSION"}`, `{"verdict":"REGRESSION"}`,
	} {
		id := "s" + string(rune('a'+i))
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{ID: id, CampaignID: "c1", DedupKey: id, Purpose: "score", SourceSHA256: id})
		must(err)
		_, _, err = db.ClaimNextSubmission(ctx, "c1", "w")
		must(err)
		_, err = db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: res})
		must(err)
		if i == 0 {
			must(db.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{
				{Action: "add", Scope: "c1", Section: "win", Content: "x"}, {Action: "add", Scope: "other", Section: "win", Content: "y"}}))
		}
	}
	fail := []Trajectory{{EpisodeID: "e1", CampaignID: "c1", Verdict: "COMPILE_ERROR", FailClass: "compile", TraceExcerpt: "error"}}
	for range 2 { // the second scan finds nothing new
		_, err := IngestTrajectories(ctx, db, fail, IngestOptions{CampaignID: "c1"})
		must(err)
	}
	clusters, err := ListFailureClusters(ctx, db, "c1", 1, false)
	must(err)
	if len(clusters) != 1 {
		t.Fatalf("clusters: %+v", clusters)
	}
	must(MarkClusterEscalated(ctx, db, clusters[0].ClusterID))
	must(db.SaveHarnessVersion(ctx, store.HarnessVersion{ID: "hv-1", SurfaceHash: "h", Adopted: true}))
	must(db.AppendRSIEvents(ctx, store.RSIEvent{Layer: store.RSILayerGate, Kind: "fail", SubjectID: "d1", Delta: 2}))
	must(db.AppendRSIEvents(ctx, store.RSIEvent{Layer: store.RSILayerGate, Kind: "apply", SubjectID: "d2", Delta: 1}))
	return path
}

func loadRSI(t *testing.T, path, filter string) (BoardSuite, RSIHistory) {
	t.Helper()
	suite, err := LoadBoardSuite(context.Background(), []string{path}, filter)
	if err != nil {
		t.Fatal(err)
	}
	h, err := LoadRSIHistory(context.Background(), []string{path}, filter, suite)
	if err != nil {
		t.Fatal(err)
	}
	return suite, h
}

func rsiCount(t *testing.T, l RSILayer, label string) float64 {
	t.Helper()
	for _, c := range l.Counts {
		if c.Label == label {
			return c.Value
		}
	}
	t.Fatalf("%s has no counter %q", l.Key, label)
	return 0
}

func TestRSIHistoryFoldsEveryLayer(t *testing.T) {
	path := rsiLedger(t)
	_, h := loadRSI(t, path, "c1")
	b := h.Board(h.Steps())
	cand, play, fail, harn, gate := b.Layers[0], b.Layers[1], b.Layers[2], b.Layers[3], b.Layers[4]
	if cand.Rounds != 7 || cand.State != RSIStateSettled || cand.Promotions != 2 {
		t.Errorf("candidates: %+v", cand)
	}
	if play.Rounds != 7 || play.State != RSIStateSettled || rsiCount(t, play, "active") != 1 { // scope "other" is filtered out
		t.Errorf("playbook: %+v", play)
	}
	if fail.Rounds != 2 || fail.Changes[0] != 1 || fail.Changes[1] != 0 || rsiCount(t, fail, "escalated") != 1 {
		t.Errorf("failures: %+v", fail)
	}
	if harn.Rounds != 1 || harn.State != RSIStateWarming || rsiCount(t, harn, "adopted") != 1 {
		t.Errorf("harness: %+v", harn)
	}
	if gate.Rounds != 1 || gate.Residual != 2 || rsiCount(t, gate, "apply") != 1 {
		t.Errorf("gate: %+v", gate)
	}
	if start := h.Board(0); start.Layers[0].Rounds != 0 || rsiCount(t, start.Layers[1], "active") != 0 {
		t.Errorf("replay must start empty: %+v", start)
	}
}

func TestRSIHistoryOfLedgerWithoutEvents(t *testing.T) {
	path := rsiLedger(t)
	db, err := store.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`DROP TABLE rsi_events; PRAGMA user_version = 11; PRAGMA wal_checkpoint(TRUNCATE);`); err != nil {
		t.Fatal(err)
	}
	_ = db.Close()
	_, h := loadRSI(t, path, "c1")
	b := h.Board(h.Steps())
	if b.Layers[0].Rounds != 7 || b.Layers[1].State != RSIStateNoHistory || rsiCount(t, b.Layers[1], "active") != 1 {
		t.Fatalf("old ledger: %+v", b.Layers)
	}
}

func TestRSIReplayFramesKeepWidthAndSettle(t *testing.T) {
	suite, h := loadRSI(t, rsiLedger(t), "")
	at := func(n int) BoardSuite {
		b := h.Board(n)
		s := suite
		s.RSI = &b
		return s
	}
	for _, opts := range []BoardRenderOptions{{Width: 112}, {Width: 112, Color: true, RichColor: true}, {Width: 76, Color: true}} {
		m := NewBoardMotion()
		now := time.UnixMilli(1_800_000_000_000)
		moved := false
		for n := 0; n <= h.Steps(); n++ {
			m.Observe(at(n), now)
			first := m.Render(opts, false, now)
			for range 9 {
				frame := m.Render(opts, false, now)
				moved = moved || frame != first
				for i, line := range strings.Split(strings.TrimSuffix(frame, "\n"), "\n") {
					if vw := visWidth(line); vw != opts.Width {
						t.Fatalf("step %d line %d width %d:\n%s", n, i+1, vw, line)
					}
				}
				now = now.Add(80 * time.Millisecond)
			}
		}
		now = now.Add(time.Minute)
		if !moved || m.Active(now) {
			t.Fatalf("moved=%v active=%v after the last step", moved, m.Active(now))
		}
		if got, want := m.Render(opts, false, now), RenderRSIBoard(*at(h.Steps()).RSI, opts); got != want {
			t.Fatalf("settled frame differs from static render:\n%s\n---\n%s", got, want)
		}
	}
}
