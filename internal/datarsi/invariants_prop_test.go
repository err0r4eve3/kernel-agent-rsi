package datarsi

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func buildRandomDAG(rng *rand.Rand, n int) []Trajectory {
	verdicts := []string{
		"GAIN",
		"COMPILE_ERROR",
		"SANITIZER_ERROR",
		"REGRESSION",
		"REGRESSION_VS_PARENT",
		"NOISY",
		"CHECK_MEASUREMENT",
	}
	trajs := make([]Trajectory, 0, n)
	for i := range n {
		parent := "root"
		if i > 0 {
			parent = fmt.Sprintf("n%02d", rng.IntN(i))
		}
		v := verdicts[rng.IntN(len(verdicts))]
		sol := 0.25 + float64(rng.IntN(65))/100.0
		delta := (sol - 0.5) * 0.5
		spd := float64(rng.IntN(70) - 20)
		masked := rng.IntN(7) == 0
		maskReason := ""
		if masked {
			maskReason = "family_sweep_trial"
		}
		trajs = append(trajs, Trajectory{
			EpisodeID:    fmt.Sprintf("n%02d", i),
			CampaignID:   "c",
			ParentID:     parent,
			Family:       fmt.Sprintf("fam-%d", rng.IntN(3)),
			ArchTag:      "gfx1100",
			Verdict:      v,
			SOLScore:     sol,
			SOLDelta:     delta,
			SpeedupPct:   spd,
			MaskSample:   masked,
			MaskReason:   maskReason,
			TemplateHash: fmt.Sprintf("tpl-%d", rng.IntN(4)),
			DiffHunk:     fmt.Sprintf("diff-%02d", i),
		})
	}
	return trajs
}

func renameDAG(in []Trajectory, mapping map[string]string) []Trajectory {
	out := slices.Clone(in)
	for i := range out {
		if id, ok := mapping[out[i].EpisodeID]; ok {
			out[i].EpisodeID = id
		}
		if p, ok := mapping[out[i].ParentID]; ok {
			out[i].ParentID = p
		}
	}
	return out
}

func TestPropertyLineagePermutationAndRawArmImmutability(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(20261227, 2002))

	for trial := range 60 {
		n := 6 + rng.IntN(7)
		base := buildRandomDAG(rng, n)

		// (a) Shuffle slice order -> returns and process credits must match per EpisodeID.
		baseRet := slices.Clone(base)
		computeChainReturns(baseRet, 0.9)
		baseAttr := computeProcessAttribution(baseRet)

		shuf := slices.Clone(base)
		rng.Shuffle(len(shuf), func(i, j int) { shuf[i], shuf[j] = shuf[j], shuf[i] })
		shufRet := slices.Clone(shuf)
		computeChainReturns(shufRet, 0.9)
		shufAttr := computeProcessAttribution(shufRet)

		baseByID := map[string]Trajectory{}
		for _, tr := range baseRet {
			baseByID[tr.EpisodeID] = tr
		}
		for _, tr := range shufRet {
			want := baseByID[tr.EpisodeID]
			if math.Abs(tr.DiscountedSOLReturn-want.DiscountedSOLReturn) > 1e-9 || tr.CompileRecovered != want.CompileRecovered {
				t.Fatalf("trial %d shuffle %s: got (%.12f, %v) want (%.12f, %v)",
					trial, tr.EpisodeID, tr.DiscountedSOLReturn, tr.CompileRecovered, want.DiscountedSOLReturn, want.CompileRecovered)
			}
			gotC, wantC := shufAttr.credits[tr.EpisodeID], baseAttr.credits[tr.EpisodeID]
			if math.Abs(gotC.stateProgress-wantC.stateProgress) > 1e-9 || gotC.semanticRegression != wantC.semanticRegression {
				t.Fatalf("trial %d shuffle attr %s: got %+v want %+v", trial, tr.EpisodeID, gotC, wantC)
			}
		}

		// (b) Reverse lexicographical sibling EpisodeIDs (isomorphic rename) -> identical values under mapping.
		rename := map[string]string{}
		for i := range n {
			rename[fmt.Sprintf("n%02d", i)] = fmt.Sprintf("r%02d", n-1-i)
		}
		renamed := renameDAG(base, rename)
		computeChainReturns(renamed, 0.9)
		renAttr := computeProcessAttribution(renamed)
		for origID, newID := range rename {
			want := baseByID[origID]
			var got Trajectory
			found := false
			for _, tr := range renamed {
				if tr.EpisodeID == newID {
					got = tr
					found = true
					break
				}
			}
			if !found {
				t.Fatalf("trial %d missing renamed node %s", trial, newID)
			}
			if math.Abs(got.DiscountedSOLReturn-want.DiscountedSOLReturn) > 1e-9 || got.CompileRecovered != want.CompileRecovered {
				t.Fatalf("trial %d rename %s->%s: got (%.12f, %v) want (%.12f, %v)",
					trial, origID, newID, got.DiscountedSOLReturn, got.CompileRecovered, want.DiscountedSOLReturn, want.CompileRecovered)
			}
			gotC, wantC := renAttr.credits[newID], baseAttr.credits[origID]
			if math.Abs(gotC.stateProgress-wantC.stateProgress) > 1e-9 || gotC.semanticRegression != wantC.semanticRegression {
				t.Fatalf("trial %d rename attr %s->%s: got %+v want %+v", trial, origID, newID, gotC, wantC)
			}
		}

		// (c) Single batch vs split two-batch import + regrade ArmRaw immutability (sampled every 6th trial on in-memory SQLite).
		if trial%6 != 0 {
			continue
		}
		dbWhole, err := store.Open(":memory:")
		if err != nil {
			t.Fatal(err)
		}
		dbSplit, err := store.Open(":memory:")
		if err != nil {
			_ = dbWhole.Close()
			t.Fatal(err)
		}
		if _, err := IngestTrajectories(t.Context(), dbWhole, base, IngestOptions{CampaignID: "c", OracleVersion: "v1"}); err != nil {
			t.Fatal(err)
		}
		mid := len(base) / 2
		if _, err := IngestTrajectories(t.Context(), dbSplit, base[:mid], IngestOptions{CampaignID: "c", OracleVersion: "v1"}); err != nil {
			t.Fatal(err)
		}
		if _, err := IngestTrajectories(t.Context(), dbSplit, base[mid:], IngestOptions{CampaignID: "c", OracleVersion: "v1"}); err != nil {
			t.Fatal(err)
		}
		readReturns := func(db *store.DB) map[string]Trajectory {
			rows, err := ListTrajectories(t.Context(), db, "c")
			if err != nil {
				t.Fatal(err)
			}
			out := map[string]Trajectory{}
			for _, r := range rows {
				out[r.EpisodeID] = r
			}
			return out
		}
		wholeMap, splitMap := readReturns(dbWhole), readReturns(dbSplit)
		if len(wholeMap) != len(splitMap) {
			t.Fatalf("trial %d whole=%d split=%d", trial, len(wholeMap), len(splitMap))
		}
		for id, w := range wholeMap {
			sp := splitMap[id]
			if math.Abs(w.DiscountedSOLReturn-sp.DiscountedSOLReturn) > 1e-9 || w.CompileRecovered != sp.CompileRecovered || w.MaskSample != sp.MaskSample {
				t.Fatalf("trial %d split mismatch %s: whole=(%.9f,%v,%v) split=(%.9f,%v,%v)",
					trial, id, w.DiscountedSOLReturn, w.CompileRecovered, w.MaskSample, sp.DiscountedSOLReturn, sp.CompileRecovered, sp.MaskSample)
			}
		}

		// ArmRaw must stay immutable after random RegradeOverrides and a shuffled re-ingest.
		rawBefore := regradeArms(t, dbWhole, nil)[ArmRaw]
		overrides := map[string]string{}
		for range min(3, n) {
			overrides[fmt.Sprintf("n%02d", rng.IntN(n))] = "CHECK_MEASUREMENT"
		}
		rawAfter := regradeArms(t, dbWhole, overrides)[ArmRaw]
		shufIngest := slices.Clone(base)
		rng.Shuffle(len(shufIngest), func(i, j int) { shufIngest[i], shufIngest[j] = shufIngest[j], shufIngest[i] })
		if _, err := IngestTrajectories(t.Context(), dbWhole, shufIngest, IngestOptions{CampaignID: "c", OracleVersion: "v1"}); err != nil {
			t.Fatal(err)
		}
		rawFinal := regradeArms(t, dbWhole, nil)[ArmRaw]
		if len(rawBefore) != n || len(rawAfter) != n || len(rawFinal) != n {
			t.Fatalf("trial %d ArmRaw cardinality mismatch: before=%d after=%d final=%d want=%d",
				trial, len(rawBefore), len(rawAfter), len(rawFinal), n)
		}
		for id, want := range rawBefore {
			wantS := fmt.Sprintf("%+v", want)
			if got := fmt.Sprintf("%+v", rawAfter[id]); got != wantS {
				t.Fatalf("trial %d regrade mutated ArmRaw[%s]:\n got %s\nwant %s", trial, id, got, wantS)
			}
			if got := fmt.Sprintf("%+v", rawFinal[id]); got != wantS {
				t.Fatalf("trial %d shuffled re-ingest mutated ArmRaw[%s]:\n got %s\nwant %s", trial, id, got, wantS)
			}
		}
		_ = dbWhole.Close()
		_ = dbSplit.Close()
	}
}

func TestCurateOnlinePromotesAndWithdrawsReviewedAbove10xCampaign(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	db := openTestDB(t)
	campDir := filepath.Join(t.TempDir(), "c-12x")
	if err := os.MkdirAll(filepath.Join(campDir, "sources"), 0o755); err != nil {
		t.Fatal(err)
	}
	baseSHA := writeLedgerSource(t, campDir, "def op(): return 'slow'\n")
	candSHA := writeLedgerSource(t, campDir, "def op(): return 'fast'\n")

	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-12x", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID: "c-12x", ConfigJSON: `{"optimize":{"cases":[1]}}`, BaselineSHA256: baseSHA,
	}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-12x", DedupKey: "k1", Purpose: campaign.PurposeScore,
		ParentID: "root", ParentSHA256: baseSHA, SourceSHA256: candSHA, SourceExt: ".py",
		Family: "fusion", State: store.SubmissionQueued,
	})
	if err != nil {
		t.Fatal(err)
	}
	resJSON, _ := json.Marshal(ledgerSubmissionResult{
		Verdict: "GAIN", Accepted: true, GainPct: 91.67, WeightedSOL: 0.9,
		AnomalyAudit: true,
		Cases: []struct {
			Case    int     `json:"case"`
			Verdict string  `json:"verdict"`
			GainPct float64 `json:"gain_pct"`
		}{{Case: 1, Verdict: "GAIN", GainPct: 91.67}},
	})
	if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(resJSON)}); err != nil {
		t.Fatal(err)
	}
	csub, _, err := db.ReserveSubmission(ctx, store.Submission{
		CampaignID: "c-12x", DedupKey: "confirm", Purpose: store.PurposeConfirm,
		ParentID: sub.ID, ParentSHA256: candSHA, SourceSHA256: candSHA, SourceExt: ".py",
		State: store.SubmissionQueued,
	})
	if err != nil {
		t.Fatal(err)
	}
	confJSON, _ := json.Marshal(ledgerConfirmResult{Verdict: "CONFIRMED", Champion: sub.ID, GainPct: 91.67})
	if _, err := db.FinishSubmission(ctx, csub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(confJSON)}); err != nil {
		t.Fatal(err)
	}
	champ, reason := sub.ID, "finished"
	if err := db.UpdateCampaignProgress(ctx, "c-12x", &champ, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	if _, err := db.InsertReview(ctx, store.Review{
		CampaignID: "c-12x", Kind: "claim", TargetID: sub.ID, Reviewer: store.ReviewerCloseGate,
		Verdict: "CONFIRMED", Passed: true, FindingsJSON: "[]",
	}); err != nil {
		t.Fatal(err)
	}

	opts := IngestOptions{CampaignID: "c-12x", ArchTag: "gfx1100", OracleVersion: "v1"}
	if _, err := IngestCampaignLedger(ctx, db, campDir, opts); err != nil {
		t.Fatal(err)
	}
	rep, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "c-12x", Scope: "c-12x", ArchTag: "gfx1100"})
	if err != nil {
		t.Fatal(err)
	}
	if rep.PairsAdded != 1 || rep.EdgesAdded != 1 || rep.BulletsDelta < 1 {
		t.Fatalf("reviewed >10x campaign failed to curate positives: %+v", rep)
	}

	// Flip closing review to NOT_SUPPORTED -> re-curate must withdraw everything.
	if _, err := db.InsertReview(ctx, store.Review{
		CampaignID: "c-12x", Kind: "claim", TargetID: sub.ID, Reviewer: store.ReviewerCloseGate,
		Verdict: "NOT_SUPPORTED", Passed: false, FindingsJSON: "[]",
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := CurateOnline(ctx, db, OnlineCurateConfig{CampaignID: "c-12x", Scope: "c-12x", ArchTag: "gfx1100"}); err != nil {
		t.Fatal(err)
	}
	pairs, err := db.QuerySlowFastPairs(ctx, "c-12x", "", "", 10)
	if err != nil || len(pairs) != 0 {
		t.Fatalf("pairs leaked after rejection: %d err=%v", len(pairs), err)
	}
	edges, err := db.QueryExperienceEdges(ctx, "c-12x", "", "gain", 10)
	if err != nil || len(edges) != 0 {
		t.Fatalf("gain edges leaked after rejection: %d err=%v", len(edges), err)
	}
	bullets, err := db.ListActivePlaybookBullets(ctx, "c-12x", 10)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range bullets {
		if b.Section == "win" {
			t.Fatalf("win bullet leaked after rejection: %q", b.Content)
		}
	}
}
