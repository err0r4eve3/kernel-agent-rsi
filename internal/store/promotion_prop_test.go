package store

import (
	"context"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"
)

func TestReviewedCampaignPromotesAbove10xAnomalyWhileUnreviewedBlocks(t *testing.T) {
	t.Parallel()
	ctx, db := contractCampaign(t)
	if err := db.CreateCampaign(ctx, Campaign{ID: "free-unreviewed", State: "active"}); err != nil {
		t.Fatal(err)
	}
	anomalyPair := SlowFastPair{
		BottleneckTag:     "tiling",
		Family:            "fusion",
		ArchTag:           "gfx1100",
		WaveWidth:         64,
		BeforeSlice:       "slow_py",
		AfterSlice:        "fast_triton",
		DiffHunk:          "+ fused",
		SOLDelta:          0.6,
		SpeedupPct:        91.67, // 12x speedup
		Verified:          true,
		MonotoneAllShapes: true,
		AnomalyAudit:      true,
		LibEffPct:         120,
		RooflineRho:       0.65,
	}

	// Unreviewed standalone (no contract / no close-gate review) must stay blocked.
	if _, ok, reason, err := admitPair(ctx, db, SlowFastPair{
		CampaignID: "free-unreviewed", BottleneckTag: "tiling", ArchTag: "gfx1100",
		BeforeSlice: "u_slow", AfterSlice: "u_fast", Verified: true, MonotoneAllShapes: true, AnomalyAudit: true,
	}); err != nil || ok || reason == "" {
		t.Fatalf("unreviewed >10x anomaly pair must be blocked, got ok=%v reason=%q err=%v", ok, reason, err)
	}

	// Contracted campaign: active or closed-without-review must still block.
	gain := GainPromotion{
		CampaignID: "c",
		EvidenceID: "c-s1",
		Strategy:   "fusion",
		Pair:       anomalyPair,
		Bullets: []PlaybookDelta{
			{Scope: "c", Section: "win", Content: "12x fused delta win"},
			{Scope: "global", Section: "win", Content: "12x fused delta win"},
		},
	}
	if res, err := db.PromoteGain(ctx, gain); err != nil || res.Promoted {
		t.Fatalf("active campaign promoted >10x gain: %+v err=%v", res, err)
	}
	recordConfirmedRetest(t, db, "c", "c-s1")
	champion, reason := "c-s1", "done"
	if err := db.UpdateCampaignProgress(ctx, "c", &champion, 0, "closed", &reason); err != nil {
		t.Fatal(err)
	}
	if res, err := db.PromoteGain(ctx, gain); err != nil || res.Promoted {
		t.Fatalf("closed unreviewed campaign promoted >10x gain: %+v err=%v", res, err)
	}

	// Once close-gate review confirms the champion, the soft >10x flag is satisfied and gain promotes.
	if _, err := db.InsertReview(ctx, Review{
		CampaignID: "c", Kind: "claim", TargetID: "c-s1", Reviewer: ReviewerCloseGate,
		Verdict: "CONFIRMED", Passed: true, FindingsJSON: "[]",
	}); err != nil {
		t.Fatal(err)
	}
	res, err := db.PromoteGain(ctx, gain)
	if err != nil || !res.Promoted || !res.PairAdded || !res.EdgeAdded || res.Bullets != 2 {
		t.Fatalf("reviewed >10x campaign must promote all artifacts, got %+v err=%v", res, err)
	}
	// Anti-poisoning gates other than soft AnomalyAudit must still reject.
	badLib := gain
	badLib.EvidenceID = "c-s2"
	badLib.Pair.BeforeSlice = "slow2"
	badLib.Pair.LibEffPct = 90
	if badRes, err := db.PromoteGain(ctx, badLib); err != nil || badRes.PairAdded {
		t.Fatalf("reviewed >10x pair with lib_eff_pct=90 must still refuse pair: %+v err=%v", badRes, err)
	}

	// Flipping the closing review to NOT_SUPPORTED and revoking must withdraw everything across all read surfaces.
	if _, err := db.InsertReview(ctx, Review{
		CampaignID: "c", Kind: "claim", TargetID: "c-s1", Reviewer: ReviewerCloseGate,
		Verdict: "NOT_SUPPORTED", Passed: false, FindingsJSON: "[]",
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.RevokeGains(ctx, "c", nil); err != nil {
		t.Fatal(err)
	}
	assertNoCampaignPositives(t, ctx, db, "c")
}

func assertNoCampaignPositives(t *testing.T, ctx context.Context, db *DB, campaignID string) {
	t.Helper()
	for _, mode := range []string{"q1", "q2"} {
		pairs, err := db.QuerySlowFastPairsRanked(ctx, SlowFastQuery{
			CampaignID: campaignID, ArchTag: "gfx1100", WaveWidth: 64,
			StrictHardwareVeto: true, Mode: mode, Limit: 100,
		})
		if err != nil {
			t.Fatal(err)
		}
		if len(pairs) != 0 {
			t.Fatalf("campaign %s leaked %d pair(s) on mode=%s", campaignID, len(pairs), mode)
		}
	}
	ctxRes, err := db.AssembleActiveContext(ctx, ActiveContextRequest{
		CampaignID: campaignID, ArchTag: "gfx1100", WaveWidth: 64,
		StrictHardwareVeto: true, Scope: campaignID, MaxBytes: 8192, MaxPairs: 20, MaxBullets: 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(ctxRes.ExperienceIDs) != 0 || ctxRes.PairsIncluded != 0 || len(ctxRes.PairIDs) != 0 || ctxRes.EdgesIncluded != 0 {
		t.Fatalf("campaign %s leaked items in AssembleActiveContext: %+v", campaignID, ctxRes)
	}
	for _, leak := range []string{"before-" + campaignID, "exclusive-" + campaignID, "wins-only-" + campaignID} {
		if strings.Contains(ctxRes.Rendered, leak) {
			t.Fatalf("campaign %s leaked %q in AssembleActiveContext.Rendered:\n%s", campaignID, leak, ctxRes.Rendered)
		}
	}
	edges, err := db.QueryExperienceEdges(ctx, campaignID, "", "gain", 100)
	if err != nil {
		t.Fatal(err)
	}
	if len(edges) != 0 {
		t.Fatalf("campaign %s leaked %d gain edge(s)", campaignID, len(edges))
	}
	scoped, err := db.ListActivePlaybookBullets(ctx, campaignID, 100)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range scoped {
		if b.Section == "win" && b.Scope == campaignID {
			t.Fatalf("campaign %s leaked scoped win bullet %q", campaignID, b.Content)
		}
	}
	var liveProv int
	if err := db.Raw().QueryRowContext(ctx,
		`SELECT COUNT(*) FROM experience_provenance WHERE campaign_id = ? AND revoked_at = ''`,
		campaignID).Scan(&liveProv); err != nil {
		t.Fatal(err)
	}
	if liveProv != 0 {
		t.Fatalf("campaign %s still has %d live provenance row(s)", campaignID, liveProv)
	}
}

func TestPropertyLifecycleWithdrawalClosure(t *testing.T) {
	t.Parallel()
	for shard := range 8 {
		t.Run(fmt.Sprintf("shard-%d", shard), func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewPCG(20261227, uint64(1001+shard)))
			runLifecycleWithdrawalShard(t, rng, shard*10, 10)
		})
	}
}

func runLifecycleWithdrawalShard(t *testing.T, rng *rand.Rand, startTrial, count int) {
	for offset := range count {
		trial := startTrial + offset
		ctx := t.Context()
		db, err := Open(":memory:")
		if err != nil {
			t.Fatal(err)
		}
		nCamps := 2 + rng.IntN(3)
		campIDs := make([]string, nCamps)
		champIDs := make([]string, nCamps)
		sharedBullet := fmt.Sprintf("shared-win-trial-%d", trial)

		for i := range nCamps {
			cid := fmt.Sprintf("c%d", i)
			campIDs[i] = cid
			champIDs[i] = fmt.Sprintf("%s-champ", cid)
			if err := db.CreateCampaign(ctx, Campaign{ID: cid, State: "active"}); err != nil {
				t.Fatal(err)
			}
			if err := db.CreateCampaignContract(ctx, CampaignContract{
				CampaignID: cid, ConfigJSON: `{"optimize":{"cases":[1]}}`, BaselineSHA256: fmt.Sprintf("%064d", i+1),
			}); err != nil {
				t.Fatal(err)
			}
		}

		// Randomly choose which campaigns eventually get revoked vs survive.
		// Track expected live shared-item backers in an independent in-memory model rather than reading DB provenance.
		state := make([]string, nCamps) // active, closed_unreviewed, confirmed, rejected
		ev1Revoked := make([]bool, nCamps)
		for i, cid := range campIDs {
			anomaly := rng.IntN(2) == 0
			sharedPair := SlowFastPair{
				BottleneckTag: "tiling", Family: "fusion", ArchTag: "gfx1100", WaveWidth: 64,
				BeforeSlice: fmt.Sprintf("before-%s", cid), AfterSlice: fmt.Sprintf("after-%s", cid),
				DiffHunk: fmt.Sprintf("+ diff-%s", cid), SOLDelta: 0.35, SpeedupPct: 45,
				Verified: true, MonotoneAllShapes: true, AnomalyAudit: anomaly,
			}
			if anomaly {
				sharedPair.SpeedupPct = 92.0
			}
			ev1, ev2 := cid+"-e1", cid+"-e2"
			g1 := GainPromotion{
				CampaignID: cid, EvidenceID: ev1, Strategy: "fusion", Pair: sharedPair,
				Bullets: []PlaybookDelta{
					{Scope: cid, Section: "win", Content: fmt.Sprintf("exclusive-%s", cid)},
					{Scope: "global", Section: "win", Content: sharedBullet},
				},
			}
			g2 := GainPromotion{
				CampaignID: cid, EvidenceID: ev2, Strategy: "fusion", Pair: sharedPair, SkipPair: true,
				Bullets: []PlaybookDelta{
					{Scope: cid, Section: "win", Content: fmt.Sprintf("exclusive-%s", cid)},
				},
			}
			if rng.IntN(4) == 0 {
				g2.PairOnly = true
				g2.SkipPair = false
				g2.Bullets = nil
			}
			if rng.IntN(5) == 0 {
				g2.WinsOnly = true
				g2.PairOnly = false
				g2.SkipPair = false
				g2.Pair = SlowFastPair{}
				g2.Bullets = []PlaybookDelta{{Scope: cid, Section: "win", Content: fmt.Sprintf("wins-only-%s", cid)}}
			}

			// Step 1: Active campaign attempts must fail and leave 0 rows.
			if res, err := db.PromoteGain(ctx, g1); err != nil || res.Promoted {
				t.Fatalf("trial %d %s active promoted: %+v err=%v", trial, cid, res, err)
			}
			assertNoCampaignPositives(t, ctx, db, cid)

			// Step 2: Closed without review must still fail and leave 0 rows.
			recordConfirmedRetest(t, db, cid, champIDs[i])
			champ, reason := champIDs[i], "done"
			if err := db.UpdateCampaignProgress(ctx, cid, &champ, 0, "closed", &reason); err != nil {
				t.Fatal(err)
			}
			state[i] = "closed_unreviewed"
			if res, err := db.PromoteGain(ctx, g1); err != nil || res.Promoted {
				t.Fatalf("trial %d %s unreviewed promoted: %+v err=%v", trial, cid, res, err)
			}
			assertNoCampaignPositives(t, ctx, db, cid)

			// Decide final fate randomly (ensure mix of confirmed and rejected across trials).
			roll := rng.IntN(10)
			if roll < 2 {
				continue // stays closed_unreviewed
			}
			if _, err := db.InsertReview(ctx, Review{
				CampaignID: cid, Kind: "claim", TargetID: champ, Reviewer: ReviewerCloseGate,
				Verdict: "CONFIRMED", Passed: true, FindingsJSON: "[]",
			}); err != nil {
				t.Fatal(err)
			}
			state[i] = "confirmed"

			if res, err := db.PromoteGain(ctx, g1); err != nil || !res.Promoted {
				t.Fatalf("trial %d %s confirmed g1 failed: %+v err=%v", trial, cid, res, err)
			}
			ev2BackedPair := false
			if rng.IntN(3) != 0 {
				if res2, err := db.PromoteGain(ctx, g2); err != nil {
					t.Fatal(err)
				} else if res2.Promoted && !g2.WinsOnly {
					ev2BackedPair = true
				}
			}

			// Randomly revoke ev1 only first: shared pair must survive iff independent model says ev2 backed it.
			if rng.IntN(2) == 0 {
				if err := db.RevokeGains(ctx, cid, []StaleGain{{
					EvidenceID: ev1, BeforeSlice: sharedPair.BeforeSlice, AfterSlice: sharedPair.AfterSlice, DiffHunk: sharedPair.DiffHunk,
				}}); err != nil {
					t.Fatal(err)
				}
				ev1Revoked[i] = true
				// Verify no dangling provenance for ev1.
				var ev1Live int
				if err := db.Raw().QueryRowContext(ctx,
					`SELECT COUNT(*) FROM experience_provenance WHERE campaign_id = ? AND evidence_id = ? AND revoked_at = ''`,
					cid, ev1).Scan(&ev1Live); err != nil {
					t.Fatal(err)
				}
				if ev1Live != 0 {
					t.Fatalf("trial %d %s ev1 retained %d live provenance rows after revoke", trial, cid, ev1Live)
				}
				var ev2Pair int
				if err := db.Raw().QueryRowContext(ctx,
					`SELECT COUNT(*) FROM experience_provenance WHERE campaign_id = ? AND evidence_id = ? AND kind = 'pair' AND revoked_at = ''`,
					cid, ev2).Scan(&ev2Pair); err != nil {
					t.Fatal(err)
				}
				if (ev2Pair > 0) != ev2BackedPair {
					t.Fatalf("trial %d %s ev2 provenance mismatch: db=%d model=%v", trial, cid, ev2Pair, ev2BackedPair)
				}
				pairs, err := db.QuerySlowFastPairsRanked(ctx, SlowFastQuery{
					CampaignID: cid, ArchTag: "gfx1100", WaveWidth: 64, StrictHardwareVeto: true, Mode: "q2", Limit: 10,
				})
				if err != nil {
					t.Fatal(err)
				}
				if (len(pairs) > 0) != ev2BackedPair {
					t.Fatalf("trial %d %s shared pair mismatch: pairs=%d modelEv2Backed=%v", trial, cid, len(pairs), ev2BackedPair)
				}
			}

			// Randomly flip closing review to NOT_SUPPORTED and revoke campaign.
			if rng.IntN(2) == 0 {
				if _, err := db.InsertReview(ctx, Review{
					CampaignID: cid, Kind: "claim", TargetID: champ, Reviewer: ReviewerCloseGate,
					Verdict: "NOT_SUPPORTED", Passed: false, FindingsJSON: "[]",
				}); err != nil {
					t.Fatal(err)
				}
				if err := db.RevokeGains(ctx, cid, nil); err != nil {
					t.Fatal(err)
				}
				state[i] = "rejected"
			}
		}

		// Final cross-surface closure check across all campaigns using independent in-memory model.
		expectedSharedBulletBackers := 0
		for i, cid := range campIDs {
			ok, _, err := db.GainGate(ctx, cid)
			if err != nil {
				t.Fatal(err)
			}
			switch state[i] {
			case "confirmed":
				if !ok {
					t.Fatalf("trial %d %s confirmed but GainGate=false", trial, cid)
				}
				if !ev1Revoked[i] {
					expectedSharedBulletBackers++
				}
			default:
				if ok {
					t.Fatalf("trial %d %s state=%s but GainGate=true", trial, cid, state[i])
				}
				assertNoCampaignPositives(t, ctx, db, cid)
			}
		}

		// Shared global bullet stays active iff at least one confirmed campaign with unrevoked ev1 still backs it.
		globals, err := db.ListActivePlaybookBullets(ctx, "global", 100)
		if err != nil {
			t.Fatal(err)
		}
		hasShared := false
		for _, b := range globals {
			if b.Content == sharedBullet {
				hasShared = true
			}
		}
		if hasShared != (expectedSharedBulletBackers > 0) {
			t.Fatalf("trial %d shared global bullet active=%v, want %v (model live backers=%d)", trial, hasShared, expectedSharedBulletBackers > 0, expectedSharedBulletBackers)
		}
		_ = db.Close()
	}
}
