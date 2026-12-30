package datarsi

import (
	"context"
	"path/filepath"
	"testing"
)

func TestNeMoGymMaskSampleInfraDriftAndLineageFiltering(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db := openTestDB(t)

	trajs := []Trajectory{
		// Place child BEFORE parent in slice to verify order-independent fixed-point lineage closure!
		{
			EpisodeID:  "ep-child-of-masked",
			CampaignID: "mask-camp",
			ChainID:    "chain-1",
			TurnIndex:  1,
			ParentID:   "ep-infra-parent",
			Cases:      []string{"1"},
			Family:     "split-kv",
			Verdict:    "REGRESSION",
			SpeedupPct: -5.0,
			Summary:    "child built on truncated parent turn",
		},
		{
			EpisodeID:    "ep-infra-parent",
			CampaignID:   "mask-camp",
			ChainID:      "chain-1",
			TurnIndex:    0,
			ParentID:     "root",
			Cases:        []string{"1"},
			Family:       "split-kv",
			Verdict:      "INFRA_ERROR",
			TraceExcerpt: "aborted_reason=stream_truncated",
			Summary:      "gateway stream truncated mid-turn",
		},
		{
			EpisodeID:  "ep-orphan-lineage",
			CampaignID: "mask-camp",
			ParentID:   "nonexistent-parent-ep",
			Cases:      []string{"1"},
			Family:     "split-kv",
			Verdict:    "REGRESSION",
			SpeedupPct: -3.0,
			Summary:    "orphaned turn whose parent was never recorded",
		},
		{
			EpisodeID:    "ep-env-drift",
			CampaignID:   "mask-camp",
			ParentID:     "root",
			Cases:        []string{"1"},
			Family:       "vec4",
			Verdict:      "CHECK_MEASUREMENT",
			TraceExcerpt: "SM clock drift exceeded 10% threshold during paired run",
			Summary:      "transient host thermal throttle",
		},
		{
			EpisodeID:  "ep-noisy",
			CampaignID: "mask-camp",
			ParentID:   "root",
			Cases:      []string{"1"},
			Family:     "vec4",
			Verdict:    "NOISY",
			Summary:    "high variance undecided",
		},
		{
			EpisodeID:  "ep-real-bug",
			CampaignID: "mask-camp",
			ParentID:   "root",
			Cases:      []string{"1"},
			Family:     "vec4",
			Verdict:    "INCORRECT",
			DiffHunk:   "bad index offset",
			Summary:    "genuine candidate numerical failure",
		},
		{
			EpisodeID:  "ep-real-win",
			CampaignID: "mask-camp",
			ParentID:   "root",
			Cases:      []string{"1"},
			Family:     "vec4",
			Verdict:    "GAIN",
			SpeedupPct: 18.0,
			DiffHunk:   "good vectorized load",
			Summary:    "confirmed speedup",
		},
	}

	rep, err := IngestTrajectories(ctx, db, trajs, IngestOptions{CampaignID: "mask-camp"})
	if err != nil {
		t.Fatalf("IngestTrajectories: %v", err)
	}
	if rep.MaskedCount != 5 {
		t.Fatalf("expected 5 masked trajectories (infra + out-of-order child + orphan + env drift + noisy), got %+v", rep)
	}
	if rep.AntiHackCount != 1 {
		t.Fatalf("expected only genuine INCORRECT counted as anti-hack negative (1), got %d", rep.AntiHackCount)
	}

	// Second-batch ingestion whose parent was masked in the first batch (DB lookup).
	rep2, err := IngestTrajectories(ctx, db, []Trajectory{{
		EpisodeID:  "ep-second-batch-grandchild",
		CampaignID: "mask-camp",
		ParentID:   "ep-child-of-masked",
		Cases:      []string{"1"},
		Family:     "split-kv",
		Verdict:    "GAIN",
		SpeedupPct: 10.0,
		Summary:    "grandchild of masked DB parent",
	}}, IngestOptions{CampaignID: "mask-camp"})
	if err != nil {
		t.Fatalf("IngestTrajectories #2: %v", err)
	}
	if rep2.MaskedCount != 1 {
		t.Fatalf("expected DB-parent masked grandchild to be masked, got %+v", rep2)
	}

	audit, err := AuditDatasetQuality(ctx, db, "mask-camp")
	if err != nil {
		t.Fatalf("AuditDatasetQuality: %v", err)
	}
	if audit.MaskedCount != 6 {
		t.Fatalf("expected audit.MaskedCount=6, got %d", audit.MaskedCount)
	}

	outDir := t.TempDir()
	// A_raw retains all 8 rows with mask_sample=true annotated on the 6 faulty rows.
	mRaw, err := ExportDatasetArm(ctx, db, ExportArmOptions{
		CampaignID: "mask-camp",
		DatasetID:  "ds-raw",
		Arm:        ArmRaw,
		OutPath:    filepath.Join(outDir, "a_raw.jsonl"),
	})
	if err != nil {
		t.Fatalf("ExportDatasetArm A_raw: %v", err)
	}
	if mRaw.ExportedCount != 8 {
		t.Fatalf("expected A_raw to retain all 8 rows, got %d", mRaw.ExportedCount)
	}
	rawRows := readJSONL(t, mRaw.OutPath)
	maskedInRaw := 0
	for _, r := range rawRows {
		if r.MaskSample {
			maskedInRaw++
			if r.MaskReason == "" {
				t.Fatalf("masked row %s missing mask_reason", r.EpisodeID)
			}
			if r.DiscountedSOLReturn != 0 {
				t.Fatalf("masked row %s should have 0 discounted return, got %v", r.EpisodeID, r.DiscountedSOLReturn)
			}
		}
	}
	if maskedInRaw != 6 {
		t.Fatalf("expected 6 mask_sample=true rows in A_raw, got %d", maskedInRaw)
	}

	// B_regraded drops all 6 masked rows, keeping only ep-real-bug and ep-real-win!
	mReg, err := ExportDatasetArm(ctx, db, ExportArmOptions{
		CampaignID:      "mask-camp",
		DatasetID:       "ds-reg",
		ParentDatasetID: "ds-raw",
		Arm:             ArmRegraded,
		OutPath:         filepath.Join(outDir, "b_regraded.jsonl"),
	})
	if err != nil {
		t.Fatalf("ExportDatasetArm B_regraded: %v", err)
	}
	if mReg.ExportedCount != 2 {
		t.Fatalf("expected B_regraded to export 2 unmasked rows, got %d (stats=%v)", mReg.ExportedCount, mReg.Stats)
	}
	if got, _ := mReg.Stats["masked_dropped"].(int); got != 6 {
		t.Fatalf("expected stats.masked_dropped=6, got %v", mReg.Stats)
	}
	for _, r := range readJSONL(t, mReg.OutPath) {
		if r.MaskSample {
			t.Fatalf("masked row %s leaked into B_regraded!", r.EpisodeID)
		}
	}
}
