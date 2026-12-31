package datarsi

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestDistillPersistsFormalGuardsAndBlocksConflictingTemplatePolarity(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	errZero := 0.001
	spreadLow := 0.3
	trajs := []Trajectory{
		{
			EpisodeID:       "ep-gain-1",
			CampaignID:      "camp-guard",
			ChainID:         "ch1",
			ParentID:        "root",
			Family:          "mla_split_kv",
			BottleneckTag:   "mla_paged_decode",
			ArchTag:         "gfx1100",
			Verdict:         "GAIN",
			OriginalVerdict: "GAIN",
			SOLScore:        0.72,
			SOLDelta:        0.22,
			SpeedupPct:      35.0,
			TemplateHash:    "tpl-collide",
			DiffHunk:        "+ for k0 in range(0, K, BLOCK_K):",
			Summary:         "Dynamic Split-KV loop speedup",
			Evidence: TrajectoryEvidence{
				ErrRatio:     &errZero,
				SpreadPct:    &spreadLow,
				ResourceDrop: true,
			},
		},
		{
			EpisodeID:       "ep-fail-2",
			CampaignID:      "camp-guard",
			ChainID:         "ch2",
			ParentID:        "root",
			Family:          "mla_split_kv",
			BottleneckTag:   "mla_paged_decode",
			ArchTag:         "gfx1100",
			Verdict:         "COMPILE_ERROR",
			OriginalVerdict: "COMPILE_ERROR",
			FailClass:       "lds_overflow",
			TemplateHash:    "tpl-collide",
			TraceExcerpt:    "shared memory exceeds 65536 bytes limit",
			Summary:         "LDS overflow on identical template",
		},
	}
	if _, err := IngestTrajectories(ctx, db, trajs, IngestOptions{CampaignID: "camp-guard", ArchTag: "gfx1100"}); err != nil {
		t.Fatal(err)
	}

	outDir := filepath.Join(tmp, "cards")
	rep, err := DistillCampaign(ctx, db, DistillConfig{
		CampaignID: "camp-guard",
		Scope:      "camp-guard",
		Hardware:   HardwareContext{Vendor: "amd", Arch: "gfx1100", WaveMode: "wave32", DSL: "triton"},
		Limits:     rsi.HardwareLimits{MinSpeedup: 1.05, MaxSpreadPct: 2.0},
		OutDir:     outDir,
	}, nil)
	if err != nil {
		t.Fatalf("DistillCampaign: %v", err)
	}
	if rep.Admitted != 1 || rep.Rejected != 1 {
		t.Fatalf("expected 1 admitted and 1 rejected due to opposite-polarity guard conflict, got %+v", rep)
	}

	kbs, err := kb.Load(outDir)
	if err != nil {
		t.Fatalf("kb.Load: %v", err)
	}
	if len(kbs.Cards) != 1 || kbs.Cards[0].WhenGuard == "" {
		t.Fatalf("expected 1 persisted card with formal when_guard, got %+v", kbs.Cards)
	}
	ropeState := verify.ProjectGuardState(verify.GuardProjectionInput{Arch: "gfx1100", TaskOrPath: "fused_qkv_rope"})
	if hits := kbs.SearchWithOptions("mla_paged_decode optimization", kb.SearchOptions{RequireArch: "gfx1100", GuardState: &ropeState}); len(hits) != 0 {
		t.Fatalf("expected distilled attention card refuted on fused_qkv_rope state, got %+v", hits)
	}
}
