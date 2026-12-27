package datarsi

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestDistillCampaignDeterministicAndLLMAntiFabrication(t *testing.T) {
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "distill.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := EnsureSchema(ctx, db); err != nil {
		t.Fatal(err)
	}

	// Seed 1 GAIN, 1 hard COMPILE_ERROR, and 1 syntax typo (must be dropped).
	trajs := []Trajectory{
		{
			EpisodeID: "ep-g1", CampaignID: "c1", ChainID: "ch1", Family: "split_kv",
			BottleneckTag: "mla_decode", ArchTag: "gfx1100", Verdict: "GAIN", OriginalVerdict: "GAIN",
			SOLDelta: 0.12, SpeedupPct: 35.0, Summary: "Split-KV increased CU occupancy on decode",
			DiffHunk: "+ SPLIT_K = 4",
			Evidence: TrajectoryEvidence{ErrRatio: new(0.01), SpreadPct: new(0.4)},
		},
		{
			EpisodeID: "ep-f1", CampaignID: "c1", ChainID: "ch2", Family: "wmma_grid",
			BottleneckTag: "gemm", ArchTag: "gfx1100", Verdict: "COMPILE_ERROR", OriginalVerdict: "COMPILE_ERROR",
			FailClass: "lds_overflow", TraceExcerpt: "workgroup LDS exceeds 65536 bytes", Summary: "LDS overflow",
		},
		{
			EpisodeID: "ep-t1", CampaignID: "c1", ChainID: "ch3", Family: "typo",
			BottleneckTag: "gemm", ArchTag: "gfx1100", Verdict: "REJECTED_T0", OriginalVerdict: "REJECTED_T0",
			FailClass: "syntax_error", Summary: "missing colon",
		},
	}
	if _, err := IngestTrajectories(ctx, db, trajs, IngestOptions{CampaignID: "c1", ArchTag: "gfx1100"}); err != nil {
		t.Fatal(err)
	}

	// 1. Deterministic offline distillation writes 2 cards (GAIN + LDS anti-strategy) and drops syntax typo.
	outDir := filepath.Join(t.TempDir(), "cards")
	rep, err := DistillCampaign(ctx, db, DistillConfig{
		CampaignID: "c1",
		Hardware:   HardwareContext{Vendor: "amd", Arch: "gfx1100", WaveMode: "wave32", DSL: "triton", Compiler: "triton-3.5.1"},
		Limits:     rsi.HardwareLimits{MaxLDSBytes: 65536},
		OutDir:     outDir,
	}, nil)
	if err != nil {
		t.Fatalf("deterministic DistillCampaign failed: %v", err)
	}
	if rep.Admitted != 2 || len(rep.WrittenFiles) != 2 {
		t.Fatalf("expected 2 admitted cards, got %+v", rep)
	}

	// Re-running must deduplicate to Confirmed (no duplicate files).
	rep2, err := DistillCampaign(ctx, db, DistillConfig{
		CampaignID: "c1",
		Hardware:   HardwareContext{Vendor: "amd", Arch: "gfx1100", WaveMode: "wave32", DSL: "triton", Compiler: "triton-3.6.0"},
		Limits:     rsi.HardwareLimits{MaxLDSBytes: 65536},
		OutDir:     outDir,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if rep2.Confirmed != 2 || rep2.Admitted != 0 {
		t.Fatalf("expected 2 confirmed dedup hits, got %+v", rep2)
	}
	if rep2.LineageReconcil != 1 {
		t.Fatalf("expected technique-card lineage reconciled on compiler drift (hardware_limit stays), got %+v", rep2)
	}

	// 2. LLM mode: fabricated metric MUST be rejected by wiki-gate!
	fabDir := filepath.Join(t.TempDir(), "fab")
	badCaller := func(_ context.Context, _, _ string, _ map[string]any) (string, error) {
		b, _ := json.Marshal(DistillOutput{
			ErrorOrGainIdentification: "claimed 9x gain",
			RootCauseAnalysis:         "fake",
			CorrectApproach:           "none",
			ShouldEmitCard:            true,
			CandidateCard: &rsi.CandidateCard{
				Source:           "kernel_wiki",
				Type:             "technique-card",
				Arch:             []string{"gfx1100"},
				Mechanism:        "Fabricated speedup number that does not match extracted evidence packet.",
				MeasuredEvidence: map[string]float64{"speedup_median": 9.99},
			},
		})
		return string(b), nil
	}
	repFab, err := DistillCampaign(ctx, db, DistillConfig{
		CampaignID:      "c1",
		Hardware:        HardwareContext{Vendor: "amd", Arch: "gfx1100", WaveMode: "wave32", DSL: "triton"},
		OutDir:          fabDir,
		MaxTrajectories: 1,
	}, badCaller)
	if err != nil {
		t.Fatal(err)
	}
	if repFab.Admitted != 0 || repFab.Rejected != 1 {
		t.Fatalf("expected fabricated LLM card rejected, got %+v", repFab)
	}
	if ents, _ := os.ReadDir(fabDir); len(ents) != 0 {
		t.Fatalf("expected zero card files written on rejection, got %v", ents)
	}
}
