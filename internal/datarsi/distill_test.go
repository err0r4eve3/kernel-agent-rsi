package datarsi

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestDistillCampaignDeterministicAndLLMAntiFabrication(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := store.Open(filepath.Join(t.TempDir(), "distill.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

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

	// 2. LLM mode: a fully valid candidate card with a fabricated metric MUST be rejected specifically by anti-fabrication!
	fabDir := filepath.Join(t.TempDir(), "fab")
	sawGain := false
	badCaller := func(_ context.Context, _, user string, _ map[string]any) (string, error) {
		if !strings.Contains(user, "ep-g1") {
			return `{"should_emit_card":false}`, nil
		}
		sawGain = true
		b, _ := json.Marshal(DistillOutput{
			ErrorOrGainIdentification: "claimed 9.99x gain on split_kv decode",
			RootCauseAnalysis:         "Split-KV increases wave32 occupancy across gfx1100 CUs.",
			CorrectApproach:           "Split KV across CTAs with LSE reduction.",
			ShouldEmitCard:            true,
			CandidateCard: &rsi.CandidateCard{
				Source:           "kernel_wiki",
				Type:             "technique-card",
				Arch:             []string{"gfx1100"},
				WaveMode:         "wave32",
				WhenNarrow:       "small batch MLA decode on gfx1100",
				WhenBroad:        "memory-bound attention decode with low CTA occupancy",
				Boundary:         "Do not apply when batch size already saturates all 96 CUs.",
				IndexSummary:     "Split KV across CTAs with LSE combine on gfx1100.",
				Mechanism:        "Splitting KV across CTAs increases Wave32 occupancy across all 96 CUs on gfx1100.",
				MeasuredEvidence: map[string]float64{"speedup_median": 9.99},
			},
		})
		return string(b), nil
	}
	repFab, err := DistillCampaign(ctx, db, DistillConfig{
		CampaignID: "c1",
		Hardware:   HardwareContext{Vendor: "amd", Arch: "gfx1100", WaveMode: "wave32", DSL: "triton", Compiler: "triton-3.5.1"},
		Limits:     rsi.HardwareLimits{MaxLDSBytes: 65536, RequireBoundary: true},
		OutDir:     fabDir,
	}, badCaller)
	if err != nil {
		t.Fatal(err)
	}
	if !sawGain {
		t.Fatalf("expected badCaller to receive positive trajectory ep-g1")
	}
	if repFab.Admitted != 0 || repFab.Rejected != 1 {
		t.Fatalf("expected fabricated LLM card rejected, got %+v", repFab)
	}
	if reasons := strings.Join(repFab.RejectReasons, "; "); !strings.Contains(reasons, `fabricated metric "speedup_median"`) {
		t.Fatalf("expected rejection reason to cite fabricated speedup_median, got %+v", repFab.RejectReasons)
	}
	if ents, _ := os.ReadDir(fabDir); len(ents) != 0 {
		t.Fatalf("expected zero card files written on rejection, got %v", ents)
	}
}
