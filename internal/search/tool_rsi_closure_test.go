package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestExperienceEntriesAttributedSettledAndRatchetEvicted(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	root := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c1", Name: "Exp", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{
		CampaignID:     "c1",
		ConfigJSON:     `{"optimize":{"control_path":"ref.cu","cases":[1]}}`,
		BaselineSHA256: strings.Repeat("0", 64),
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.PutExperience(ctx, store.ExperienceEntry{
		ID:      "exp-bad-tiling",
		TaskID:  "t1",
		Title:   "bad tiling",
		Summary: "sm_89 tiling trick",
		Tags:    "sm_89 tiling",
	}); err != nil {
		t.Fatal(err)
	}

	rsiDir := store.RSIDir(root)
	lh := newLongHorizonEngine(ctx, db, "c1", "sm_89", 2)
	lh.rsiDir = rsiDir

	rendered := lh.RecallForMode(ctx, "tiling", "q2")
	if !strings.Contains(rendered, "[EXPERIENCE exp:exp-bad-tiling]") {
		t.Fatalf("expected experience entry in rendered context, got:\n%s", rendered)
	}
	refs := recalledSessionRefs(lh)
	foundExp := false
	for _, r := range refs {
		if r == "exp:exp-bad-tiling" {
			foundExp = true
		}
	}
	if !foundExp {
		t.Fatalf("expected exp:exp-bad-tiling in recalledSessionRefs, got %v", refs)
	}

	// Simulate 4 harmful submissions citing exp:exp-bad-tiling until ratchet evicts it.
	// Also seed a non-evicted sibling experience (exp-good-tiling) as a positive control so
	// initLongHorizon cannot pass vacuously by recalling nothing at all.
	if err := db.PutExperience(ctx, store.ExperienceEntry{
		ID:      "exp-good-tiling",
		TaskID:  "other-task-good",
		Title:   "sm_89 tiling good vectorized load",
		Summary: "use float4 vectorized tiling loads on sm_89",
		Tags:    "sm_89 tiling",
	}); err != nil {
		t.Fatal(err)
	}
	campDir := filepath.Join(root, "c1")
	_ = os.MkdirAll(campDir, 0o755)
	svc := &CampaignService{Root: root}
	o := &openCampaign{Ledger: &campaign.Ledger{ID: "c1", Dir: campDir, DB: db}}
	for i := 1; i <= 4; i++ {
		sha := strings.Repeat(string(rune('a'+i)), 64)
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID:   "c1",
			DedupKey:     "dk-" + sha[:8],
			Purpose:      campaign.PurposeScore,
			SourceSHA256: sha,
			SourceExt:    ".cu",
			EvidenceRefs: []string{"exp:exp-bad-tiling"},
			State:        store.SubmissionQueued,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			ResultJSON: `{"verdict":"COMPILE_ERROR","stage":"compile","gain_vs_baseline_pct":-10.0}`,
		}); err != nil {
			t.Fatal(err)
		}
		done, err := db.GetSubmission(ctx, sub.ID)
		if err != nil {
			t.Fatal(err)
		}
		svc.settleSubmissionAttribution(ctx, o, done)
	}
	poolBytes, err := os.ReadFile(store.RatchetPoolPath(rsiDir))
	if err != nil || !strings.Contains(string(poolBytes), "exp:exp-bad-tiling") {
		t.Fatalf("expected exp:exp-bad-tiling tracked in ratchet_pool.json, pool=%s err=%v", poolBytes, err)
	}
	evicted, _, err := kb.LoadRatchetFilter(rsiDir)
	if err != nil {
		t.Fatal(err)
	}
	if !evicted["exp:exp-bad-tiling"] {
		t.Fatalf("expected LoadRatchetFilter to auto-evict exp:exp-bad-tiling after 4 zero-pass trials, pool=%s evicted=%v", poolBytes, evicted)
	}

	// Verify initLongHorizon sets rsiDir before initial RecallForMode so the very first
	// campaign_next ActiveHint already excludes the evicted experience entry.
	r := &optimizeRun{
		campaignID: "c1",
		bandit:     NewBandit(),
		cfg: OptimizeConfig{
			Store:     db,
			StateFile: filepath.Join(campDir, "state.json"),
			ArchSpec:  &verify.ArchSpec{Name: "sm_89"},
		},
	}
	r.initLongHorizon(ctx)
	if r.lh == nil || strings.Contains(r.lh.ActiveHint(), "exp-bad-tiling") {
		t.Fatalf("initLongHorizon leaked evicted experience entry into initial ActiveHint:\n%s", r.lh.ActiveHint())
	}
	if !strings.Contains(r.lh.ActiveHint(), "exp-good-tiling") {
		t.Fatalf("positive control failed: initLongHorizon must still recall non-evicted exp-good-tiling, got:\n%s", r.lh.ActiveHint())
	}
}

func TestStaticFeasibilityChecksNumWarpsAndWorkgroupSmem(t *testing.T) {
	u64 := func(v uint64) *uint64 { return &v }
	arch := &verify.ArchSpec{
		WarpSize:                      u64(32),
		MaxThreadsPerCU:               u64(1024),
		MaxSharedMemPerWorkgroupBytes: u64(49152),
		MaxSharedMemPerCUBytes:        u64(102400),
	}
	space := TuneSpace{Params: map[string][]string{
		"num_warps":  {"32", "64"},
		"SMEM_BYTES": {"32768", "65536"},
	}}
	if ok, _ := checkStaticFeasibility(map[string]string{"num_warps": "64", "SMEM_BYTES": "32768"}, space, arch); ok {
		t.Fatalf("expected num_warps=64 (2048 threads > 1024) to be pruned")
	}
	if ok, _ := checkStaticFeasibility(map[string]string{"num_warps": "4", "SMEM_BYTES": "65536"}, space, arch); ok {
		t.Fatalf("expected SMEM_BYTES=65536 (> workgroup 49152) to be pruned")
	}
	if ok, why := checkStaticFeasibility(map[string]string{"num_warps": "4", "SMEM_BYTES": "32768"}, space, arch); !ok {
		t.Fatalf("expected valid config to pass, got %s", why)
	}
}

func TestBuildClaimArtifactsAndReviewClaimDetectsTamper(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(store.CampaignsDBPath(dir))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c-claim", Name: "Claim", State: "active"}); err != nil {
		t.Fatal(err)
	}
	pairedPath := filepath.Join(dir, "paired.json")
	doc := map[string]any{
		"rows": []map[string]any{
			{"case": 1, "pairs_us": [][]float64{{100, 80}, {100, 80}, {100, 80}}},
			{"case": 2, "pairs_us": [][]float64{{200, 160}, {200, 160}, {200, 160}}},
		},
	}
	raw, _ := json.Marshal(doc)
	if err := os.WriteFile(pairedPath, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	refP, subP, proto, cells, err := buildClaimArtifactsWithPlan(pairedPath, dir, []int{1, 2}, nil, 3)
	if err != nil {
		t.Fatal(err)
	}
	res, err := campaign.ReviewClaim(ctx, db, campaign.ClaimReviewRequest{
		CampaignID: "c-claim", TargetID: "cand-1", Claim: "20% reduction",
		ClaimedDeltaPct: 20.0, ClaimTolerancePct: 0.5,
		SubjectArtifact: subP, ReferenceArtifact: refP,
		Protocol: proto, Cells: cells, UseMedian: true, ObjectiveMode: "geomean",
	})
	if err != nil || !res.Passed || res.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED ReviewClaim, got %+v err=%v", res, err)
	}
	exag, err := campaign.ReviewClaim(ctx, db, campaign.ClaimReviewRequest{
		CampaignID: "c-claim", TargetID: "cand-1", Claim: "45% reduction",
		ClaimedDeltaPct: 45.0, ClaimTolerancePct: 0.5,
		SubjectArtifact: subP, ReferenceArtifact: refP,
		Protocol: proto, Cells: cells, UseMedian: true, ObjectiveMode: "geomean",
	})
	if err != nil || exag.Passed || exag.Verdict != "NOT_SUPPORTED" {
		t.Fatalf("expected NOT_SUPPORTED for exaggerated gain, got %+v err=%v", exag, err)
	}
}

func TestCampaignSweepUsesEagleAndPrunesInfeasible(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	bridgePy := writeColdBimodalBridge(t, dir, "", "", 0)
	specPath := filepath.Join(dir, "adapter_spec.json")
	specBody := map[string]any{
		"case_info_cmd": []string{bridgePy, "case-info", "--cases", "{cases}"},
		"bench_cmd":     []string{bridgePy, "measure", "--source", "{source}", "--case", "{case}", "--samples", "{samples}", "--flush-bytes", "{flush_bytes}"},
		"check_cmd":     []string{bridgePy, "measure", "--source", "{source}", "--case", "{case}", "--samples", "2"},
		"reference_cmd": []string{bridgePy, "measure", "--source", "{source}", "--case", "{case}", "--samples", "2"},
	}
	sb, _ := json.Marshal(specBody)
	if err := os.WriteFile(specPath, sb, 0o644); err != nil {
		t.Fatal(err)
	}

	ctrlPath := filepath.Join(dir, "control.py")
	ctrlSrc := `import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 128
NUM_WARPS = 4
SMEM_BYTES = 16384

@triton.jit
def _k(x_ptr, out_ptr, BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs))

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        _k[(1,)](x, out, BLOCK_N=BLOCK, num_warps=NUM_WARPS)
        return out
`
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	u64 := func(v uint64) *uint64 { return &v }
	arch := &verify.ArchSpec{
		Name:                          "sm_89",
		WarpSize:                      u64(32),
		MaxThreadsPerCU:               u64(1024),
		MaxSharedMemPerWorkgroupBytes: u64(49152),
		MaxSharedMemPerCUBytes:        u64(102400),
	}
	svc := &CampaignService{
		Root: filepath.Join(dir, "campaigns"),
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   ctrlPath,
					Cases:         []int{1},
					DeviceIndices: []int{1100 + int(lifecycleDevice.Add(1))},
					TimingMode:    "cold",
					Monitor:       "noop",
					ArchSpec:      arch,
				},
			}, []string{bridgePy}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Verifier = vc
			cfg.Adapter = &adapter.Runner{
				BridgeCmd:         []string{"python3", bridgePy},
				SupportsMultiCase: true,
			}
			return cfg, func() {}, nil
		},
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "camp-eagle-prune"}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	maxTrials := 6
	waitSec := 30
	raw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:    "camp-eagle-prune",
		Mode:        "knobs",
		MaxTrials:   &maxTrials,
		WaitSeconds: &waitSec,
		Params: tools.ParamGrid{
			"BLOCK":      {"32", "64", "128", "256"},
			"NUM_WARPS":  {"4", "8", "64"},           // 64 * 32 = 2048 > 1024
			"SMEM_BYTES": {"8192", "16384", "65536"}, // 65536 > 49152
		},
	})
	if err != nil {
		t.Fatalf("Sweep: %v", err)
	}
	rep := raw.(CampaignSweepReply)
	if rep.SearchStrategy != "eagle" {
		t.Fatalf("expected SearchStrategy=eagle for 36-combo space with maxTrials=6, got %q", rep.SearchStrategy)
	}
	if rep.PrunedStatic == 0 {
		t.Fatalf("expected static pruning of infeasible num_warps/SMEM_BYTES combos, got PrunedStatic=0 (reply=%+v)", rep)
	}
	// Small <=24-combo grids stay on coordinate-first grid around the working parent.
	smallRaw, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:    "camp-eagle-prune",
		Mode:        "knobs",
		MaxTrials:   &maxTrials,
		WaitSeconds: &waitSec,
		Params: tools.ParamGrid{
			"BLOCK":     {"64", "128", "256"},
			"NUM_WARPS": {"4", "8"},
		},
	})
	if err != nil {
		t.Fatalf("small Sweep: %v", err)
	}
	if smallRep := smallRaw.(CampaignSweepReply); smallRep.SearchStrategy != "grid" {
		t.Fatalf("expected SearchStrategy=grid for 6-combo space, got %q", smallRep.SearchStrategy)
	}
}
