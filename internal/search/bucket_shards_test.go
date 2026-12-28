package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestBuildBucketShardsLatencyOrderAndSingleChainCap(t *testing.T) {
	// Unsorted case IDs with baseline latencies must partition by physical load ascending.
	cases := []CampaignCase{
		{Case: 10, BaselineUs: 200.0},
		{Case: 2, BaselineUs: 10.0},
		{Case: 7, BaselineUs: 180.0},
		{Case: 4, BaselineUs: 12.0},
	}
	m := BuildBucketShards(cases, nil, 2)
	if m.TotalWorkers != 2 || m.SingleChainCapped {
		t.Fatalf("unexpected manifest: %+v", m)
	}
	if !slices.Equal(m.Shards[0].Cases, []int{2, 4}) || m.Shards[0].Label != "small/decode" {
		t.Fatalf("expected shard 0 small/decode [2 4], got %+v", m.Shards[0])
	}
	if !slices.Equal(m.Shards[1].Cases, []int{7, 10}) || m.Shards[1].Label != "large/prefill" {
		t.Fatalf("expected shard 1 large/prefill [7 10], got %+v", m.Shards[1])
	}

	// Single-shape operator must cap workers to 1 so two workers never fight on one chain.
	one := BuildBucketShards([]CampaignCase{{Case: 1, BaselineUs: 50}}, nil, 3)
	if one.TotalWorkers != 1 || !one.SingleChainCapped {
		t.Fatalf("expected single-chain cap to 1 worker, got %+v", one)
	}

	// Auto-scope empty quick cases and reject pure-peer quick requests.
	scoped, err := ScopeShardedQuickCases(m.Shards[0], m, campaign.PurposeQuick, nil)
	if err != nil || !slices.Equal(scoped, []int{2, 4}) {
		t.Fatalf("expected auto-scope [2 4], got %v err=%v", scoped, err)
	}
	if _, err := ScopeShardedQuickCases(m.Shards[0], m, campaign.PurposeQuick, []int{7, 10}); err == nil || !strings.Contains(err.Error(), "bucket ownership violation") {
		t.Fatalf("expected peer-only quick rejected with ownership violation, got %v", err)
	}
	// Mixed quick touching at least one owned case is permitted.
	if mixed, err := ScopeShardedQuickCases(m.Shards[0], m, campaign.PurposeQuick, []int{4, 7}); err != nil || !slices.Equal(mixed, []int{4, 7}) {
		t.Fatalf("expected overlapping quick permitted, got %v err=%v", mixed, err)
	}
}

func TestActionFusionEchoRejectionNearestSnippetAndNoopParent(t *testing.T) {
	dir := t.TempDir()
	var lines []string
	for i := 0; i < 120; i++ {
		lines = append(lines, fmt.Sprintf("static const int k_%d = %d;", i, i))
	}
	parentSrc := strings.Join(lines, "\n") + "\n"
	parentPath := filepath.Join(dir, "s0001.c")
	candPath := filepath.Join(dir, "kernel.c")
	if err := os.WriteFile(parentPath, []byte(parentSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. Mismatched search returns nearest_snippet for 1-turn recovery.
	_, _, _, _, _, missErr := applyFusedSubmitEdits(candPath, "s0001", parentPath, parentSrc, []patch.EditOp{{Search: "static const int k_10 = 9999;", Replace: "static const int k_10 = 20;"}}, "")
	if missErr == nil || !strings.Contains(missErr.Error(), "nearest_snippet:") || !strings.Contains(missErr.Error(), "k_10 = 10;") {
		t.Fatalf("expected mismatch error to include nearest_snippet, got %v", missErr)
	}

	// 2. Whole-file zero-change echo is still rejected at 0 quota.
	if _, _, _, _, _, err := applyFusedSubmitEdits(candPath, "s0001", parentPath, parentSrc, []patch.EditOp{{Search: parentSrc, Replace: parentSrc + "\n"}}, ""); err == nil || !strings.Contains(err.Error(), "0 quota") {
		t.Fatalf("expected zero-change echo rejected at 0 quota, got %v", err)
	}

	// 3. Whole-file echo with an actual edit warns via PatchEconomy and applies atomically.
	fullReplace := strings.Replace(parentSrc, "k_10 = 10;", "k_10 = 99;", 1)
	if applied, from, _, _, econ, err := applyFusedSubmitEdits(candPath, "s0001", parentPath, parentSrc, []patch.EditOp{{Search: parentSrc, Replace: fullReplace}}, ""); err != nil || applied != 1 || from != "parent" || !strings.Contains(econ, "[PatchEconomy]") {
		t.Fatalf("expected whole-file echo with change applied + PatchEconomy warning, got applied=%d from=%q econ=%q err=%v", applied, from, econ, err)
	}

	// 4. Medium unchanged echo warns via PatchEconomy while applying atomically (>=1600 replace bytes).
	midSearch := strings.Join(lines[:70], "\n")
	midReplace := strings.Replace(midSearch, "k_10 = 10;", "k_10 = 77;", 1)
	applied, from, _, _, econ, err := applyFusedSubmitEdits(candPath, "s0001", parentPath, parentSrc, []patch.EditOp{{Search: midSearch, Replace: midReplace}}, "")
	if err != nil || applied != 1 || from != "parent" || !strings.Contains(econ, "[PatchEconomy]") {
		t.Fatalf("expected medium echo applied with PatchEconomy hint, got applied=%d from=%q econ=%q err=%v", applied, from, econ, err)
	}

	// 4. Dead num_stages-only edit on loop-free @triton.jit parent is rejected at 0 quota.
	pyParent := "@triton.jit\ndef _k(x, y):\n    tl.store(y, tl.load(x))\n\ndef run(x, y):\n    _k[(1,)](x, y, num_warps=4, num_stages=1)\n"
	pyParentPath := filepath.Join(dir, "s0002.py")
	pyCandPath := filepath.Join(dir, "kernel.py")
	if err := os.WriteFile(pyParentPath, []byte(pyParent), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, _, _, _, err := applyFusedSubmitEdits(pyCandPath, "s0002", pyParentPath, pyParent, []patch.EditOp{{Search: "num_stages=1", Replace: "num_stages=2"}}, ""); err == nil || !strings.Contains(err.Error(), "dead num_stages") || !strings.Contains(err.Error(), "0 quota") {
		t.Fatalf("expected dead num_stages fused edit rejected at 0 quota, got %v", err)
	}
}

func TestShardedWorkersOwnershipTeamDeltaAndAutoSynth(t *testing.T) {
	if os.Getenv("KARSI_VERIFY_BIN") == "" {
		if absV, err := filepath.Abs("../../target/release/karsi-verify"); err == nil {
			t.Setenv("KARSI_VERIFY_BIN", absV)
		}
	}
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "karsi-root")
	devIdx := 2700 + int(lifecycleDevice.Add(1))

	harnessSh := filepath.Join(dir, "harness.py")
	pyHarness := `#!/usr/bin/env python3
import json, re, sys
cmd = sys.argv[1]
src_path = sys.argv[2]
if cmd == "compile":
    open(sys.argv[3], "w").write(open(src_path).read())
    sys.exit(0)
if cmd == "check":
    sys.exit(0)
if cmd == "inspect":
    print(json.dumps({"available": True, "cases": [
        {"case": 1, "tensors": [{"name": "x", "shape": [16], "dtype": "float16", "numel": 16}]},
        {"case": 2, "tensors": [{"name": "x", "shape": [32], "dtype": "float16", "numel": 32}]},
        {"case": 3, "tensors": [{"name": "x", "shape": [256], "dtype": "float16", "numel": 256}]},
        {"case": 4, "tensors": [{"name": "x", "shape": [512], "dtype": "float16", "numel": 512}]},
    ]}))
    sys.exit(0)
if cmd == "bench":
    case_id = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    txt = open(src_path).read()
    # Router dispatches small (<=32) vs large (>32).
    if "BucketVariant0Model" in txt:
        val = 30.0 if case_id in (1, 2) else 35.0
    elif "MODE = 1" in txt:
        val = 30.0 if case_id in (1, 2) else 120.0
    elif "MODE = 2" in txt:
        val = 120.0 if case_id in (1, 2) else 35.0
    else:
        val = 100.0
    print(json.dumps([val, val, val, val]))
    sys.exit(0)
`
	if err := os.WriteFile(harnessSh, []byte(pyHarness), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{"python3", harnessSh, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{"python3", harnessSh, "check", "{source}"},
		BenchCmd:   []string{"python3", harnessSh, "bench", "{source}", "{case}"},
		InspectCmd: []string{"python3", harnessSh, "inspect", "{cases}"},
	})
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	ctrlPath := filepath.Join(dir, "baseline.py")
	ctrlSrc := "import torch\n\nMODE = 0\n\ndef _op(x):\n    return x\n\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return _op(x)\n"
	if err := os.WriteFile(ctrlPath, []byte(ctrlSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	cli := buildCLIForSearch(t)

	newSvc := func(wid string) *CampaignService {
		return &CampaignService{
			Root:      root,
			WorkerID:  wid,
			WorkerCmd: []string{cli, "campaign", "worker", "--root", root},
			Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
				return CampaignSpec{
					AdapterSpec: specPath,
					Optimize: OptimizeConfig{
						ControlPath:   a.Baseline,
						Cases:         []int{1, 2, 3, 4},
						TimingMode:    "warm",
						PairedProcs:   4,
						PairedSamples: 4,
						DeviceIndices: []int{devIdx},
						ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
					},
				}, []string{harnessSh, specPath}, nil
			},
			Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
				cfg := cs.Optimize
				cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
				cfg.Verifier = vc
				return cfg, func() {}, nil
			},
		}
	}

	svc0 := newSvc("")
	maxSubs := int64(12)
	if _, err := svc0.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "sharded-e2e",
		Baseline:       ctrlPath,
		Cases:          []int{1, 2, 3, 4},
		MaxSubmissions: &maxSubs,
	}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	campDir := filepath.Join(root, "sharded-e2e")
	manifest := BuildBucketShards([]CampaignCase{{Case: 1, BaselineUs: 100}, {Case: 2, BaselineUs: 100}, {Case: 3, BaselineUs: 100}, {Case: 4, BaselineUs: 100}}, nil, 2)
	if err := SaveBucketShards(campDir, manifest); err != nil {
		t.Fatal(err)
	}

	svc1 := newSvc("1")
	svc2 := newSvc("2")
	ws1 := filepath.Join(dir, "worker-1")
	ws2 := filepath.Join(dir, "worker-2")
	_ = os.MkdirAll(ws1, 0o755)
	_ = os.MkdirAll(ws2, 0o755)
	f1 := filepath.Join(ws1, "kernel.py")
	f2 := filepath.Join(ws2, "kernel.py")
	waitSec := 30

	// 1. Worker 1 cannot run quick exclusively on Worker 2's shard [3,4] (0 quota charged).
	if _, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "sharded-e2e",
		Path:     f1,
		Parent:   "root",
		Purpose:  "quick",
		Cases:    []int{3, 4},
		Edits:    []patch.EditOp{{Search: "MODE = 0", Replace: "MODE = 1"}},
	}); err == nil || !strings.Contains(err.Error(), "bucket ownership violation") {
		t.Fatalf("expected peer-only quick rejected by shard ownership, got %v", err)
	}

	// 2. Worker 1 omits cases on quick -> physically auto-scoped to [1,2], auto-promoted to score!
	raw1, err := svc1.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "sharded-e2e",
		Path:        f1,
		Parent:      "root",
		Purpose:     "quick",
		Family:      "small_decode_fast",
		AutoPromote: true,
		WaitSeconds: &waitSec,
		Edits:       []patch.EditOp{{Search: "MODE = 0", Replace: "MODE = 1"}},
	})
	if err != nil {
		t.Fatalf("Worker 1 submit: %v", err)
	}
	rep1 := raw1.(SubmissionReply)
	if rep1.Purpose != "score" || rep1.NextState == nil || !slices.Equal(rep1.NextState.OwnedBucketCases, []int{1, 2}) || rep1.NextState.OwnedBucketBestID == "" {
		t.Fatalf("expected Worker 1 shard [1 2] promoted & recorded, got state=%s purpose=%s reason=%q result=%s next=%+v", rep1.State, rep1.Purpose, rep1.Reason, string(rep1.Result), rep1.NextState)
	}

	// 3. Worker 2 submits complementary large-bucket winner [3,4] -> triggers automatic zero-LLM router synthesis mid-flight!
	raw2, err := svc2.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign:    "sharded-e2e",
		Path:        f2,
		Parent:      "root",
		Purpose:     "quick",
		Family:      "large_prefill_fast",
		AutoPromote: true,
		WaitSeconds: &waitSec,
		Edits:       []patch.EditOp{{Search: "MODE = 0", Replace: "MODE = 2"}},
	})
	if err != nil {
		t.Fatalf("Worker 2 submit: %v", err)
	}
	rep2 := raw2.(SubmissionReply)
	if rep2.NextState == nil || !slices.Equal(rep2.NextState.OwnedBucketCases, []int{3, 4}) || rep2.NextState.OwnedBucketBestID == "" {
		t.Fatalf("expected Worker 2 shard [3 4] best recorded, got %+v", rep2.NextState)
	}
	if len(rep2.NextState.TeamDelta) == 0 || !strings.Contains(strings.Join(rep2.NextState.TeamDelta, "\n"), "Keep optimizing your own shard") {
		t.Fatalf("expected shard-aware TeamBest message from Worker 1, got %+v", rep2.NextState.TeamDelta)
	}
	if rep2.NextState.AutoSynthesizedID == "" {
		t.Fatalf("expected complementary shard winners to auto-synthesize mid-flight, got %+v (hints=%v)", rep2.NextState, rep2.hints)
	}
	if _, ok := gateway.ReadRouteState(WorkerRouteStatePath(campDir, "1")); !ok {
		t.Fatalf("expected per-worker route_state-w1.json")
	}
	if _, ok := gateway.ReadRouteState(WorkerRouteStatePath(campDir, "2")); !ok {
		t.Fatalf("expected per-worker route_state-w2.json")
	}
}
