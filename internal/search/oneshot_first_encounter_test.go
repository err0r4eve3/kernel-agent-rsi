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
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestFirstScreenJudgeContractShownAndLegacyOmitted(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	base := filepath.Join(root, "ref.py")
	if err := os.WriteFile(base, []byte("import torch\ndef run(x):\n    return x * 2\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{
		Root:      root,
		WorkerCmd: []string{"/usr/bin/true"},
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath: base,
					Cases:       []int{1},
					SkipT0:      true,
					MemoryRoot:  "none",
					ArchSpec:    &verify.ArchSpec{Name: "cuda-test"},
				},
			}, []string{base}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{}
			return cfg, func() {}, nil
		},
	}

	// 1. Legacy adapter (no judge_contract in workloads.json) omits judge_contract cleanly.
	if _, err := svc.Start(context.Background(), tools.CampaignStartArgs{Campaign: "legacy-camp", Baseline: base, Cases: []int{1}}); err != nil {
		t.Fatalf("start legacy: %v", err)
	}
	wlLegacy := adapter.WorkloadReport{
		Available: true,
		Cases: []adapter.WorkloadCase{{
			Case:    1,
			Tensors: []adapter.WorkloadTensor{{Name: "x", DType: "bfloat16", Shape: []int64{4, 128}, NumEl: 512}},
		}},
	}
	rawLegacy, _ := json.Marshal(wlLegacy)
	if err := os.WriteFile(filepath.Join(root, "legacy-camp", "workloads.json"), rawLegacy, 0o644); err != nil {
		t.Fatal(err)
	}
	vLegacy, err := svc.Next(context.Background(), tools.CampaignNextArgs{Campaign: "legacy-camp"})
	if err != nil {
		t.Fatalf("next legacy: %v", err)
	}
	nvLegacy := vLegacy.(CampaignNextView)
	if len(nvLegacy.JudgeContract) != 0 {
		t.Fatalf("expected legacy adapter to omit JudgeContract, got %v", nvLegacy.JudgeContract)
	}

	// 2. Adapter emitting judge_contract surfaces outputs, tolerances, adversarial checks, and BF16 probe.
	if _, err := svc.Start(context.Background(), tools.CampaignStartArgs{Campaign: "contract-camp", Baseline: base, Cases: []int{1}}); err != nil {
		t.Fatalf("start contract: %v", err)
	}
	wlContract := adapter.WorkloadReport{
		Available: true,
		Cases:     wlLegacy.Cases,
		JudgeContract: &adapter.JudgeContract{
			Outputs:           []adapter.JudgeContractOutput{{Name: "out0", DType: "bfloat16", Shape: []int64{4, 128}, Case: 1}},
			Tolerances:        []string{"bfloat16: atol=0.01, rtol=0.01 + fp64 certified interval"},
			AdversarialChecks: []string{"query_A_and_B", "strided_nan_gap", "prime_tail_micro_view"},
			PrecisionProbe: &adapter.JudgePrecisionProbe{
				HasMatmul:           true,
				MatmulOps:           2,
				CertifiedGateActive: true,
				SingleBF16:          "fail",
				SingleBF16Detail:    "35.2% elements outside certified interval",
				DualBF16:            "pass",
				DualBF16Detail:      "pass",
			},
		},
	}
	rawContract, _ := json.Marshal(wlContract)
	if err := os.WriteFile(filepath.Join(root, "contract-camp", "workloads.json"), rawContract, 0o644); err != nil {
		t.Fatal(err)
	}
	vContract, err := svc.Next(context.Background(), tools.CampaignNextArgs{Campaign: "contract-camp"})
	if err != nil {
		t.Fatalf("next contract: %v", err)
	}
	joined := strings.Join(vContract.(CampaignNextView).JudgeContract, "\n")
	for _, want := range []string{
		"out0 bfloat16[4 128] (case 1)",
		"atol=0.01, rtol=0.01 + fp64 certified interval",
		"strided_nan_gap",
		"single_bf16=fail (35.2% elements outside certified interval)",
		"dual_bf16=pass",
	} {
		if !strings.Contains(joined, want) {
			t.Fatalf("JudgeContract missing %q:\n%s", want, joined)
		}
	}
}

func TestSubmitAutofixesTritonModuleConstexprAndPersistsToFileAndLedger(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Skipf("karsi-verify unavailable: %v", err)
	}
	defer vc.Close()

	root := t.TempDir()
	base := filepath.Join(root, "ref.py")
	baseSrc := "import torch\ndef forward(x):\n    return x * 2\n"
	if err := os.WriteFile(base, []byte(baseSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{
		Root:      root,
		WorkerCmd: []string{"/usr/bin/true"},
		FastWait:  -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath: base,
					Cases:       []int{1},
					MemoryRoot:  "none",
					ArchSpec:    &verify.ArchSpec{Name: "cuda-test"},
					LintPolicy:  &verify.PreflightPolicy{Language: "triton"},
				},
			}, []string{base}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}
	if _, err := svc.Start(context.Background(), tools.CampaignStartArgs{Campaign: "autofix-camp", Baseline: base, Cases: []int{1}}); err != nil {
		t.Fatalf("start: %v", err)
	}

	// Candidate whose sole T0 errors are module-scope constexpr bugs.
	candPath := filepath.Join(root, "work_kernel.py")
	candSrc := strings.Join([]string{
		"import torch",
		"import triton",
		"import triton.language as tl",
		"",
		"BLOCK_M: tl.constexpr = 64  # tile rows",
		"SCALE = 0.5",
		"",
		"@triton.jit",
		"def _k(x_ptr, y_ptr, n_elements):",
		"    offs = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)",
		"    mask = offs < n_elements",
		"    x = tl.load(x_ptr + offs, mask=mask, other=0.0)",
		"    tl.store(y_ptr + offs, x * SCALE, mask=mask)",
		"",
		"def forward(x):",
		"    y = torch.empty_like(x)",
		"    _k[(1,)](x, y, x.numel())",
		"    return y",
		"",
	}, "\n")
	if err := os.WriteFile(candPath, []byte(candSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	waitZero := 0
	rawRep, err := svc.Submit(context.Background(), tools.CampaignSubmitArgs{
		Campaign:    "autofix-camp",
		Path:        candPath,
		Parent:      "root",
		Purpose:     campaign.PurposeQuick,
		WaitSeconds: &waitZero,
	})
	if err != nil {
		t.Fatalf("submit: %v", err)
	}
	rep := rawRep.(SubmissionReply)
	if len(rep.Autofix) != 2 {
		t.Fatalf("expected 2 autofix actions in receipt, got %+v", rep.Autofix)
	}
	if rep.Autofix[0].Line != 5 || !strings.Contains(rep.Autofix[0].After, "BLOCK_M = tl.constexpr(64)") {
		t.Fatalf("unexpected autofix[0]: %+v", rep.Autofix[0])
	}
	if rep.Autofix[1].Line != 6 || !strings.Contains(rep.Autofix[1].After, "SCALE = tl.constexpr(0.5)") {
		t.Fatalf("unexpected autofix[1]: %+v", rep.Autofix[1])
	}

	// 1. Working file on disk was updated with the repaired source.
	onDisk, err := os.ReadFile(candPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(onDisk), "BLOCK_M = tl.constexpr(64)  # tile rows") ||
		!strings.Contains(string(onDisk), "SCALE = tl.constexpr(0.5)") {
		t.Fatalf("working file was not rewritten:\n%s", string(onDisk))
	}

	// 2. Ledger recorded the repaired source SHA (not the broken original).
	if rep.SourceSHA256 != hashContent(string(onDisk)) {
		t.Fatalf("ledger source SHA %s != repaired file SHA %s", rep.SourceSHA256, hashContent(string(onDisk)))
	}

	// 3. Candidate with an unrelated T0 error (banned import os) must NOT be rewritten.
	badPath := filepath.Join(root, "bad_kernel.py")
	badSrc := "import os\n" + candSrc
	if err := os.WriteFile(badPath, []byte(badSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	rawBad, err := svc.Submit(context.Background(), tools.CampaignSubmitArgs{
		Campaign:    "autofix-camp",
		Path:        badPath,
		Parent:      "root",
		Purpose:     campaign.PurposeQuick,
		WaitSeconds: &waitZero,
	})
	if err != nil {
		t.Fatalf("submit bad: %v", err)
	}
	if len(rawBad.(SubmissionReply).Autofix) != 0 {
		t.Fatalf("expected no autofix when other T0 errors exist, got %+v", rawBad.(SubmissionReply).Autofix)
	}
	badDisk, _ := os.ReadFile(badPath)
	if string(badDisk) != badSrc {
		t.Fatalf("bad candidate file should not have been modified")
	}
}

func TestReplayHistoricalModuleConstexprBlobs(t *testing.T) {
	blobsDir := filepath.Join("..", "..", ".karsi", "dataset", "public", "blobs", "sha256")
	if _, err := os.Stat(blobsDir); err != nil {
		// Try main checkout dataset when running inside a git worktree (.claude/worktrees/<name>/internal/search).
		blobsDir = filepath.Join("..", "..", "..", "..", "..", ".karsi", "dataset", "public", "blobs", "sha256")
		if _, err2 := os.Stat(blobsDir); err2 != nil {
			t.Skip("public dataset blobs not present locally")
		}
	}
	vc, err := verify.NewClient("")
	if err != nil {
		t.Skipf("karsi-verify unavailable: %v", err)
	}
	defer vc.Close()

	shas := []string{
		"38208d3b68b389c573fa9fcc75961cef6872a558a455af82888842adb4e984be",
		"d942bd479a79678806cccba6f3427742982480fd3b620ce94c83a9780fac6e2c",
		"5add579d3378d8b478fe12c9c14c10490bd32d4c021dcab90451ce719763cdda",
		"1c2f06f306dbe1b7e7aa7780a6d1a3e428d2633d784d4cf04f23473a356beebd",
		"9934f77a471d3054aa5ff0fd14527781093ac6f20c0d57d1d59ffdc3b96ec419",
		"c12ed2fa241cc52a938366c851fdfb3b94dd027a439fc0b820e995848c0930c1",
		"d52dae05e12ff51a3906f69fec8f3a3cdcf373d4e091b3695104211c50c94efc",
		"c74f6f6e55fa47dd0432ac2119168dac779c8305edaf0e6196fa51e7c3466ed2",
	}
	pol := &verify.PreflightPolicy{Language: "triton"}
	repaired, eligible := 0, 0
	for _, sha := range shas {
		p := filepath.Join(blobsDir, sha[:2], sha+".py")
		b, err := os.ReadFile(p)
		if err != nil {
			p = filepath.Join(blobsDir, sha[:2], sha)
			b, err = os.ReadFile(p)
		}
		if err != nil {
			p = filepath.Join(blobsDir, sha+".py")
			b, err = os.ReadFile(p)
		}
		if err != nil {
			continue
		}
		r1 := tools.LintAndCheckPatch(vc, tools.LintPatchRequest{
			FilePath:        "cand.py",
			CandidateSource: string(b),
			AllowWholeFile:  true,
			Policy:          pol,
		})
		onlyConst := len(r1.Errors) > 0
		for _, d := range r1.Errors {
			if !patch.IsTritonModuleConstexprDiag(d) {
				onlyConst = false
			}
		}
		if !onlyConst {
			continue
		}
		eligible++
		fx := patch.FixTritonModuleConstexpr(string(b), r1.Errors)
		if !fx.Changed {
			t.Errorf("historical blob %s had only module-constexpr errors %+v, but FixTritonModuleConstexpr made no change", sha[:12], r1.Errors)
			continue
		}
		r2 := tools.LintAndCheckPatch(vc, tools.LintPatchRequest{
			FilePath:        "cand.py",
			CandidateSource: fx.Source,
			AllowWholeFile:  true,
			Policy:          pol,
		})
		if len(r2.Errors) != 0 {
			t.Errorf("historical blob %s still failed T0 after autofix %+v: %+v", sha[:12], fx.Actions, r2.Errors)
			continue
		}
		repaired++
		t.Logf("repaired %s: %+v", sha[:12], fx.Actions)
	}
	if eligible == 0 {
		t.Skip("no matching historical blobs found")
	}
	t.Logf("historical module-constexpr replay: repaired %d/%d", repaired, eligible)
}
