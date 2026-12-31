package search

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/synth"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestSynthesizeNativeBucketRouterCompilesPassesT0AndRoutesMonotonically(t *testing.T) {
	t.Parallel()
	cases := []int{1, 2, 3, 4}
	baselineUs := map[int]float64{1: 100.0, 2: 200.0, 3: 400.0, 4: 800.0}
	workloads := []adapter.WorkloadCase{
		{Case: 1, Axes: map[string]any{"n": 65536}, Tensors: []adapter.WorkloadTensor{{Name: "a", NumEl: 65536}}},
		{Case: 2, Axes: map[string]any{"n": 131072}, Tensors: []adapter.WorkloadTensor{{Name: "a", NumEl: 131072}}},
		{Case: 3, Axes: map[string]any{"n": 262144}, Tensors: []adapter.WorkloadTensor{{Name: "a", NumEl: 262144}}},
		{Case: 4, Axes: map[string]any{"n": 524288}, Tensors: []adapter.WorkloadTensor{{Name: "a", NumEl: 524288}}},
	}

	spSmall := `/* Specialist for small n */
#include <math.h>
#include <stddef.h>
#define TILE_UNROLL 2

static float eval_point(float a, float b) {
    return a * 1.5f + b * 0.75f + sinf(a);
}

void kernel_run(const float *a, const float *b, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = eval_point(a[i], b[i]);
    }
}
`
	spLarge := `/* Specialist for large n with conflicting macro and helper name */
#include <math.h>
#include <stddef.h>
#define TILE_UNROLL 4

static float eval_point(float a, float b) {
    return fmaf(a, 1.5f, b * 0.75f) + sinf(a);
}

void kernel_run(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + TILE_UNROLL <= n; i += TILE_UNROLL) {
        for (size_t u = 0; u < TILE_UNROLL; u++) {
            out[i + u] = eval_point(a[i + u], b[i + u]);
        }
    }
    for (; i < n; i++) {
        out[i] = eval_point(a[i], b[i]);
    }
}
`

	specialists := []synth.PythonSpecialist{
		{
			ID:              "sub-small",
			Source:          spSmall,
			NativeSignature: "sig-small",
			CaseLatenciesUs: map[int]float64{1: 50.0, 2: 100.0, 3: 420.0, 4: 850.0},
			GeomeanSpeedup:  1.35,
		},
		{
			ID:              "sub-large",
			Source:          spLarge,
			NativeSignature: "sig-large",
			CaseLatenciesUs: map[int]float64{1: 110.0, 2: 220.0, 3: 180.0, 4: 350.0},
			GeomeanSpeedup:  1.42,
		},
	}

	router, ok, err := synth.SynthesizeNativeBucketRouter(".c", cases, baselineUs, workloads, specialists)
	if err != nil || !ok {
		t.Fatalf("expected native router synthesis to succeed, ok=%v err=%v", ok, err)
	}
	if len(router.SelectedIDs) != 2 {
		t.Fatalf("expected 2 selected specialists, got %v", router.SelectedIDs)
	}
	if router.CaseToVariantID[1] != "sub-small" || router.CaseToVariantID[4] != "sub-large" {
		t.Fatalf("unexpected routing table: %+v", router.CaseToVariantID)
	}
	if router.ExpectedGeomean <= 0 || router.BestSingleID == "" || router.BestSingleGeo <= 0 || router.GainOverSingle <= 0 {
		t.Fatalf("native router must populate ExpectedGeomean/BestSingle*/GainOverSingle, got %+v", router)
	}
	if !strings.Contains(router.Source, "if ((long long)(n) <= 196608LL)") {
		t.Fatalf("expected monotonic midpoint threshold 196608LL in synthesized C source:\n%s", router.Source)
	}

	// Must pass real Rust T0 karsi-verify lint kernel.
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer vc.Close()
	lrep, err := vc.LintKernel(router.Source, nil)
	if err != nil || !lrep.Passed {
		t.Fatalf("synthesized C router failed T0 lint: err=%v rep=%+v\nsrc:\n%s", err, lrep, router.Source)
	}

	// Must compile cleanly with system C compiler alongside examples/c_cpu_adapter/harness.c and pass real check!
	t.Run("compile_and_check_with_cc", func(t *testing.T) {
		ccPath, lookErr := exec.LookPath("cc")
		if lookErr != nil {
			t.Fatalf("C compiler (cc) not available: %v", lookErr)
		}
		tmp := t.TempDir()
		routerFile := filepath.Join(tmp, "router.c")
		if err := os.WriteFile(routerFile, []byte(router.Source), 0o644); err != nil {
			t.Fatal(err)
		}
		harnessC := filepath.Join("..", "..", "examples", "c_cpu_adapter", "harness.c")
		refC := filepath.Join("..", "..", "examples", "c_cpu_adapter", "reference.c")
		binPath := filepath.Join(tmp, "router_bin")
		refBin := filepath.Join(tmp, "ref_bin")

		if out, cerr := exec.Command(ccPath, "-O2", refC, "-lm", "-o", refBin).CombinedOutput(); cerr != nil {
			t.Fatalf("compile reference.c: %v (%s)", cerr, out)
		}
		if out, cerr := exec.Command(ccPath, "-O2", harnessC, routerFile, "-lm", "-o", binPath).CombinedOutput(); cerr != nil {
			t.Fatalf("compile synthesized C router with harness.c: %v (%s)\nsrc:\n%s", cerr, out, router.Source)
		}
		if out, rerr := exec.Command(refBin, "--cases", "1,4", "--mode", "public", "--seed", "20260101", "--ref-dir", tmp).CombinedOutput(); rerr != nil {
			t.Fatalf("run reference_multi_cmd: %v (%s)", rerr, out)
		}
		for _, tc := range []struct {
			cid  string
			seed string
			ref  string
		}{
			{"1", "20260102", filepath.Join(tmp, "ref_case_1_public_seed_20260102.bin")},
			{"4", "20260105", filepath.Join(tmp, "ref_case_4_public_seed_20260105.bin")},
		} {
			if out, kerr := exec.Command(binPath, "--mode", "check", "--case", tc.cid, "--seed", tc.seed, "--ref", tc.ref).CombinedOutput(); kerr != nil {
				t.Fatalf("synthesized C router failed real check on case %s: %v (%s)", tc.cid, kerr, out)
			}
		}
	})

	// Saw-tooth alternating assignments (1->A, 2->B, 3->A, 4->B = 4 regimes > 3) must be rejected.
	sawTooth := []synth.PythonSpecialist{
		{ID: "A", Source: spSmall, NativeSignature: "s1", CaseLatenciesUs: map[int]float64{1: 50, 2: 250, 3: 150, 4: 900}},
		{ID: "B", Source: spLarge, NativeSignature: "s2", CaseLatenciesUs: map[int]float64{1: 120, 2: 90, 3: 450, 4: 300}},
	}
	if _, okSaw, _ := synth.SynthesizeNativeBucketRouter(".c", cases, baselineUs, workloads, sawTooth); okSaw {
		t.Fatalf("expected saw-tooth 4-regime native router to be rejected")
	}
}

func TestInspectOncePersistsSchedulerJobReceipt(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	db, err := store.Open(filepath.Join(tmp, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	cfg := OptimizeConfig{
		Cases:         []int{1, 2},
		DeviceIndices: []int{991},
		Adapter:       &adapter.Runner{BridgeCmd: []string{"/bin/sh", "-c", `echo '{"cases":[{"case":1,"tensors":[{"name":"x","numel":1024}]}]}'`}},
	}
	campDir := filepath.Join(tmp, "camp-1")
	if err := os.MkdirAll(campDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := inspectOnce(ctx, db, "camp-1", cfg, campDir); err != nil {
		t.Fatalf("inspectOnce: %v", err)
	}
	jobs, err := db.ListSchedulerJobs(ctx, "camp-1", 10)
	if err != nil || len(jobs) != 1 || jobs[0].State != "SUCCEEDED" {
		t.Fatalf("expected 1 SUCCEEDED scheduler_jobs receipt for inspectOnce, got %+v (err=%v)", jobs, err)
	}
	var wl adapter.WorkloadReport
	raw, err := os.ReadFile(filepath.Join(campDir, "workloads.json"))
	if err != nil || json.Unmarshal(raw, &wl) != nil {
		t.Fatalf("expected workloads.json written, err=%v", err)
	}
}

func TestCampaignScoreRunsDdminFaultIsolationOnMultiHunkCheckFailure(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	ctrl := filepath.Join(tmp, "ctrl.txt")
	if err := os.WriteFile(ctrl, []byte(wideParent), 0o644); err != nil {
		t.Fatal(err)
	}
	ar := shellAdapter(t, tmp, `cp "$1" "$2"`, `if grep -q gamma=1 "$1"; then echo "mismatch at 7" >&2; exit 1; fi`, benchUs("us=100;"))
	root := filepath.Join(tmp, "campaigns")
	svc := &CampaignService{
		Root:      root,
		WorkerCmd: idleWorkerCmd,
		MaxWait:   1,
		Prepare: func(tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:   ctrl,
					Cases:         []int{1},
					SkipT0:        true,
					PairedProcs:   2,
					PairedSamples: 4,
					TimingMode:    "warm",
					DdminMaxTests: 8,
					DeviceIndices: []int{1000 + int(lifecycleDevice.Add(1))},
				},
			}, []string{ctrl}, nil
		},
		Connect: func(sp CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := sp.Optimize
			cfg.Adapter = ar
			cfg.Verifier = searchVerifier(t)
			return cfg, func() {}, nil
		},
	}
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "ddmin-camp"}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	candPath := filepath.Join(tmp, "bad-cand.txt")
	if err := os.WriteFile(candPath, []byte(strings.ReplaceAll(wideParent, "=0", "=1")), 0o644); err != nil {
		t.Fatal(err)
	}
	subRaw, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "ddmin-camp",
		Path:     candPath,
		Parent:   "root",
		Purpose:  campaign.PurposeScore,
		Family:   "tiling",
	})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	if err := svc.Worker(ctx, "ddmin-camp", "job-ddmin"); err != nil {
		t.Fatalf("Worker: %v", err)
	}
	resRaw, err := svc.Result(ctx, tools.CampaignResultArgs{
		Campaign:   "ddmin-camp",
		Submission: subRaw.(SubmissionReply).ID,
	})
	if err != nil {
		t.Fatalf("Result: %v", err)
	}
	b, _ := json.Marshal(resRaw)
	text := string(b)
	if !strings.Contains(text, "fault isolation: 1 of 4 changes") || !strings.Contains(text, "+gamma=1") {
		t.Fatalf("expected ddmin fault isolation pinpointing +gamma=1 in campaign score result:\n%s", text)
	}
}
