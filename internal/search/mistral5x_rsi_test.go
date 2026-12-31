package search

import (
	"context"
	"database/sql"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/synth"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestLockWaitExcludedFromSlowFailureFriction(t *testing.T) {
	t0 := time.Date(2026, 12, 29, 20, 25, 0, 0, time.UTC)
	// Reproduces neon-5x-q8-mmvq-s0001: 242s total wall-clock elapsed, of which 234s was cross-process
	// GPULockWaitMillis on a shared N260 (net evaluation = 8s < 15s slowFailure threshold).
	lockWaited := store.Submission{
		ID:                "neon-5x-q8-mmvq-s0001",
		CampaignID:        "neon-5x-q8-mmvq",
		Seq:               1,
		Purpose:           campaign.PurposeQuick,
		State:             store.SubmissionDone,
		StartedAt:         t0.Format(time.RFC3339Nano),
		FinishedAt:        t0.Add(242 * time.Second).Format(time.RFC3339Nano),
		GPULockWaitMillis: 234_000,
		ResultJSON:        `{"verdict":"FAIL_CHECK","stage":"T1_MICRO","errors":["micro check failed"]}`,
	}
	if got := submissionFrictions([]store.Submission{lockWaited}, lockWaited); len(got) != 0 {
		t.Fatalf("expected 0 slow-failure frictions when net eval time is 8s (234s lock wait), got %+v", got)
	}

	// Genuine slow T1_MICRO failure (20s net evaluation, 0s lock wait) MUST still emit slow-failure.
	genuineSlow := lockWaited
	genuineSlow.ID = "neon-5x-q8-mmvq-s0002"
	genuineSlow.GPULockWaitMillis = 0
	genuineSlow.FinishedAt = t0.Add(20 * time.Second).Format(time.RFC3339Nano)
	gotSlow := submissionFrictions([]store.Submission{genuineSlow}, genuineSlow)
	if len(gotSlow) != 1 || !strings.HasPrefix(gotSlow[0].Signature, "slow-failure:") {
		t.Fatalf("expected slow-failure friction on 20s net failure, got %+v", gotSlow)
	}
}

func TestSynthesizeNativeMultiAxisQ8MMVQAndCompileCPlusPlusNamespaces(t *testing.T) {
	// Reproduces neon-5x-q8-mmvq (+5.94% synthesis headroom across s0006 and s0009):
	// Entry signature has 3 integer parameters (n_mats, K, ncols_dst) where n_mats=3 and K=3072
	// are identical across Cases 1,3,4,5,6 while ncols_dst (3rd integer arg!) separates regimes,
	// AND both specialists define identical top-level structs (block_q8_0, Q8GroupArgs).
	spSmall := `
#include <stdint.h>
struct block_q8_0 { uint16_t d; int8_t qs[32]; };
struct Q8GroupArgs { const void* x[4]; float* dst[4]; int n_mats; };
static inline float helper_scale(int x) { return (float)x * 1.0f; }
void launch_q8_0_mmvq_xcore(
    const void* const* h_x_ptrs,
    const int* h_nrows,
    float* const* h_dst_ptrs,
    const void* vy_q8_1,
    int n_mats, int K, int ncols_dst
) {
    (void)h_x_ptrs; (void)h_nrows; (void)vy_q8_1; (void)n_mats; (void)K;
    h_dst_ptrs[0][0] = helper_scale(ncols_dst) + 10.0f;
}
`
	spLarge := `
#include <stdint.h>
struct block_q8_0 { uint16_t d; int8_t qs[32]; };
struct Q8GroupArgs { const void* x[4]; float* dst[4]; int n_mats; };
static inline float helper_scale(int x) { return (float)x * 2.0f; }
void launch_q8_0_mmvq_xcore(
    const void* const* h_x_ptrs,
    const int* h_nrows,
    float* const* h_dst_ptrs,
    const void* vy_q8_1,
    int n_mats, int K, int ncols_dst
) {
    (void)h_x_ptrs; (void)h_nrows; (void)vy_q8_1; (void)n_mats; (void)K;
    h_dst_ptrs[0][0] = helper_scale(ncols_dst) + 20.0f;
}
`
	cases := []int{1, 2, 3, 4, 5, 6}
	baseUs := map[int]float64{1: 113.28, 2: 363.78, 3: 145.66, 4: 5198.34, 5: 6872.58, 6: 13424.90}
	workloads := []adapter.WorkloadCase{
		{Case: 1, Axes: map[string]any{"n_mats": 3, "K": 3072, "ncols_dst": 1}},
		{Case: 2, Axes: map[string]any{"n_mats": 1, "K": 3072, "ncols_dst": 1}},
		{Case: 3, Axes: map[string]any{"n_mats": 3, "K": 3072, "ncols_dst": 2}},
		{Case: 4, Axes: map[string]any{"n_mats": 3, "K": 3072, "ncols_dst": 6}},
		{Case: 5, Axes: map[string]any{"n_mats": 3, "K": 3072, "ncols_dst": 8}},
		{Case: 6, Axes: map[string]any{"n_mats": 3, "K": 3072, "ncols_dst": 16}},
	}
	specs := []synth.PythonSpecialist{
		{
			ID:              "neon-5x-q8-mmvq-s0009",
			Source:          spSmall,
			NativeSignature: "sig-s0009",
			CaseLatenciesUs: map[int]float64{1: 98.05, 2: 339.33, 3: 145.54, 4: 489.60, 5: 487.94, 6: 962.69},
		},
		{
			ID:              "neon-5x-q8-mmvq-s0006",
			Source:          spLarge,
			NativeSignature: "sig-s0006",
			CaseLatenciesUs: map[int]float64{1: 120.00, 2: 390.00, 3: 155.00, 4: 378.20, 5: 437.80, 6: 861.80},
		},
	}

	router, ok, err := synth.SynthesizeNativeBucketRouter(".cu", cases, baseUs, workloads, specs)
	if err != nil || !ok {
		t.Fatalf("expected multi-axis native router synthesis to succeed on ncols_dst, ok=%v err=%v", ok, err)
	}
	if !strings.Contains(router.Source, "(long long)(ncols_dst)") || !strings.Contains(router.Source, "namespace _karsi_ns0") {
		t.Fatalf("expected ncols_dst predicate and C++ namespace isolation in synthesized router:\n%s", router.Source)
	}
	if router.ExpectedGeomean <= 3.90 {
		t.Fatalf("expected synthesized geomean ~3.925x (>3.705x single best), got %.4fx", router.ExpectedGeomean)
	}

	// Verify the synthesized C++ router passes T0 MACA lint AND compiles & dispatches cleanly under real host C++ compiler!
	vc, verr := verify.NewClient("")
	if verr != nil {
		t.Fatalf("verify.NewClient: %v", verr)
	}
	defer vc.Close()
	w64 := uint64(64)
	hb := true
	pol := verify.PreflightPolicy{Language: "maca", TargetBackend: "maca", TargetWarpSize: &w64, HarnessBoundary: &hb}
	lintRep, lerr := vc.LintKernel(router.Source, &pol)
	if lerr != nil || !lintRep.Passed {
		t.Fatalf("synthesized native router failed T0 MACA lint: err=%v rep=%+v", lerr, lintRep)
	}

	if cxx, lookErr := exec.LookPath("c++"); lookErr == nil {
		dir := t.TempDir()
		harnessCPP := router.Source + `
#include <cassert>
int main() {
    float out = 0.0f;
    float* outs[1] = {&out};
    launch_q8_0_mmvq_xcore(nullptr, nullptr, outs, nullptr, 3, 3072, 2);
    assert(out == 12.0f); // specialist s0009 (ncols_dst <= 4)
    launch_q8_0_mmvq_xcore(nullptr, nullptr, outs, nullptr, 3, 3072, 8);
    assert(out == 36.0f); // specialist s0006 (ncols_dst > 4)
    return 0;
}
`
		srcPath := filepath.Join(dir, "router_test.cpp")
		binPath := filepath.Join(dir, "router_test")
		if err := os.WriteFile(srcPath, []byte(harnessCPP), 0o644); err != nil {
			t.Fatal(err)
		}
		if out, cerr := exec.Command(cxx, "-std=c++17", "-Werror", srcPath, "-o", binPath).CombinedOutput(); cerr != nil {
			t.Fatalf("host C++ compile failed despite namespace isolation: %v\n%s", cerr, string(out))
		}
		if out, rerr := exec.Command(binPath).CombinedOutput(); rerr != nil {
			t.Fatalf("compiled router binary failed dispatch assertions: %v\n%s", rerr, string(out))
		}
	}
}

func TestMACARedlinesAdvertiseKP40MatrixCoreAndMaskedKVNaNRule(t *testing.T) {
	w64 := uint64(64)
	lines := buildT0Redlines(OptimizeConfig{
		ControlPath: "baseline.cu",
		ArchSpec:    &verify.ArchSpec{Name: "xcore1020"},
		LintPolicy:  &verify.PreflightPolicy{Language: "maca", TargetBackend: "maca", TargetWarpSize: &w64},
	})
	joined := strings.Join(lines, "\n")
	for _, want := range []string{"[KP40]", "__builtin_mxc_mma_16x16x16", "__mckl_sdot4", "0.0 * NaN"} {
		if !strings.Contains(joined, want) {
			t.Fatalf("expected MACA T0 redlines to contain %q, got:\n%s", want, joined)
		}
	}
}

func TestPreFinishQuickBeatsExistingChampionAndTailDirectScoreUpgrade(t *testing.T) {
	dir := t.TempDir()
	svc, base := newLongEffTestService(t, dir, `
def eval_latency_for_case(src, c):
    if "CAND_TAIL_7X" in src:
        return 14.0
    if "CAND_TOP_6X" in src:
        return 16.5
    if "CAND_MID_4X" in src:
        return 25.0
    return 100.0
`)
	ctx := context.Background()
	zero := 0
	srcBytes, err := os.ReadFile(base)
	if err != nil {
		t.Fatal(err)
	}
	writeCand := func(name, tag string) string {
		p := filepath.Join(dir, name)
		body := strings.ReplaceAll(string(srcBytes), "return x\n", "return x + 0  # "+tag+"\n") + "\n" + tag + " = 1\n"
		if werr := os.WriteFile(p, []byte(body), 0o644); werr != nil {
			t.Fatal(werr)
		}
		return p
	}
	candMid := writeCand("mid.py", "CAND_MID_4X")
	candTop := writeCand("top.py", "CAND_TOP_6X")
	candTail := writeCand("tail.py", "CAND_TAIL_7X")

	// Part A: Tight tail GPU budget ([fastestScore, fastestScore + fastestQuick)) auto-upgrades
	// purpose="quick" (auto_promote=true) directly to purpose="score".
	maxSubs := int64(10)
	maxGPU := int64(100)
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "c-tail-direct",
		Baseline:       base,
		MaxSubmissions: &maxSubs,
		MaxGPUSeconds:  &maxGPU,
	}); err != nil {
		t.Fatalf("Start: %v", err)
	}
	rMid, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-tail-direct", Path: candMid, Parent: "root", Purpose: campaign.PurposeScore,
		Family: "vec4", Hypothesis: "4x mid", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	midID := rMid.(SubmissionReply).ID
	if err := svc.Worker(ctx, "c-tail-direct", activeQueueJobID(t, svc.Root, "c-tail-direct")); err != nil {
		t.Fatal(err)
	}
	rQuick, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-tail-direct", Path: candTop, Parent: midID, Purpose: campaign.PurposeQuick,
		Family: "worklist", Hypothesis: "6x quick", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	quickID := rQuick.(SubmissionReply).ID
	if err := svc.Worker(ctx, "c-tail-direct", activeQueueJobID(t, svc.Root, "c-tail-direct")); err != nil {
		t.Fatal(err)
	}

	// Set fastestScore=20s, fastestQuick=12s, used GPU=75s of 100s -> 25s left (in [20s, 32s)).
	db, err := store.Open(filepath.Join(svc.Root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	tBase := time.Now().UTC().Add(-60 * time.Second)
	err = db.WithTx(ctx, func(conn *sql.Conn) error {
		if _, e := conn.ExecContext(ctx,
			`UPDATE campaign_submissions SET gpu_ms = 55000, started_at = ?, finished_at = ? WHERE id = ?`,
			tBase.Format(time.RFC3339Nano), tBase.Add(20*time.Second).Format(time.RFC3339Nano), midID); e != nil {
			return e
		}
		_, e := conn.ExecContext(ctx,
			`UPDATE campaign_submissions SET gpu_ms = 20000, started_at = ?, finished_at = ? WHERE id = ?`,
			tBase.Add(25*time.Second).Format(time.RFC3339Nano), tBase.Add(37*time.Second).Format(time.RFC3339Nano), quickID)
		return e
	})
	_ = db.Close()
	if err != nil {
		t.Fatal(err)
	}

	rawTail, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-tail-direct", Path: candTail, Parent: midID, Purpose: campaign.PurposeQuick,
		AutoPromote: true, Family: "tail_direct", Hypothesis: "7x tight tail", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatalf("Submit tail auto_promote quick: %v", err)
	}
	tailRep := rawTail.(SubmissionReply)
	if tailRep.Purpose != campaign.PurposeScore {
		t.Fatalf("expected tight-tail auto_promote quick to upgrade directly to purpose=score, got purpose=%q", tailRep.Purpose)
	}

	// Part B: tryPreFinishBestQuickPromote rescues an unpromoted quick winner (6.0x) EVEN WHEN an
	// earlier score champion (4.0x) was already accepted (reproducing neon-5x-mxfp4-moe-s0011 > s0010)!
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign:       "c-prefinish-rescue",
		Baseline:       base,
		MaxSubmissions: &maxSubs,
	}); err != nil {
		t.Fatalf("Start rescue: %v", err)
	}
	rMid2, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-prefinish-rescue", Path: candMid, Parent: "root", Purpose: campaign.PurposeScore,
		Family: "vec4", Hypothesis: "4x mid", WaitSeconds: &zero,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(ctx, "c-prefinish-rescue", activeQueueJobID(t, svc.Root, "c-prefinish-rescue")); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-prefinish-rescue", Path: candTop, Parent: rMid2.(SubmissionReply).ID, Purpose: campaign.PurposeQuick,
		Family: "worklist", Hypothesis: "6x unpromoted quick", WaitSeconds: &zero,
	}); err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(ctx, "c-prefinish-rescue", activeQueueJobID(t, svc.Root, "c-prefinish-rescue")); err != nil {
		t.Fatal(err)
	}

	svc.MaxWait = 1
	for range 2 {
		_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c-prefinish-rescue"})
		if err := svc.Worker(ctx, "c-prefinish-rescue", activeQueueJobID(t, svc.Root, "c-prefinish-rescue")); err != nil {
			t.Fatal(err)
		}
	}
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "c-prefinish-rescue"})
	if err != nil {
		t.Fatalf("Finish rescue: %v", err)
	}
	finRep := finRaw.(CampaignReport)
	if finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected CONFIRMED champion after Finish rescue, got %+v", finRep.Champion)
	}
	if finRep.Champion.GainPct < 80.0 {
		t.Fatalf("expected Finish to auto-promote and confirm ~6x (83.5%%) quick winner over 4x (75%%) old score, got %.2f%% (%+v)", finRep.Champion.GainPct, finRep.Champion)
	}
}
