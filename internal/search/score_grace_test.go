package search

import (
	"database/sql"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

func activeQueueJobID(t *testing.T, root, camp string) string {
	t.Helper()
	q, err := queue.Open(filepath.Join(root, camp, "queue"))
	if err != nil {
		t.Fatal(err)
	}
	st, err := q.Tick()
	if err != nil {
		t.Fatal(err)
	}
	for i := len(st.Jobs) - 1; i >= 0; i-- {
		if st.Jobs[i].State == queue.StateRunning || st.Jobs[i].State == queue.StateQueued {
			return st.Jobs[i].ID
		}
	}
	return "job-manual"
}

func TestInFlightAutoPromoteAndPreFinishQuickSurviveWallExpiry(t *testing.T) {
	dir := t.TempDir()
	slowCounterFile := filepath.Join(dir, "slow_calls.cnt")
	// newLongEffTestService runs SearchResidentT2=true: the first 2 resident calls for SLOW_SCORE_WIN
	// are T1 quick (cases 1, 2), and calls 3..8 are the 3-pair T2 score evaluation. Persisting the call
	// counter on disk survives any worker restart, and sleeping 0.18s on calls >= 3 lets T1 quick finish
	// inside budget while T2 score (~1.1s) deterministically crosses the remaining 750ms wall-clock deadline.
	svc, base := newLongEffTestService(t, dir, `
import os, time
_cnt_path = `+strconv.Quote(slowCounterFile)+`
def _inc_slow():
    n = 0
    if os.path.exists(_cnt_path):
        try:
            n = int(open(_cnt_path).read().strip() or "0")
        except Exception:
            n = 0
    n += 1
    open(_cnt_path, "w").write(str(n))
    return n
def eval_latency_for_case(src, c):
    if "SLOW_SCORE_WIN" in src:
        if _inc_slow() >= 3:
            time.sleep(0.18)
        return 40.0
    if "QUICK_ONLY_WIN" in src:
        return 45.0
    return 100.0
`)
	ctx, wall, zero := t.Context(), int64(600), 0
	srcBytes, err := os.ReadFile(base)
	if err != nil {
		t.Fatal(err)
	}
	setCampaignLeft := func(camp string, left time.Duration) {
		t.Helper()
		db, err := store.Open(filepath.Join(svc.Root, "campaigns.db"))
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		if err := db.WithTx(ctx, func(c *sql.Conn) error {
			_, err := c.ExecContext(ctx, `UPDATE campaign_contracts SET started_at = ? WHERE campaign_id = ?`,
				time.Now().Add(left-600*time.Second).UTC().Format(time.RFC3339Nano), camp)
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}

	// Part A: A quick(AutoPromote=true) submitted inside budget whose promoted score evaluation crosses
	// MaxWallSeconds mid-flight must complete (State == done, accepted == true) instead of becoming void.
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "camp-inflight", Baseline: base, MaxWallSeconds: &wall}); err != nil {
		t.Fatal(err)
	}
	candInflight := filepath.Join(dir, "inflight.py")
	if err := os.WriteFile(candInflight, []byte(strings.ReplaceAll(string(srcBytes), "return x\n", "return x + 0  # SLOW_SCORE_WIN\n")+"\nSLOW_SCORE_WIN = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	setCampaignLeft("camp-inflight", 750*time.Millisecond)
	wallDeadline := time.Now().UTC().Add(750 * time.Millisecond)
	waitCh := make(chan struct {
		raw any
		err error
	}, 1)
	waitFifteen := 15
	go func() {
		r, e := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "camp-inflight", Path: candInflight, Parent: "root",
			Purpose: campaign.PurposeQuick, AutoPromote: true, WaitSeconds: &waitFifteen,
		})
		waitCh <- struct {
			raw any
			err error
		}{r, e}
	}()
	// Wait until Submit has enqueued a job, then run the worker under that exact active queue job ID.
	deadlineA := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadlineA) {
		select {
		case res := <-waitCh:
			if res.err != nil {
				t.Fatalf("Submit quick+auto_promote across wall expiry: %v", res.err)
			}
			scored := res.raw.(SubmissionReply)
			if scored.Purpose != campaign.PurposeScore || scored.State != store.SubmissionDone || !strings.Contains(string(scored.Result), `"accepted":true`) {
				t.Fatalf("expected auto-promoted score to complete past wall expiry, got purpose=%q state=%q reason=%q result=%s",
					scored.Purpose, scored.State, scored.Reason, scored.Result)
			}
			if !time.Now().UTC().After(wallDeadline) {
				t.Fatalf("precondition failed: auto-promoted score finished BEFORE wallDeadline (%v); did not actually cross wall expiry", wallDeadline)
			}
			dbCheck, derr := store.Open(filepath.Join(svc.Root, "campaigns.db"))
			if derr != nil {
				t.Fatal(derr)
			}
			uCheck, uerr := dbCheck.GetCampaignUsage(ctx, "camp-inflight")
			dbCheck.Close()
			if uerr != nil || uCheck.WallMillis < wall*1000 {
				t.Fatalf("expected net WallMillis >= %d after crossing wall expiry, got %d (err=%v)", wall*1000, uCheck.WallMillis, uerr)
			}
			goto partADone
		default:
		}
		jid := activeQueueJobID(t, svc.Root, "camp-inflight")
		if jid != "job-manual" {
			_ = svc.Worker(ctx, "camp-inflight", jid)
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("timed out waiting for Part A Submit")
partADone:
	// Wall clock is ALREADY expired (verified above) — new external submission must fail with ErrBudgetExhausted
	// without manually forcing expiry.
	candLate := filepath.Join(dir, "late_new.py")
	if err := os.WriteFile(candLate, []byte(strings.ReplaceAll(string(srcBytes), "return x\n", "return x + 0  # LATE_NEW\n")+"\nLATE_NEW = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-inflight", Path: candLate, Parent: "root", Purpose: campaign.PurposeQuick, WaitSeconds: &zero,
	}); !errors.Is(err, store.ErrBudgetExhausted) {
		t.Fatalf("expected post-expiry new submission to be refused with ErrBudgetExhausted, got %v", err)
	}

	// Part B: A campaign that expires wall clock with only an unscored quick winner (no prior score,
	// reproducing r2-postfix) must still salvage, score, and CONFIRM that winner during Finish().
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "camp-prefinish", Baseline: base, MaxWallSeconds: &wall}); err != nil {
		t.Fatal(err)
	}
	candPre := filepath.Join(dir, "prefinish.py")
	if err := os.WriteFile(candPre, []byte(strings.ReplaceAll(string(srcBytes), "return x\n", "return x + 0  # QUICK_ONLY_WIN\n")+"\nQUICK_ONLY_WIN = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-prefinish", Path: candPre, Parent: "root",
		Purpose: campaign.PurposeQuick, AutoPromote: false, WaitSeconds: &zero,
	}); err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(ctx, "camp-prefinish", activeQueueJobID(t, svc.Root, "camp-prefinish")); err != nil {
		t.Fatal(err)
	}
	setCampaignLeft("camp-prefinish", -5*time.Second)
	svc.MaxWait = 1
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-prefinish"})
	if err := svc.Worker(ctx, "camp-prefinish", activeQueueJobID(t, svc.Root, "camp-prefinish")); err != nil {
		t.Fatal(err)
	}
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-prefinish"})
	if err := svc.Worker(ctx, "camp-prefinish", activeQueueJobID(t, svc.Root, "camp-prefinish")); err != nil {
		t.Fatal(err)
	}
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-prefinish"})
	if err != nil {
		t.Fatalf("Finish after wall expiry: %v", err)
	}
	finRep := finRaw.(CampaignReport)
	if finRep.State != "closed" || finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected Finish after wall expiry to salvage and CONFIRM quick winner, got state=%q conclusion=%q champ=%+v",
			finRep.State, finRep.Conclusion, finRep.Champion)
	}
}

func TestInFlightAutoPromoteAndPreFinishQuickSurviveGPUBudgetExpiry(t *testing.T) {
	dir := t.TempDir()
	svc, base := newLongEffTestService(t, dir, `
import time
_slow_calls = 0
def eval_latency_for_case(src, c):
    global _slow_calls
    if "FAST_FIRST_SCORE" in src:
        return 70.0
    if "SLOW_GPU_SCORE_WIN" in src:
        _slow_calls += 1
        if _slow_calls >= 3:
            time.sleep(0.18)
        return 35.0
    if "QUICK_GPU_ONLY_WIN" in src:
        return 40.0
    return 100.0
`)
	ctx, maxGPU, zero := t.Context(), int64(2), 0
	srcBytes, err := os.ReadFile(base)
	if err != nil {
		t.Fatal(err)
	}
	setUsedGPU := func(camp string, gpuMs int64) {
		t.Helper()
		db, err := store.Open(filepath.Join(svc.Root, "campaigns.db"))
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		if err := db.WithTx(ctx, func(c *sql.Conn) error {
			_, err := c.ExecContext(ctx, `UPDATE campaign_submissions SET gpu_ms = ? WHERE id = (SELECT id FROM campaign_submissions WHERE campaign_id = ? ORDER BY seq ASC LIMIT 1)`,
				gpuMs, camp)
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}

	// Part A: With an earlier accepted score on record (so scoreReserve is active) and tight MaxGPUSeconds,
	// a quick(AutoPromote=true) winner whose promoted score crosses MaxGPUSeconds mid-flight must still finish.
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "camp-gpu-inflight", Baseline: base, MaxGPUSeconds: &maxGPU}); err != nil {
		t.Fatal(err)
	}
	candFirst := filepath.Join(dir, "first_score.py")
	if err := os.WriteFile(candFirst, []byte(strings.ReplaceAll(string(srcBytes), "return x\n", "return x + 0  # FAST_FIRST_SCORE\n")+"\nFAST_FIRST_SCORE = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-gpu-inflight", Path: candFirst, Parent: "root",
		Purpose: campaign.PurposeScore, WaitSeconds: &zero,
	}); err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(ctx, "camp-gpu-inflight", activeQueueJobID(t, svc.Root, "camp-gpu-inflight")); err != nil {
		t.Fatal(err)
	}
	// Leave only 400ms of GPU budget (< ~1.1s score runtime).
	setUsedGPU("camp-gpu-inflight", 1600)

	candWin := filepath.Join(dir, "gpu_inflight.py")
	if err := os.WriteFile(candWin, []byte(strings.ReplaceAll(string(srcBytes), "return x\n", "return x + 0  # SLOW_GPU_SCORE_WIN\n")+"\nSLOW_GPU_SCORE_WIN = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	waitCh := make(chan struct {
		raw any
		err error
	}, 1)
	waitFifteen := 15
	go func() {
		r, e := svc.Submit(ctx, tools.CampaignSubmitArgs{
			Campaign: "camp-gpu-inflight", Path: candWin, Parent: "root",
			Purpose: campaign.PurposeQuick, AutoPromote: true, WaitSeconds: &waitFifteen,
		})
		waitCh <- struct {
			raw any
			err error
		}{r, e}
	}()
	deadlineA := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadlineA) {
		select {
		case res := <-waitCh:
			if res.err != nil {
				t.Fatalf("Submit quick+auto_promote across GPU cap: %v", res.err)
			}
			scored := res.raw.(SubmissionReply)
			if scored.Purpose != campaign.PurposeScore || scored.State != store.SubmissionDone || !strings.Contains(string(scored.Result), `"accepted":true`) {
				t.Fatalf("expected auto-promoted score to complete past GPU cap, got purpose=%q state=%q reason=%q result=%s",
					scored.Purpose, scored.State, scored.Reason, scored.Result)
			}
			goto partAGPUDone
		default:
		}
		jid := activeQueueJobID(t, svc.Root, "camp-gpu-inflight")
		if jid != "job-manual" {
			_ = svc.Worker(ctx, "camp-gpu-inflight", jid)
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("timed out waiting for GPU Part A Submit")
partAGPUDone:
	// New external submission after GPU budget exhaustion must still fail with ErrBudgetExhausted.
	candLate := filepath.Join(dir, "gpu_late_new.py")
	if err := os.WriteFile(candLate, []byte(strings.ReplaceAll(string(srcBytes), "return x\n", "return x + 0  # GPU_LATE_NEW\n")+"\nGPU_LATE_NEW = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-gpu-inflight", Path: candLate, Parent: "root", Purpose: campaign.PurposeQuick, WaitSeconds: &zero,
	}); !errors.Is(err, store.ErrBudgetExhausted) {
		t.Fatalf("expected post-GPU-expiry new submission to fail with ErrBudgetExhausted, got %v", err)
	}

	// Part B: Campaign whose quick winner already exhausted MaxGPUSeconds must still salvage, score, and CONFIRM during Finish().
	if _, err := svc.Start(ctx, tools.CampaignStartArgs{Campaign: "camp-gpu-prefinish", Baseline: base, MaxGPUSeconds: &maxGPU}); err != nil {
		t.Fatal(err)
	}
	candPre := filepath.Join(dir, "gpu_prefinish.py")
	if err := os.WriteFile(candPre, []byte(strings.ReplaceAll(string(srcBytes), "return x\n", "return x + 0  # QUICK_GPU_ONLY_WIN\n")+"\nQUICK_GPU_ONLY_WIN = 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "camp-gpu-prefinish", Path: candPre, Parent: "root",
		Purpose: campaign.PurposeQuick, AutoPromote: false, WaitSeconds: &zero,
	}); err != nil {
		t.Fatal(err)
	}
	if err := svc.Worker(ctx, "camp-gpu-prefinish", activeQueueJobID(t, svc.Root, "camp-gpu-prefinish")); err != nil {
		t.Fatal(err)
	}
	setUsedGPU("camp-gpu-prefinish", 2500)
	svc.MaxWait = 1
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-gpu-prefinish"})
	if err := svc.Worker(ctx, "camp-gpu-prefinish", activeQueueJobID(t, svc.Root, "camp-gpu-prefinish")); err != nil {
		t.Fatal(err)
	}
	_, _ = svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-gpu-prefinish"})
	if err := svc.Worker(ctx, "camp-gpu-prefinish", activeQueueJobID(t, svc.Root, "camp-gpu-prefinish")); err != nil {
		t.Fatal(err)
	}
	finRaw, err := svc.Finish(ctx, tools.CampaignFinishArgs{Campaign: "camp-gpu-prefinish"})
	if err != nil {
		t.Fatalf("Finish after GPU expiry: %v", err)
	}
	finRep := finRaw.(CampaignReport)
	if finRep.State != "closed" || finRep.Champion == nil || finRep.Champion.Verdict != "CONFIRMED" {
		t.Fatalf("expected Finish after GPU expiry to salvage and CONFIRM quick winner, got state=%q conclusion=%q champ=%+v",
			finRep.State, finRep.Conclusion, finRep.Champion)
	}
}
