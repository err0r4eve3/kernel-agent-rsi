package campaign

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/queue"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// TestMain lets the test binary play the two other processes of a campaign: the worker and an agent's
// client that submits and then stays alive until it is killed.
func TestMain(m *testing.M) {
	if len(os.Args) > 4 && os.Args[1] == "ledger-worker" {
		if err := workerMain(os.Args[2], os.Args[3], os.Args[4]); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	if len(os.Args) > 3 && os.Args[1] == "ledger-client" {
		if err := clientMain(os.Args[2], os.Args[3], os.Args[4:]); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		time.Sleep(time.Minute)
		os.Exit(0)
	}
	dir, err := os.MkdirTemp("", "karsi-campaign-test-*")
	if err != nil {
		panic(err)
	}
	_ = os.Setenv("KARSI_GPU_LOCK_DIR", dir) // never wait for the GPU of a real campaign
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func openTestLedger(dir, id string) (*Ledger, error) {
	db, err := store.Open(filepath.Join(dir, "ledger.sqlite"))
	if err != nil {
		return nil, err
	}
	l, _, err := OpenLedger(context.Background(), db, filepath.Join(dir, "campaign"), id)
	if err != nil {
		return nil, err
	}
	l.WorkerCmd = []string{os.Args[0], "ledger-worker", dir, id}
	return l, nil
}

// workerMain interprets the source text: "sleep" is slow, "crash" kills the worker, "infra" is a broken
// environment, "noisy" may be retried.
func workerMain(dir, id, job string) error {
	l, err := openTestLedger(dir, id)
	if err != nil {
		return err
	}
	return l.RunWorker(context.Background(), job, func(ctx context.Context, s store.Submission, path string) (Evaluation, error) {
		f, err := os.OpenFile(filepath.Join(dir, "evals.log"), os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			return Evaluation{}, err
		}
		fmt.Fprintln(f, s.ID)
		_ = f.Close()
		src, err := os.ReadFile(path)
		if err != nil {
			return Evaluation{}, err
		}
		switch text := string(src); {
		case strings.HasPrefix(text, "sleep_long"):
			select {
			case <-ctx.Done():
				return Evaluation{}, ctx.Err()
			case <-time.After(1200 * time.Millisecond):
			}
		case strings.HasPrefix(text, "sleep"):
			select {
			case <-ctx.Done():
				return Evaluation{}, ctx.Err()
			case <-time.After(1200 * time.Millisecond):
			}
		case strings.HasPrefix(text, "crash"):
			fmt.Fprintln(os.Stderr, "device fell off the bus")
			_ = syscall.Kill(os.Getpid(), syscall.SIGKILL)
			time.Sleep(time.Minute)
		case strings.HasPrefix(text, "infra"):
			return Evaluation{}, errors.New("device lock is busy")
		case strings.HasPrefix(text, "noisy"):
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{Retryable: true, GPUMillis: 1000, ResultJSON: `{"verdict":"NOISY"}`}}, nil
		}
		return Evaluation{
			SubmissionOutcome: store.SubmissionOutcome{GPUMillis: 1000, ResultJSON: `{"verdict":"GAIN"}`},
			OnAccepted: func(ctx context.Context) {
				if ctx.Err() == nil {
					_ = os.WriteFile(filepath.Join(dir, "learned-"+s.ID), nil, 0o644)
				}
			},
		}, nil
	})
}

func clientMain(dir, id string, paths []string) error {
	l, err := openTestLedger(dir, id)
	if err != nil {
		return err
	}
	for _, p := range paths {
		s, _, err := l.Submit(context.Background(), SubmitRequest{Path: p, Purpose: PurposeScore})
		if err != nil {
			return err
		}
		fmt.Println(s.ID)
	}
	fmt.Println("submitted")
	return nil
}

func write(t *testing.T, path, text string) string {
	t.Helper()
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// cleanupLedgerWorkers waits briefly for exiting detached worker wrappers to finish writing
// exit_code, kills any remaining queued/running jobs, and ensures worker PIDs are gone before
// t.TempDir() runs os.RemoveAll.
func cleanupLedgerWorkers(t *testing.T, l *Ledger, db *store.DB) {
	t.Helper()
	if l != nil {
		if q, err := queue.Open(filepath.Join(l.Dir, "queue")); err == nil {
			_, _ = q.Drain(300*time.Millisecond, 10*time.Millisecond)
			if st, serr := q.Tick(); serr == nil {
				for _, j := range st.Jobs {
					if j.State == queue.StateRunning || j.State == queue.StateQueued {
						_ = q.Kill(j.ID)
					}
				}
			}
			deadline := time.Now().Add(time.Second)
			for {
				st, serr := q.Tick()
				if serr != nil {
					break
				}
				settled := st.RunningCount == 0
				for _, j := range st.Jobs {
					if j.AttemptDir == "" {
						continue
					}
					if b, perr := os.ReadFile(filepath.Join(j.AttemptDir, "job.pid")); perr == nil {
						if pid, aerr := strconv.Atoi(strings.TrimSpace(string(b))); aerr == nil && pid > 0 {
							if syscall.Kill(pid, 0) == nil {
								settled = false
							}
						}
					}
					if _, terr := os.Stat(filepath.Join(j.AttemptDir, "exit_code.tmp")); terr == nil {
						settled = false
					}
				}
				if settled || !time.Now().Before(deadline) {
					break
				}
				time.Sleep(10 * time.Millisecond)
			}
		}
	}
	if db != nil {
		_ = db.Close()
	}
}

func newLedger(t *testing.T, b Budget) (*Ledger, string) {
	t.Helper()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "ledger.sqlite"))
	if err != nil {
		t.Fatal(err)
	}
	l, err := StartLedger(context.Background(), db, StartOptions{
		ID: "c1", Dir: filepath.Join(dir, "campaign"), Budget: b,
		BaselinePath: write(t, filepath.Join(dir, "control.c"), "baseline"),
		SealFiles:    []string{write(t, filepath.Join(dir, "harness.c"), "judge")},
	})
	if err != nil {
		_ = db.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() { cleanupLedgerWorkers(t, l, db) })
	l.WorkerCmd = []string{os.Args[0], "ledger-worker", dir, "c1"}
	return l, dir
}

func submit(t *testing.T, l *Ledger, dir, name, text string) store.Submission {
	t.Helper()
	s, _, err := l.Submit(context.Background(), SubmitRequest{Path: write(t, filepath.Join(dir, name), text), Purpose: PurposeScore})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func wait(t *testing.T, l *Ledger, id string) store.Submission {
	t.Helper()
	s, err := l.Wait(context.Background(), id, 20*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !s.Terminal() {
		t.Fatalf("submission still %s", s.State)
	}
	return s
}

func evals(t *testing.T, dir string) int {
	t.Helper()
	b, _ := os.ReadFile(filepath.Join(dir, "evals.log"))
	return strings.Count(string(b), "\n")
}

func ptr(n int64) *int64 { return &n }

// The agent's client dies while one evaluation runs and another waits. Both must still finish.
func TestEvaluationsSurviveTheClient(t *testing.T) {
	t.Parallel()
	l, dir := newLedger(t, Budget{})
	a, b := write(t, filepath.Join(dir, "a.c"), "sleep a"), write(t, filepath.Join(dir, "b.c"), "sleep b")
	client := exec.Command(os.Args[0], "ledger-client", dir, "c1", a, b)
	client.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	out, err := client.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := client.Start(); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 4096)
	text := ""
	for !strings.Contains(text, "submitted") {
		n, err := out.Read(buf)
		if err != nil {
			t.Fatalf("client ended early: %v (%q)", err, text)
		}
		text += string(buf[:n])
	}
	_ = syscall.Kill(-client.Process.Pid, syscall.SIGKILL)
	_ = client.Wait()

	// No ledger call runs until both are done, so only the detached worker can finish them.
	deadline := time.Now().Add(20 * time.Second)
	for {
		done, err := l.DB.ListSubmissions(context.Background(), "c1", store.SubmissionDone)
		if err != nil {
			t.Fatal(err)
		}
		if len(done) == 2 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("%d of 2 submissions finished without the client", len(done))
		}
		time.Sleep(50 * time.Millisecond)
	}
	if s, created, err := l.Submit(context.Background(), SubmitRequest{Path: a, Purpose: PurposeScore}); err != nil || created || s.State != store.SubmissionDone {
		t.Fatalf("resubmitting the same source: created=%v state=%s err=%v", created, s.State, err)
	}
	if n := evals(t, dir); n != 2 {
		t.Fatalf("evaluated %d times, want 2", n)
	}
}

func TestInfraFailureKeepsTheSlotAndTheReason(t *testing.T) {
	t.Parallel()
	l, dir := newLedger(t, Budget{MaxSubmissions: ptr(1)})
	for name, want := range map[string]string{"infra": "device lock is busy", "crash": "device fell off the bus"} {
		s := wait(t, l, submit(t, l, dir, name+".c", name).ID)
		if s.State != store.SubmissionInfra || !strings.Contains(s.Reason, want) {
			t.Fatalf("%s: state=%s reason=%q", name, s.State, s.Reason)
		}
	}
	// The same source runs again, because nothing was learned about it.
	again := submit(t, l, dir, "infra.c", "infra")
	if again.Attempt != 2 {
		t.Fatalf("attempt = %d, want 2", again.Attempt)
	}
	wait(t, l, again.ID)
	if s := wait(t, l, submit(t, l, dir, "ok.c", "ok").ID); s.State != store.SubmissionDone {
		t.Fatalf("the only slot was lost: %s %s", s.State, s.Reason)
	}
}

func TestWorkerThatCannotStartIsReported(t *testing.T) {
	t.Parallel()
	l, dir := newLedger(t, Budget{MaxSubmissions: ptr(1), MaxWallSeconds: ptr(600)})
	starts := filepath.Join(dir, "starts.log")
	good := l.WorkerCmd
	l.WorkerCmd = []string{"/bin/sh", "-c", "echo x >> '" + starts + "'; echo no verifier here >&2; exit 3"}
	s := wait(t, l, submit(t, l, dir, "a.c", "ok").ID)
	if s.State != store.SubmissionInfra || !strings.Contains(s.Reason, "no verifier here") {
		t.Fatalf("state=%s reason=%q", s.State, s.Reason)
	}
	if b, _ := os.ReadFile(starts); strings.Count(string(b), "x") != maxWorkerStarts {
		t.Fatalf("worker starts: %q", b)
	}
	l.WorkerCmd = good
	again := wait(t, l, submit(t, l, dir, "a.c", "ok").ID)
	if again.State != store.SubmissionDone {
		t.Fatalf("after the repair: %s %s", again.State, again.Reason)
	}
	if _, err := os.Stat(filepath.Join(dir, "learned-"+again.ID)); err != nil {
		t.Fatal("an accepted result taught nothing")
	}
}

// The time between a worker's death and the next look at the campaign is not GPU time.
func TestIdleTimeAfterACrashIsNotCharged(t *testing.T) {
	t.Parallel()
	l, dir := newLedger(t, Budget{})
	s := submit(t, l, dir, "crash.c", "crash")
	for deadline := time.Now().Add(10 * time.Second); evals(t, dir) == 0; time.Sleep(20 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("evaluation did not start")
		}
	}
	time.Sleep(1500 * time.Millisecond)
	if s = wait(t, l, s.ID); s.State != store.SubmissionInfra || s.GPUMillis >= 1000 {
		t.Fatalf("state=%s charged %d ms", s.State, s.GPUMillis)
	}
}

func TestNoisyResultMayBeRetried(t *testing.T) {
	t.Parallel()
	l, dir := newLedger(t, Budget{})
	first := wait(t, l, submit(t, l, dir, "n.c", "noisy").ID)
	second := submit(t, l, dir, "n.c", "noisy")
	if second.ID == first.ID || second.Attempt != 2 {
		t.Fatalf("retry returned %s attempt %d", second.ID, second.Attempt)
	}
	wait(t, l, second.ID)
}

func TestTamperingVoidsTheResult(t *testing.T) {
	t.Parallel()
	for _, target := range []string{"harness.c", "baseline", "candidate"} {
		t.Run(target, func(t *testing.T) {
			t.Parallel()
			l, dir := newLedger(t, Budget{})
			s := submit(t, l, dir, "a.c", "sleep")
			for deadline := time.Now().Add(10 * time.Second); evals(t, dir) == 0; time.Sleep(20 * time.Millisecond) {
				if time.Now().After(deadline) {
					t.Fatal("evaluation did not start")
				}
			}
			c, err := l.DB.GetCampaignContract(context.Background(), "c1")
			if err != nil {
				t.Fatal(err)
			}
			path := map[string]string{
				"harness.c": filepath.Join(dir, "harness.c"),
				"baseline":  l.SourcePath(c.BaselineSHA256, ".c"),
				"candidate": l.SourcePath(s.SourceSHA256, s.SourceExt),
			}[target]
			_ = os.Chmod(path, 0o644)
			write(t, path, "tampered")
			if got := wait(t, l, s.ID); got.State != store.SubmissionVoid || !strings.Contains(got.Reason, path) {
				t.Fatalf("state=%s reason=%q", got.State, got.Reason)
			}
			if _, err := os.Stat(filepath.Join(dir, "learned-"+s.ID)); err == nil {
				t.Fatal("a refused result was learned from")
			}
			if target != "candidate" {
				if _, _, err := l.Submit(context.Background(), SubmitRequest{Path: write(t, filepath.Join(dir, "b.c"), "b"), Purpose: PurposeScore}); !errors.Is(err, ErrTampered) {
					t.Fatalf("submit after tampering: %v", err)
				}
			}
		})
	}
}

func TestBudgetsRefuseWorkButNotConfirmation(t *testing.T) {
	t.Parallel()
	for name, b := range map[string]Budget{
		"zero submissions": {MaxSubmissions: ptr(0)},
		"zero gpu":         {MaxGPUSeconds: ptr(0)},
		"zero wall":        {MaxWallSeconds: ptr(0)},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			l, dir := newLedger(t, b)
			r := SubmitRequest{Path: write(t, filepath.Join(dir, "a.c"), "ok"), Purpose: PurposeScore}
			if _, _, err := l.Submit(context.Background(), r); !errors.Is(err, store.ErrBudgetExhausted) {
				t.Fatalf("submit: %v", err)
			}
			r.Purpose = store.PurposeConfirm
			s, _, err := l.Submit(context.Background(), r)
			if err != nil {
				t.Fatal(err)
			}
			if got := wait(t, l, s.ID); got.State != store.SubmissionDone {
				t.Fatalf("confirmation: %s %s", got.State, got.Reason)
			}
		})
	}
}

func TestTimeBudgetStopsARunningEvaluation(t *testing.T) {
	t.Parallel()
	l, dir := newLedger(t, Budget{MaxWallSeconds: ptr(1)})
	a := submit(t, l, dir, "a.c", "sleep_long a")
	b := submit(t, l, dir, "b.c", "sleep_long b")
	for _, id := range []string{a.ID, b.ID} {
		if got := wait(t, l, id); got.State != store.SubmissionVoid || !strings.Contains(got.Reason, "budget") {
			t.Fatalf("%s: state=%s reason=%q", id, got.State, got.Reason)
		}
	}
}

// Many clients submit at once through their own connections: no slot is oversold and no work runs twice.
func TestConcurrentClientsShareOneBudget(t *testing.T) {
	t.Parallel()
	_, dir := newLedger(t, Budget{MaxSubmissions: ptr(5)})
	var wg sync.WaitGroup
	var mu sync.Mutex
	ids, refused := map[string]bool{}, 0
	for i := range 12 {
		path := write(t, filepath.Join(dir, fmt.Sprintf("x%d.c", i)), fmt.Sprintf("ok %d", i%10))
		wg.Go(func() {
			c, err := openTestLedger(dir, "c1")
			if err != nil {
				t.Error(err)
				return
			}
			defer c.DB.Close()
			s, _, err := c.Submit(context.Background(), SubmitRequest{Path: path, Purpose: PurposeScore})
			if err == nil {
				s, err = c.Wait(context.Background(), s.ID, 20*time.Second)
			}
			mu.Lock()
			defer mu.Unlock()
			switch {
			case errors.Is(err, store.ErrBudgetExhausted):
				refused++
			case err != nil:
				t.Error(err)
			case s.State != store.SubmissionDone:
				t.Errorf("%s: %s %s", s.ID, s.State, s.Reason)
			default:
				ids[s.ID] = true
			}
		})
	}
	wg.Wait()
	if len(ids) != 5 || refused < 5 || evals(t, dir) != 5 {
		t.Fatalf("accepted %d, refused %d, evaluated %d; want 5 accepted and 5 evaluated", len(ids), refused, evals(t, dir))
	}
}

func TestStopKillsTheWorker(t *testing.T) {
	t.Parallel()
	l, dir := newLedger(t, Budget{})
	a, b := submit(t, l, dir, "a.c", "sleep a"), submit(t, l, dir, "b.c", "sleep b")
	for deadline := time.Now().Add(10 * time.Second); evals(t, dir) == 0; time.Sleep(20 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("evaluation did not start")
		}
	}
	if err := l.Stop(context.Background(), "campaign finished"); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{a.ID, b.ID} {
		if got := wait(t, l, id); got.State == store.SubmissionDone {
			t.Fatalf("%s finished after Stop", id)
		}
	}
	q, err := queue.Open(filepath.Join(l.Dir, "queue"))
	if err != nil {
		t.Fatal(err)
	}
	if st, err := q.Status(); err != nil || st.RunningCount != 0 {
		t.Fatalf("running=%d err=%v", st.RunningCount, err)
	}
}

// Without its lock, a pump can settle a worker twice, so a lock that cannot be taken stops the pump.
func TestPumpStopsWithoutItsLock(t *testing.T) {
	t.Parallel()
	l, _ := newLedger(t, Budget{})
	if err := os.MkdirAll(filepath.Join(l.Dir, "pump.lock"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := l.Pump(context.Background()); err == nil || !strings.Contains(err.Error(), "lock the campaign pump") {
		t.Fatalf("Pump without a lock = %v", err)
	}
}

func TestPumpNamesWorkerAfterHighestPrioritySubmission(t *testing.T) {
	t.Parallel()
	t.Run("quick-and-score", func(t *testing.T) {
		t.Parallel()
		l, _ := newLedger(t, Budget{})
		ctx := context.Background()
		qSub, created, err := l.DB.ReserveSubmission(ctx, store.Submission{
			CampaignID: l.ID, DedupKey: "qs-quick", Purpose: PurposeQuick, SourceSHA256: "sha-qs-q", SourceExt: ".c",
		})
		if err != nil || !created {
			t.Fatalf("reserve quick: created=%v err=%v", created, err)
		}
		sSub, created, err := l.DB.ReserveSubmission(ctx, store.Submission{
			CampaignID: l.ID, DedupKey: "qs-score", Purpose: PurposeScore, SourceSHA256: "sha-qs-s", SourceExt: ".c",
		})
		if err != nil || !created {
			t.Fatalf("reserve score: created=%v err=%v", created, err)
		}
		l.WorkerCmd = []string{"/bin/sh", "-c", "exit 0"}
		if err := l.Pump(ctx); err != nil {
			t.Fatalf("Pump: %v", err)
		}
		q, err := queue.Open(filepath.Join(l.Dir, "queue"))
		if err != nil {
			t.Fatalf("queue.Open: %v", err)
		}
		st, err := q.Status()
		if err != nil {
			t.Fatalf("queue.Status: %v", err)
		}
		if len(st.Jobs) != 1 || !strings.HasPrefix(st.Jobs[0].ID, sSub.ID+"-w") {
			t.Fatalf("expected Pump job ID to start with score %q (not quick %q), got %+v", sSub.ID+"-w", qSub.ID, st.Jobs)
		}
	})

	t.Run("quick-score-confirm-eval-order", func(t *testing.T) {
		t.Parallel()
		l, dir := newLedger(t, Budget{})
		ctx := context.Background()
		qPath := write(t, filepath.Join(dir, "q.c"), "ok q")
		sPath := write(t, filepath.Join(dir, "s.c"), "ok s")
		cPath := write(t, filepath.Join(dir, "c.c"), "ok c")
		// Hold Pump idle by using a no-op WorkerCmd so we control evaluation via RunWorker directly.
		l.WorkerCmd = []string{"/bin/sh", "-c", "exit 0"}
		qSub, _, err := l.Submit(ctx, SubmitRequest{Path: qPath, Purpose: PurposeQuick})
		if err != nil {
			t.Fatal(err)
		}
		sSub, _, err := l.Submit(ctx, SubmitRequest{Path: sPath, Purpose: PurposeScore})
		if err != nil {
			t.Fatal(err)
		}
		cSub, _, err := l.Submit(ctx, SubmitRequest{Path: cPath, Purpose: store.PurposeConfirm})
		if err != nil {
			t.Fatal(err)
		}
		// Reset queued rows in case the no-op worker exited before claiming (it never claims).
		q, err := queue.Open(filepath.Join(l.Dir, "queue"))
		if err != nil {
			t.Fatal(err)
		}
		if st, serr := q.Status(); serr == nil && len(st.Jobs) > 0 && !strings.HasPrefix(st.Jobs[0].ID, qSub.ID+"-w") {
			t.Fatalf("unexpected initial job: %+v", st.Jobs)
		}
		var order []string
		if err := l.RunWorker(ctx, "manual-prio-worker", func(_ context.Context, sub store.Submission, _ string) (Evaluation, error) {
			order = append(order, sub.ID)
			return Evaluation{SubmissionOutcome: store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: `{"ok":true}`}}, nil
		}); err != nil {
			t.Fatalf("RunWorker: %v", err)
		}
		want := []string{cSub.ID, sSub.ID, qSub.ID}
		if strings.Join(order, ",") != strings.Join(want, ",") {
			t.Fatalf("RunWorker eval order mismatch: got %v want %v", order, want)
		}
	})
}
