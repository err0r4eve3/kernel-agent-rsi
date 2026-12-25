package scheduler

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestSchedulerPreflightBlocksAndPersists(t *testing.T) {
	db, err := store.Open(filepath.Join(t.TempDir(), "sched.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	reg := probe.NewRegistry()
	reg.Register(probe.NewFuncProbe("host", probe.KindHost, func(_ context.Context) probe.Report {
		return probe.Report{Status: probe.StatusFail, Reasons: []string{"low free memory"}}
	}))
	s := New(reg, nil, db)

	ran := false
	rec, err := s.Submit(context.Background(), WorkItem{
		ID:         "gpu-blocked",
		CampaignID: "c1",
		Kind:       ResourceGPU,
		Slot:       "slot-0",
		Preflight:  []string{"host"},
		Execute: func(_ context.Context) error {
			ran = true
			return nil
		},
	})
	if err == nil || ran {
		t.Fatalf("expected preflight block without execution; ran=%v err=%v", ran, err)
	}
	if rec.State != "FAILED" || rec.PreflightStatus != "fail" {
		t.Fatalf("unexpected receipt: %+v", rec)
	}

	evs, err := db.ListProbeEvents(context.Background(), "host", 5)
	if err != nil || len(evs) != 1 || evs[0].Status != "fail" {
		t.Fatalf("expected 1 failed probe_event, got %+v err=%v", evs, err)
	}
	jobs, err := db.ListSchedulerJobs(context.Background(), "c1", 5)
	if err != nil || len(jobs) != 1 || jobs[0].State != "FAILED" {
		t.Fatalf("expected 1 failed scheduler_job, got %+v err=%v", jobs, err)
	}
}

func TestSchedulerGPUSlotMutualExclusionAndMultiSlotParallel(t *testing.T) {
	s := New(probe.NewRegistry(), nil, nil)
	var inSlot atomic.Int32
	var maxInSlot atomic.Int32

	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := s.Submit(context.Background(), WorkItem{
				Kind: ResourceGPU,
				Slot: "slot-0",
				Execute: func(_ context.Context) error {
					cur := inSlot.Add(1)
					for {
						prev := maxInSlot.Load()
						if cur <= prev || maxInSlot.CompareAndSwap(prev, cur) {
							break
						}
					}
					time.Sleep(25 * time.Millisecond)
					inSlot.Add(-1)
					return nil
				},
			})
			if err != nil {
				t.Errorf("Submit slot-0: %v", err)
			}
		}()
	}
	wg.Wait()
	if maxInSlot.Load() != 1 {
		t.Fatalf("expected strict mutual exclusion on slot-0, max concurrency=%d", maxInSlot.Load())
	}

	// Verify distinct slots run concurrently.
	var active atomic.Int32
	both := make(chan struct{}, 1)
	for _, slot := range []string{"slot-0", "slot-1"} {
		wg.Add(1)
		go func(sl string) {
			defer wg.Done()
			_, _ = s.Submit(context.Background(), WorkItem{
				Kind: ResourceGPU,
				Slot: sl,
				Execute: func(_ context.Context) error {
					if active.Add(1) == 2 {
						select {
						case both <- struct{}{}:
						default:
						}
					}
					time.Sleep(50 * time.Millisecond)
					active.Add(-1)
					return nil
				},
			})
		}(slot)
	}
	wg.Wait()
	select {
	case <-both:
	default:
		t.Fatalf("expected slot-0 and slot-1 to run in parallel")
	}
}

func TestSchedulerSubmitLLMAndCancel(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"finish_reason": "stop", "message": map[string]any{"content": "ok"}}},
			"usage":   map[string]any{"prompt_tokens": 10, "completion_tokens": 2},
		})
	}))
	defer srv.Close()

	gw := gateway.NewLLMClient(map[string]gateway.RoleProfile{
		"fast": {Name: "fast", BaseURL: srv.URL, Model: "test", AllowNoAPIKey: true},
	})
	db, err := store.Open(filepath.Join(t.TempDir(), "llm.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	s := New(probe.NewRegistry(), gw, db)
	resp, rec, err := s.submitLLM(context.Background(), "c-llm", gateway.ChatRequest{
		Role:     "fast",
		Messages: []gateway.Message{{Role: "user", Content: "ping"}},
	})
	if err != nil || resp.Content != "ok" || rec.State != "SUCCEEDED" {
		t.Fatalf("SubmitLLM failed: resp=%+v rec=%+v err=%v", resp, rec, err)
	}

	cctx, cancel := context.WithCancel(context.Background())
	cancel()
	crec, cerr := s.Submit(cctx, WorkItem{
		CampaignID: "c-llm",
		Kind:       ResourceGPU,
		Execute:    func(ctx context.Context) error { return ctx.Err() },
	})
	if cerr == nil || crec.State != "CANCELED" {
		t.Fatalf("expected CANCELED receipt, got rec=%+v err=%v", crec, cerr)
	}
}

func TestSchedulerCrossProcessFlockExclusionAndUnifiedRoot(t *testing.T) {
	if os.Getenv("KARSI_SCHED_CHILD") == "1" {
		root := os.Getenv("KARSI_ROOT")
		readyFile := os.Getenv("KARSI_CHILD_READY")
		releaseFile := os.Getenv("KARSI_CHILD_RELEASE")
		db, err := store.Open(store.CampaignsDBPath(root))
		if err != nil {
			os.Exit(2)
		}
		defer db.Close()
		s := New(probe.NewRegistry(), nil, db)
		_, err = s.Submit(context.Background(), WorkItem{
			ID:         "child-hold",
			CampaignID: "c-flock",
			Kind:       ResourceGPU,
			Slot:       "slot-0",
			Execute: func(_ context.Context) error {
				_ = os.WriteFile(readyFile, []byte("locked"), 0o644)
				for i := 0; i < 200; i++ {
					if _, serr := os.Stat(releaseFile); serr == nil {
						return nil
					}
					time.Sleep(15 * time.Millisecond)
				}
				return nil
			},
		})
		if err != nil {
			os.Exit(3)
		}
		os.Exit(0)
	}

	root := filepath.Join(t.TempDir(), ".karsi")
	t.Setenv("KARSI_ROOT", root)
	t.Setenv("KARSI_GPU_LOCK_DIR", "")

	readyFile := filepath.Join(root, "child.ready")
	releaseFile := filepath.Join(root, "child.release")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command(os.Args[0], "-test.run=^TestSchedulerCrossProcessFlockExclusionAndUnifiedRoot$")
	cmd.Env = append(os.Environ(),
		"KARSI_SCHED_CHILD=1",
		"KARSI_ROOT="+root,
		"KARSI_GPU_LOCK_DIR=",
		"KARSI_CHILD_READY="+readyFile,
		"KARSI_CHILD_RELEASE="+releaseFile,
	)
	if err := cmd.Start(); err != nil {
		t.Fatalf("start child: %v", err)
	}
	defer func() {
		_ = os.WriteFile(releaseFile, []byte("go"), 0o644)
		_ = cmd.Wait()
	}()

	deadline := time.Now().Add(5 * time.Second)
	for {
		if _, err := os.Stat(readyFile); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("child process did not acquire slot-0 flock in time")
		}
		time.Sleep(15 * time.Millisecond)
	}

	if _, err := os.Stat(filepath.Join(store.LocksDir(root), "gpu-0.lock")); err != nil {
		t.Fatalf("expected lock file under unified .karsi/locks/gpu-0.lock: %v", err)
	}

	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	parentSched := New(probe.NewRegistry(), nil, db)

	// Parent process trying to acquire slot-0 with short timeout must block and time out while child holds flock.
	shortCtx, cancel := context.WithTimeout(context.Background(), 120*time.Millisecond)
	defer cancel()
	_, berr := parentSched.Submit(shortCtx, WorkItem{
		ID:         "parent-blocked",
		CampaignID: "c-flock",
		Kind:       ResourceGPU,
		Slot:       "slot-0",
		Execute:    func(_ context.Context) error { return nil },
	})
	if berr == nil {
		t.Fatal("expected parent Submit on slot-0 to block until timeout while child holds cross-process flock")
	}

	// Release child and verify parent immediately acquires slot-0 and persists both receipts to .karsi/campaigns.db.
	if err := os.WriteFile(releaseFile, []byte("go"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("child wait: %v", err)
	}

	rec, err := parentSched.Submit(context.Background(), WorkItem{
		ID:         "parent-ok",
		CampaignID: "c-flock",
		Kind:       ResourceGPU,
		Slot:       "slot-0",
		Execute:    func(_ context.Context) error { return nil },
	})
	if err != nil || rec.State != "SUCCEEDED" {
		t.Fatalf("parent Submit after child release failed: rec=%+v err=%v", rec, err)
	}

	jobs, err := db.ListSchedulerJobs(context.Background(), "c-flock", 10)
	if err != nil || len(jobs) < 2 {
		t.Fatalf("expected >=2 scheduler_jobs in .karsi/campaigns.db, got %+v err=%v", jobs, err)
	}
}

func TestSchedulerAndAdapterShareDefaultWorkspaceLock(t *testing.T) {
	origWD, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	ws := t.TempDir()
	if err := os.Chdir(ws); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Chdir(origWD) }()

	t.Setenv("KARSI_ROOT", "")
	t.Setenv("KARSI_GPU_LOCK_DIR", "")

	db, err := store.Open(store.CampaignsDBPath(""))
	if err != nil {
		t.Fatalf("store.Open default .karsi/campaigns.db: %v", err)
	}
	defer db.Close()

	s := New(probe.NewRegistry(), nil, db)
	rec, err := s.Submit(context.Background(), WorkItem{
		ID:         "shared-lock-check",
		CampaignID: "c-shared",
		Kind:       ResourceGPU,
		Slot:       "slot-0",
		Execute: func(lockedCtx context.Context) error {
			// Nested re-entrant LockDevice on lockedCtx must succeed without deadlocking.
			_, nestedUnlock, nerr := adapter.LockDevice(lockedCtx, 0)
			if nerr != nil {
				return nerr
			}
			nestedUnlock()

			// Independent LockDevice(context.Background(), 0) with KARSI_ROOT="" must contend on .karsi/locks/gpu-0.lock.
			shortCtx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
			defer cancel()
			if _, unlock2, berr := adapter.LockDevice(shortCtx, 0); berr == nil {
				unlock2()
				t.Fatalf("expected independent adapter.LockDevice(0) to block on default .karsi/locks/gpu-0.lock")
			}
			return nil
		},
	})
	if err != nil || rec.State != "SUCCEEDED" {
		t.Fatalf("Submit failed: rec=%+v err=%v", rec, err)
	}
	if _, err := os.Stat(filepath.Join(ws, ".karsi", "locks", "gpu-0.lock")); err != nil {
		t.Fatalf("expected .karsi/locks/gpu-0.lock in workspace: %v", err)
	}
}
