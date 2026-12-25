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

// Tests that need the default lock directory use this device, so they never wait for a real GPU.
const (
	defaultLockDirDevice = 987001
	defaultLockDirSlot   = "slot-987001"
)

// TestMain keeps every other test away from the lock files of real campaigns.
func TestMain(m *testing.M) {
	if os.Getenv("KARSI_SCHED_CHILD") == "1" {
		os.Exit(m.Run())
	}
	dir, err := os.MkdirTemp("", "karsi-scheduler-test-*")
	if err != nil {
		panic(err)
	}
	_ = os.Setenv("KARSI_GPU_LOCK_DIR", dir)
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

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

func TestSchedulerCrossProcessFlockExcludesAcrossRuntimeRoots(t *testing.T) {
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
			Slot:       defaultLockDirSlot,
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

	childRoot := filepath.Join(t.TempDir(), ".karsi") // another campaign root on the same machine

	readyFile := filepath.Join(root, "child.ready")
	releaseFile := filepath.Join(root, "child.release")
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command(os.Args[0], "-test.run=^TestSchedulerCrossProcessFlockExcludesAcrossRuntimeRoots$")
	cmd.Env = append(os.Environ(),
		"KARSI_SCHED_CHILD=1",
		"KARSI_ROOT="+childRoot,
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
			t.Fatal("child process did not acquire the shared slot flock in time")
		}
		time.Sleep(15 * time.Millisecond)
	}

	db, err := store.Open(store.CampaignsDBPath(root))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()
	parentSched := New(probe.NewRegistry(), nil, db)

	// Parent process trying to acquire the shared slot with short timeout must block and time out while child holds flock.
	shortCtx, cancel := context.WithTimeout(context.Background(), 120*time.Millisecond)
	defer cancel()
	_, berr := parentSched.Submit(shortCtx, WorkItem{
		ID:         "parent-blocked",
		CampaignID: "c-flock",
		Kind:       ResourceGPU,
		Slot:       defaultLockDirSlot,
		Execute:    func(_ context.Context) error { return nil },
	})
	if berr == nil {
		t.Fatal("expected parent Submit on the shared slot to block until timeout while child holds cross-process flock")
	}

	// Release child and verify parent immediately acquires the shared slot and persists its receipts in its own campaigns.db.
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
		Slot:       defaultLockDirSlot,
		Execute:    func(_ context.Context) error { return nil },
	})
	if err != nil || rec.State != "SUCCEEDED" {
		t.Fatalf("parent Submit after child release failed: rec=%+v err=%v", rec, err)
	}

	jobs, err := db.ListSchedulerJobs(context.Background(), "c-flock", 10)
	if err != nil || len(jobs) != 2 {
		t.Fatalf("expected the 2 scheduler_jobs of this root in .karsi/campaigns.db, got %+v err=%v", jobs, err)
	}
}

func TestSchedulerAndAdapterShareDefaultLockDir(t *testing.T) {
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
		Slot:       defaultLockDirSlot,
		Execute: func(lockedCtx context.Context) error {
			// Nested re-entrant LockDevice on lockedCtx must succeed without deadlocking.
			_, nestedUnlock, nerr := adapter.LockDevice(lockedCtx, defaultLockDirDevice)
			if nerr != nil {
				return nerr
			}
			nestedUnlock()

			// Independent LockDevice with KARSI_ROOT="" must contend on the per-user lock file.
			shortCtx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
			defer cancel()
			if _, unlock2, berr := adapter.LockDevice(shortCtx, defaultLockDirDevice); berr == nil {
				unlock2()
				t.Fatalf("expected independent adapter.LockDevice to block on the default lock file")
			}
			return nil
		},
	})
	if err != nil || rec.State != "SUCCEEDED" {
		t.Fatalf("Submit failed: rec=%+v err=%v", rec, err)
	}
	if _, err := os.Stat(filepath.Join(ws, ".karsi", "locks")); !os.IsNotExist(err) {
		t.Fatalf("a lock directory under a runtime root splits the device lock: %v", err)
	}
}
