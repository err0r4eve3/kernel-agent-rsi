package scheduler

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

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
	s := New(reg, nil, nil, db)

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
	s := New(probe.NewRegistry(), nil, nil, nil)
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

	s := New(probe.NewRegistry(), nil, gw, db)
	resp, rec, err := s.SubmitLLM(context.Background(), "c-llm", gateway.ChatRequest{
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
