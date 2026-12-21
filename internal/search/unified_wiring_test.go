package search

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRunOptimizeUnifiedSchedulerStoreAndProbes(t *testing.T) {
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "unified.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	defer db.Close()

	ctrl := filepath.Join(dir, "ctrl.json")
	if err := os.WriteFile(ctrl, []byte(`{"latency_us": 100.0, "jitter_pct": 0.2, "correct": true}`), 0o644); err != nil {
		t.Fatal(err)
	}

	bin := buildCLIForSearch(t)
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()

	t.Setenv("KARSI_MOCK_FREE_MEM_MB", "8192")
	_, err = RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:         ctrl,
		Cases:               []int{1},
		Strategy:            StrategyMAPElites,
		Budget:              1,
		SkipT0:              true,
		SkipChampionConfirm: true,
		PairedProcs:         2,
		PairedSamples:       2,
		FlushBytes:          1024 * 1024,
		Adapter: &adapter.Runner{
			BridgeCmd: []string{bin, "adapter-synthetic"},
		},
		Verifier:   v,
		Store:      db,
		CampaignID: "camp-u1",
		OutputDir:  filepath.Join(dir, "out"),
		HostGuard:  &adapter.HostGuardConfig{MinFreeMemMB: 1024},
		Proposer: &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
			return ProposalResponse{
				CandidateSource: `{"latency_us": 50.0, "jitter_pct": 0.2, "correct": true}`,
				Family:          "tiling",
				Hypothesis:      "speedup 2x",
			}
		}},
	})
	if err != nil {
		t.Fatalf("RunOptimize failed: %v", err)
	}

	evs, err := db.ListProbeEvents(context.Background(), "host", 10)
	if err != nil || len(evs) == 0 {
		t.Fatalf("expected persisted probe_events for host, got %+v err=%v", evs, err)
	}
	jobs, err := db.ListSchedulerJobs(context.Background(), "camp-u1", 10)
	if err != nil || len(jobs) == 0 {
		t.Fatalf("expected persisted scheduler_jobs for camp-u1, got %+v err=%v", jobs, err)
	}
	nodes, err := db.ListSearchNodes(context.Background(), "camp-u1")
	if err != nil || len(nodes) == 0 {
		t.Fatalf("expected persisted search_nodes for camp-u1, got %+v err=%v", nodes, err)
	}
}
