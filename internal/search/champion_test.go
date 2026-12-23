package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Regression for review finding P1-statistics: the best candidate was never re-tested, so a
// lucky draw (winner's curse) became the reported champion. Here the candidate looks 20%
// faster on the loop's inputs but is identical on the fresh confirmation inputs.
func TestChampionConfirmationDemotesUnconfirmedWinner(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.txt")
	_ = os.WriteFile(ctrl, []byte("ctrl kernel\n"), 0o644)
	// Loop seeds are 20260101+case; confirmation adds adapter.ConfirmSeedOffset (1000003). Only loop seeds see the "gain".
	bench := `seed="$2"; if grep -q lucky "$1" && [ "$seed" -lt 21000000 ]; then base=80; else base=100; fi; ` +
		`printf '{"samples_us":[%s.0,%s.1,%s.2,%s.0],"pre_call_flushes":4}\n' $base $base $base $base`
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", bench, "sh", "{source}", "{seed}"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}

	mock := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		return ProposalResponse{CandidateSource: "lucky kernel\n", Family: "lucky"}
	}}
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:      ctrl,
		Cases:            []int{1},
		Strategy:         StrategyHillClimb,
		Budget:           1,
		Proposer:         mock,
		Adapter:          ar,
		Verifier:         c,
		OutputDir:        filepath.Join(tmp, "opt"),
		SkipT0:           true,
		PairedProcs:      4,
		PairedSamples:    4,
		TimingMode:       "warm",
		DisableEarlyStop: true,
	})
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	var lucky *Candidate
	for _, cand := range sum.Candidates {
		if cand.Family == "lucky" {
			lucky = cand
		}
	}
	if lucky == nil || lucky.SpeedupPct < 10 {
		t.Fatalf("expected the loop to see a ~20%% gain first, got %+v", lucky)
	}
	if lucky.Confirmed == nil || *lucky.Confirmed || lucky.Valid {
		t.Fatalf("unconfirmed winner must be demoted: %+v", lucky)
	}
	if sum.Telemetry.ChampionConfirmRuns != 1 || sum.Telemetry.ChampionConfirmed {
		t.Fatalf("unexpected confirmation telemetry: %+v", sum.Telemetry)
	}
	if sum.Best == nil || sum.Best.ID != "root" {
		t.Fatalf("after demotion the reported best must fall back to root, got %+v", sum.Best)
	}
}

func TestBaselineProfileCmdPopulatesBriefAndTelemetry(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()

	ctrl := filepath.Join(tmp, "ctrl.txt")
	_ = os.WriteFile(ctrl, []byte("ctrl kernel\n"), 0o644)
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", "printf '{\"samples_us\":[100.0,100.1,100.2,100.0],\"pre_call_flushes\":4}\\n'"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}

	var firstBrief, firstStatic string
	mock := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		if req.Iteration == 0 {
			firstBrief = req.Brief
			firstStatic = req.StaticPrefix
		}
		return ProposalResponse{CandidateSource: "ctrl kernel\n", Family: "noop"}
	}}
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:      ctrl,
		Cases:            []int{6},
		Strategy:         StrategyHillClimb,
		Budget:           1,
		Proposer:         mock,
		Adapter:          ar,
		Verifier:         c,
		OutputDir:        filepath.Join(tmp, "opt"),
		SkipT0:           true,
		PairedProcs:      4,
		PairedSamples:    4,
		TimingMode:       "warm",
		DisableEarlyStop: true,
		ProfileCmd:       []string{"/bin/sh", "-c", "echo \"case $2: 512 GB/s baseline-prof\"", "sh", "{source}", "{case}"},
	})
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	if sum.Telemetry.ProfileRuns < 1 {
		t.Fatalf("expected baseline profile run to be counted, got %+v", sum.Telemetry)
	}
	if !strings.Contains(firstBrief, "baseline-prof") && !strings.Contains(firstStatic, "baseline-prof") {
		t.Fatalf("expected baseline profile in iter 0 brief/static prefix; brief=%q static=%q", firstBrief, firstStatic)
	}
}
