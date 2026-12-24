package search

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// Regression for review finding P1-statistics: the best candidate was never re-tested, so a
// lucky draw (winner's curse) became the reported champion. Here the candidate looks 20%
// faster on the loop's inputs but is identical on the fresh confirmation inputs.
func TestChampionConfirmationDemotesUnconfirmedWinner(t *testing.T) {
	t.Parallel()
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
		DeviceIndices:    []int{1000 + int(lifecycleDevice.Add(1))},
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
	t.Parallel()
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
		DeviceIndices:    []int{1000 + int(lifecycleDevice.Add(1))},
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

// Regression for Colab A100 confirmation bug: when T1Resident is active during search or
// runOptimizationDropout, confirmChampion must close T1Resident before spawning isolated
// confirmation subprocesses so the lingering resident worker is not flagged as a foreign
// GPU compute process (foreign_procs_before=1 -> CHECK_MEASUREMENT).
func TestConfirmChampionClosesResidentWorkerBeforeIsolatedRetest(t *testing.T) {
	t.Parallel()
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	cli := buildCLIForSearch(t)
	tmp := t.TempDir()

	pidFile := filepath.Join(tmp, "resident.pid")
	workerSh := filepath.Join(tmp, "resident_worker.sh")
	workerBody := "#!/bin/sh\n" +
		"echo $$ > \"" + pidFile + "\"\n" +
		"while IFS= read -r line; do\n" +
		"  id=$(printf '%s' \"$line\" | sed -n 's/.*\"id\":\"\\([^\"]*\\)\".*/\\1/p')\n" +
		"  src=$(printf '%s' \"$line\" | sed -n 's/.*\"source\":\"\\([^\"]*\\)\".*/\\1/p')\n" +
		"  us=100.0\n" +
		"  if grep -q fast \"$src\" 2>/dev/null; then us=50.0; fi\n" +
		"  one=$(printf '{\"native_signature\":\"sig-%s\",\"correct\":true,\"compile_ok\":true,\"samples_us\":[%s,%s,%s,%s],\"median_us\":%s,\"pre_call_flushes\":4}' \"$us\" \"$us\" \"$us\" \"$us\" \"$us\" \"$us\")\n" +
		"  printf '{\"id\":\"%s\",\"ok\":true,\"result\":%s,\"results\":{\"1\":%s}}\\n' \"$id\" \"$one\" \"$one\"\n" +
		"done\n"
	if err := os.WriteFile(workerSh, []byte(workerBody), 0o755); err != nil {
		t.Fatal(err)
	}
	rw := &adapter.ResidentWorker{Cmd: []string{"/bin/sh", workerSh}}
	defer rw.Close()

	ctrl := filepath.Join(tmp, "ctrl.txt")
	_ = os.WriteFile(ctrl, []byte("ctrl\nline2\n"), 0o644)
	// During confirmation (seed >= 21000000), the resident worker must have started earlier (pidFile exists)
	// AND must already be dead (kill -0 fails)!
	bench := "seed=\"$2\"; if [ \"$seed\" -ge 21000000 ]; then " +
		"if [ ! -f \"" + pidFile + "\" ]; then echo 'resident worker never ran' >&2; exit 3; fi; " +
		"if kill -0 \"$(cat \"" + pidFile + "\")\" 2>/dev/null; then echo 'resident worker PID still alive during isolated confirm' >&2; exit 2; fi; " +
		"fi; " +
		"if grep -q fast \"$1\"; then base=50; else base=100; fi; " +
		"printf '{\"samples_us\":[%s.0,%s.0,%s.0,%s.0],\"pre_call_flushes\":4}\\n' $base $base $base $base"
	spec := adapter.CmdAdapterSpec{
		CompileCmd: []string{"/bin/sh", "-c", "cp \"$1\" \"$2\"", "sh", "{source}", "{artifact}"},
		BenchCmd:   []string{"/bin/sh", "-c", bench, "sh", "{source}", "{seed}"},
	}
	sb, _ := json.Marshal(spec)
	specPath := filepath.Join(tmp, "spec.json")
	_ = os.WriteFile(specPath, sb, 0o644)
	ar := &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", specPath}}

	mock := &MockProposer{Fn: func(req ProposalRequest) ProposalResponse {
		return ProposalResponse{CandidateSource: "fast\nline2_extra\n", Family: "vec"}
	}}
	sum, err := RunOptimize(context.Background(), OptimizeConfig{
		ControlPath:      ctrl,
		Cases:            []int{1},
		Strategy:         StrategyHillClimb,
		Budget:           1,
		Proposer:         mock,
		Adapter:          ar,
		T1Resident:       rw,
		SearchResidentT2: true,
		EnableDropout:    true,
		Verifier:         c,
		OutputDir:        filepath.Join(tmp, "opt"),
		SkipT0:           true,
		PairedProcs:      4,
		PairedSamples:    4,
		DeviceIndices:    []int{1000 + int(lifecycleDevice.Add(1))},
		TimingMode:       "warm",
		DisableEarlyStop: true,
	})
	if err != nil {
		t.Fatalf("RunOptimize: %v", err)
	}
	if !sum.Telemetry.ChampionConfirmed {
		t.Fatalf("expected champion to be CONFIRMED after closing T1Resident, got telemetry=%+v best=%+v", sum.Telemetry, sum.Best)
	}
}

func TestSummarizeMeasurementReasonsSurfacesForeignProcsInNoisyFriction(t *testing.T) {
	verdicts := []verify.VerdictResult{
		{
			Case:    1,
			Verdict: "NOISY",
			Reasons: []string{
				"control env[0]: 1 foreign compute process(es) shared the GPU during timing (foreign_procs_before)",
				"control env[1]: 1 foreign compute process(es) shared the GPU during timing (foreign_procs_before)",
				"candidate env[0]: 1 foreign compute process(es) shared the GPU during timing (foreign_procs_before)",
				"FWER Bonferroni adjusted (m=22, z=3.841)",
			},
		},
	}
	reason := summarizeMeasurementReasons(verdicts)
	if !strings.Contains(reason, "1 foreign compute process(es) shared the GPU") || strings.Contains(reason, "FWER Bonferroni") {
		t.Fatalf("unexpected measurement reason summary: %q", reason)
	}
	resBytes, _ := json.Marshal(ScoreOutcome{
		Verdict:    "NOISY",
		Reason:     reason,
		Diagnostic: reason,
	})
	sub := store.Submission{
		ID:         "rmsq-fp8-a100-s0002",
		CampaignID: "rmsq-fp8-a100",
		Seq:        2,
		Purpose:    "score",
		State:      store.SubmissionDone,
		ResultJSON: string(resBytes),
	}
	frics := submissionFrictions(nil, sub)
	if len(frics) != 1 || !strings.Contains(frics[0].Text, "1 foreign compute process(es)") {
		t.Fatalf("expected noisy friction to surface foreign compute process cause, got %+v", frics)
	}

	// Retrying a Retryable=true submission (historical fp8-fmoe-a100-s0004 -> s0005) must NOT trigger stuck-loop:duplicate-source,
	// whereas repeating a non-retryable terminal failure with identical source/purpose MUST trigger it.
	sRetry0 := store.Submission{
		ID: "fp8-fmoe-a100-s0004", CampaignID: "fp8-fmoe-a100", Seq: 4, Purpose: "score",
		SourceSHA256: "abc123", State: store.SubmissionDone, Retryable: true,
		ResultJSON: `{"verdict":"EVALUATION_ERROR"}`,
	}
	sRetry1 := store.Submission{
		ID: "fp8-fmoe-a100-s0005", CampaignID: "fp8-fmoe-a100", Seq: 5, Purpose: "score",
		SourceSHA256: "abc123", State: store.SubmissionDone, Retryable: false,
		ResultJSON: `{"verdict":"GAIN","accepted":true}`,
	}
	for _, f := range submissionFrictions([]store.Submission{sRetry0}, sRetry1) {
		if strings.Contains(f.Signature, "stuck-loop") {
			t.Fatalf("unexpected stuck-loop friction on legal retry of Retryable submission: %+v", f)
		}
	}
	sNonRetry0 := sRetry0
	sNonRetry0.Retryable = false
	sNonRetry0.ResultJSON = `{"verdict":"REGRESSION_VS_PARENT"}`
	gotDup := false
	for _, f := range submissionFrictions([]store.Submission{sNonRetry0}, sRetry1) {
		if f.Signature == "stuck-loop:duplicate-source" {
			gotDup = true
		}
	}
	if !gotDup {
		t.Fatalf("expected stuck-loop:duplicate-source when repeating non-retryable REGRESSION_VS_PARENT")
	}
}
