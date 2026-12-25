package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestCampaignSchedulerClosureAndEvidenceRefsAttribution(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "campaigns")
	devIdx := 2000 + int(lifecycleDevice.Add(1))

	harnessSh := filepath.Join(dir, "harness.sh")
	script := `#!/bin/sh
src="$2"
case "$1" in
compile) cp "$src" "$3" ;;
check) exit 0 ;;
bench) sed -n 's/.*latency_us = \([0-9]*\).*/[\1.0, \1.0, \1.0, \1.0]/p' "$src" ;;
inspect) echo '{"available":true,"cases":[{"case":1,"tensors":[{"name":"x","shape":[256],"dtype":"float32","numel":256}]}]}' ;;
esac
`
	if err := os.WriteFile(harnessSh, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	specPath := filepath.Join(dir, "spec.json")
	specBytes, _ := json.Marshal(adapter.CmdAdapterSpec{
		CompileCmd: []string{harnessSh, "compile", "{source}", "{artifact}"},
		CheckCmd:   []string{harnessSh, "check", "{source}"},
		BenchCmd:   []string{harnessSh, "bench", "{source}"},
		InspectCmd: []string{harnessSh, "inspect", "{cases}"},
	})
	if err := os.WriteFile(specPath, specBytes, 0o644); err != nil {
		t.Fatal(err)
	}

	basePath := filepath.Join(dir, "base.c")
	baseSrc := "static const int latency_us = 100;\nint k(int a) { return a + latency_us; }\n"
	if err := os.WriteFile(basePath, []byte(baseSrc), 0o644); err != nil {
		t.Fatal(err)
	}

	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	cli := buildCLIForSearch(t)

	svc := &CampaignService{
		WorkerCmd: idleWorkerCmd,
		Root:      root,
		FastWait:  -1, // run worker explicitly in-process below
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				AdapterSpec: specPath,
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{1},
					TimingMode:    "warm",
					PairedProcs:   2,
					PairedSamples: 2,
					SkipT0:        true,
					DeviceIndices: []int{devIdx},
					ArchSpec:      &verify.ArchSpec{Name: "cpu-test"},
				},
			}, []string{harnessSh, specPath}, nil
		},
		Connect: func(cs CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := cs.Optimize
			cfg.Adapter = &adapter.Runner{BridgeCmd: []string{cli, "adapter-cmd", "--spec", cs.AdapterSpec}}
			cfg.Verifier = vc
			return cfg, func() {}, nil
		},
	}

	if _, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign: "c-sched",
		Baseline: basePath,
	}); err != nil {
		t.Fatalf("Start: %v", err)
	}

	// Seed an active ACE playbook bullet so we can verify white-box evidence_refs attribution.
	db, err := store.Open(filepath.Join(root, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	if err := db.ApplyPlaybookDeltas(ctx, []store.PlaybookDelta{
		{Action: "add", Scope: "c-sched", Section: "tiling", Content: "Halve latency_us via vectorized tile."},
	}); err != nil {
		db.Close()
		t.Fatalf("ApplyPlaybookDeltas: %v", err)
	}
	bulletsBefore, err := db.ListActivePlaybookBullets(ctx, "c-sched", 10)
	db.Close()
	if err != nil || len(bulletsBefore) != 1 {
		t.Fatalf("expected 1 seeded bullet, got %+v err=%v", bulletsBefore, err)
	}
	bulletID := bulletsBefore[0].ID

	writeCand := func(name string, lat int) string {
		p := filepath.Join(dir, name)
		src := fmt.Sprintf("static const int latency_us = %d;\nint k(int a) { return a + latency_us; }\n", lat)
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}

	// 1. quick submission -> must persist scheduler_jobs row.
	zero := 0
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-sched", Path: writeCand("quick.c", 50), Parent: "root",
		Purpose: "quick", Cases: []int{1}, WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("Submit(quick): %v", err)
	}
	if err := svc.Worker(ctx, "c-sched", "w-quick"); err != nil {
		t.Fatalf("Worker(quick): %v", err)
	}
	db, _ = store.Open(filepath.Join(root, "campaigns.db"))
	jobsAfterQuick, _ := db.ListSchedulerJobs(ctx, "c-sched", 50)
	db.Close()
	if len(jobsAfterQuick) < 1 {
		t.Fatalf("expected >=1 scheduler_jobs row after quick submission, got %d", len(jobsAfterQuick))
	}

	// 2. ablate submission -> must persist additional scheduler_jobs row.
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-sched", Path: writeCand("ablate.c", 60), Parent: "root",
		Purpose: "ablate", Cases: []int{1}, WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("Submit(ablate): %v", err)
	}
	if err := svc.Worker(ctx, "c-sched", "w-ablate"); err != nil {
		t.Fatalf("Worker(ablate): %v", err)
	}
	db, _ = store.Open(filepath.Join(root, "campaigns.db"))
	jobsAfterAblate, _ := db.ListSchedulerJobs(ctx, "c-sched", 50)
	db.Close()
	if len(jobsAfterAblate) <= len(jobsAfterQuick) {
		t.Fatalf("expected new scheduler_jobs row after ablate submission (before=%d after=%d)", len(jobsAfterQuick), len(jobsAfterAblate))
	}

	// 3. score submission with explicit EvidenceRefs -> must persist scheduler_jobs row AND bump helpful_count on bulletID.
	if _, err := svc.Submit(ctx, tools.CampaignSubmitArgs{
		Campaign: "c-sched", Path: writeCand("score.c", 25), Parent: "root",
		Purpose: "score", Family: "tiling", Hypothesis: "4x faster tile",
		EvidenceRefs: []string{bulletID}, WaitSeconds: &zero,
	}); err != nil {
		t.Fatalf("Submit(score): %v", err)
	}
	if err := svc.Worker(ctx, "c-sched", "w-score"); err != nil {
		t.Fatalf("Worker(score): %v", err)
	}
	db, _ = store.Open(filepath.Join(root, "campaigns.db"))
	jobsAfterScore, _ := db.ListSchedulerJobs(ctx, "c-sched", 50)
	bulletsAfter, _ := db.ListActivePlaybookBullets(ctx, "c-sched", 10)
	db.Close()
	if len(jobsAfterScore) <= len(jobsAfterAblate) {
		t.Fatalf("expected new scheduler_jobs row after score submission (before=%d after=%d)", len(jobsAfterAblate), len(jobsAfterScore))
	}
	if len(bulletsAfter) != 1 || bulletsAfter[0].HelpfulCount < 1 {
		t.Fatalf("expected cited bullet %s helpful_count >= 1, got %+v", bulletID, bulletsAfter)
	}

	// 4. campaign_sweep -> must also execute through scheduler and add a scheduler_jobs row.
	maxTrials := 2
	if _, err := svc.Sweep(ctx, tools.CampaignSweepArgs{
		Campaign:  "c-sched",
		Mode:      "knobs",
		Parent:    "root",
		Params:    map[string][]string{"latency_us": {"40", "20"}},
		MaxTrials: &maxTrials,
	}); err != nil {
		t.Fatalf("Sweep: %v", err)
	}
	db, _ = store.Open(filepath.Join(root, "campaigns.db"))
	jobsAfterSweep, _ := db.ListSchedulerJobs(ctx, "c-sched", 50)
	db.Close()
	if len(jobsAfterSweep) <= len(jobsAfterScore) {
		t.Fatalf("expected new scheduler_jobs row after campaign_sweep (before=%d after=%d)", len(jobsAfterScore), len(jobsAfterSweep))
	}
}
