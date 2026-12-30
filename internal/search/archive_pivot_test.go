package search

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestSelectHeterogeneousArchivePivotAndResidualDiagnosis(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	rootPath := filepath.Join(tmp, "root.py")
	specPath := filepath.Join(tmp, "spec.py")
	champPath := filepath.Join(tmp, "champ.py")
	if err := os.WriteFile(rootPath, []byte("def run(x): return x + 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(specPath, []byte("def run(x): return persistent_split_kv(x, stage=2, block=128)\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(champPath, []byte("def run(x): return single_pass_vec_add(x, vec=8, warp=4)\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	arch := NewArchive(StrategyMAPElites, 3, 2, 4)
	rootCand := &Candidate{
		ID:              "root",
		SourcePath:      rootPath,
		Valid:           true,
		CaseLatenciesUs: map[int]float64{0: 100, 1: 100, 2: 100},
	}
	arch.All = append(arch.All, rootCand,
		&Candidate{
			ID:              "c-s0001",
			ParentID:        "root",
			SourcePath:      specPath,
			Family:          "split-kv",
			Valid:           true,
			SpeedupPct:      20.0,
			CaseLatenciesUs: map[int]float64{0: 30, 1: 90, 2: 110},
		},
		&Candidate{
			ID:              "c-s0002",
			ParentID:        "root",
			SourcePath:      champPath,
			Family:          "vec-load",
			Valid:           true,
			SpeedupPct:      40.0,
			CaseLatenciesUs: map[int]float64{0: 70, 1: 50, 2: 50},
		},
	)
	arch.byID["root"] = rootCand
	arch.byID["c-s0001"] = arch.All[1]
	arch.byID["c-s0002"] = arch.All[2]

	if p := selectHeterogeneousArchivePivot(arch, []int{0, 1, 2}, 1, 2); p != nil {
		t.Fatalf("expected nil pivot below threshold, got %+v", p)
	}
	piv := selectHeterogeneousArchivePivot(arch, []int{0, 1, 2}, 2, 2)
	if piv == nil || piv.ParentID != "c-s0001" {
		t.Fatalf("expected pivot to c-s0001, got %+v", piv)
	}
	if len(piv.WinCases) != 1 || piv.WinCases[0] != 0 {
		t.Fatalf("expected WinCases=[0], got %+v", piv.WinCases)
	}
	if piv.CodeDissim <= 0.3 {
		t.Fatalf("expected high 5-gram code dissimilarity, got %.3f", piv.CodeDissim)
	}

	// First accepted GAIN with gain_vs_baseline_pct <= 0 must still reset trailing barren counter.
	gainZeroSubs := []store.Submission{
		{ID: "c-s0001", Purpose: "score", State: store.SubmissionDone, ResultJSON: `{"verdict":"INCORRECT"}`},
		{ID: "c-s0002", Purpose: "score", State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":0}`},
	}
	if b := computeTrailingBarren(gainZeroSubs); b != 0 {
		t.Fatalf("expected first GAIN with gain_vs_baseline_pct=0 to reset barren count, got %d", b)
	}

	// Infra-only failures produce nil ResidualDiagnosis.
	infraSubs := []store.Submission{
		{ID: "c-s0001", Purpose: "score", State: store.SubmissionInfra, Reason: "gpu unavailable"},
		{ID: "c-s0002", Purpose: "score", State: store.SubmissionVoid, Reason: "sealed file changed"},
	}
	if diag := buildOnlineResidualDiagnosis(infraSubs, false, 2, 2); diag != nil {
		t.Fatalf("expected nil ResidualDiagnosis for infra-only failures, got %+v", diag)
	}

	// Newest unmasked failure must drive ResidualDiagnosis (not the earliest failure).
	mixedSubs := []store.Submission{
		{ID: "c-s0001", Purpose: "score", State: store.SubmissionDone, ResultJSON: `{"verdict":"FAIL_COMPILE","error_stage":"compile","diagnostic":"syntax error"}`},
		{ID: "c-s0002", Purpose: "score", State: store.SubmissionDone, ResultJSON: `{"verdict":"INCORRECT","error_stage":"check","diagnostic":"numerical mismatch"}`},
	}
	latestDiag := buildOnlineResidualDiagnosis(mixedSubs, false, 2, 2)
	if latestDiag == nil || latestDiag.FailureType != "verification" {
		t.Fatalf("expected latest INCORRECT failure to yield FailureType=verification, got %+v", latestDiag)
	}
}

func TestCampaignServiceEndToEndArchivePivotAndResidualDiagnosis(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	tmp := t.TempDir()
	rootDir := filepath.Join(tmp, ".karsi")
	liveDir := harness.LiveHarnessDir(rootDir)
	if err := os.MkdirAll(liveDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(liveDir, "hint_policy.json"),
		[]byte(`{"max_failed_repairs":3,"micro_card_max_bytes":320,"synth_headroom_pct":1.5,"enable_stuck_breaker":true,"stagnation_pivot_turns":2}`),
		0o644); err != nil {
		t.Fatal(err)
	}

	basePath := filepath.Join(tmp, "kernel.py")
	if err := os.WriteFile(basePath, []byte("def run(x):\n    return x\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	writeCand := func(name, body string) string {
		p := filepath.Join(tmp, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}

	sealPath := writeCand("adapter_seal.py", "# mock adapter\n")
	svc := &CampaignService{
		Root:           rootDir,
		AllowSynthetic: true,
		FastWait:       -1,
		Prepare: func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) {
			return CampaignSpec{
				Optimize: OptimizeConfig{
					ControlPath:   a.Baseline,
					Cases:         []int{0, 1, 2},
					ObjectiveMode: "geomean",
					ArchSpec:      &verify.ArchSpec{Name: "gfx1100"},
				},
			}, []string{sealPath}, nil
		},
		Connect: func(spec CampaignSpec) (OptimizeConfig, func(), error) {
			cfg := spec.Optimize
			cfg.Adapter = &adapter.Runner{}
			return cfg, func() {}, nil
		},
	}

	startRaw, err := svc.Start(ctx, tools.CampaignStartArgs{
		Campaign: "e2e-pivot",
		Baseline: basePath,
	})
	if err != nil {
		t.Fatalf("svc.Start: %v", err)
	}
	startView := startRaw.(CampaignNextView)
	if startView.ResidualDiagnosis != nil || startView.ArchivePivot != nil {
		t.Fatalf("expected clean initial NextView, got pivot=%+v diag=%+v", startView.ArchivePivot, startView.ResidualDiagnosis)
	}

	db, err := store.Open(filepath.Join(rootDir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	campDir := filepath.Join(rootDir, "e2e-pivot")
	l, _, err := campaign.OpenLedger(ctx, db, campDir, "e2e-pivot")
	if err != nil {
		t.Fatal(err)
	}
	o := &openCampaign{Ledger: l, spec: CampaignSpec{Optimize: OptimizeConfig{ControlPath: basePath, Cases: []int{0, 1, 2}}}, baseline: basePath}

	recordScore := func(dedup, fam, srcPath, resultJSON string) SubmissionReply {
		t.Helper()
		b, rerr := os.ReadFile(srcPath)
		if rerr != nil {
			t.Fatal(rerr)
		}
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{
			CampaignID:   "e2e-pivot",
			DedupKey:     dedup,
			Purpose:      campaign.PurposeScore,
			ParentID:     "root",
			SourceSHA256: hashContent(string(b)),
			SourceExt:    ".py",
			Family:       fam,
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, _, err := db.ClaimNextSubmission(ctx, "e2e-pivot", "w1"); err != nil {
			t.Fatal(err)
		}
		if _, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{
			State:      store.SubmissionDone,
			GPUMillis:  500,
			ResultJSON: resultJSON,
		}); err != nil {
			t.Fatal(err)
		}
		sub, err = db.GetSubmission(ctx, sub.ID)
		if err != nil {
			t.Fatal(err)
		}
		rep, err := o.reply(ctx, sub)
		if err != nil {
			t.Fatal(err)
		}
		return rep
	}

	// 1. Two unmasked failures -> ResidualDiagnosis appears on both Submit reply and Next; consecutive Next throttles <hint>.
	f1 := writeCand("fail1.py", "def run(x):\n    return bad_one(x)\n")
	f2 := writeCand("fail2.py", "def run(x):\n    return bad_two(x)\n")
	_ = recordScore("d-f1", "vec", f1, `{"verdict":"INCORRECT","error_stage":"check","diagnostic":"numerical mismatch expected=0.123456 at /opt/secret/v.py"}`)
	repF2 := recordScore("d-f2", "vec", f2, `{"verdict":"INCORRECT","error_stage":"check","diagnostic":"numerical mismatch"}`)
	if repF2.NextState == nil || repF2.NextState.ResidualDiagnosis == nil {
		t.Fatalf("expected ResidualDiagnosis on Submit reply after 2 failures, got %+v", repF2.NextState)
	}
	n1Raw, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "e2e-pivot"})
	if err != nil {
		t.Fatal(err)
	}
	n1 := n1Raw.(CampaignNextView)
	if n1.ResidualDiagnosis == nil {
		t.Fatalf("expected ResidualDiagnosis on CampaignNextView after 2 failures")
	}
	n2Raw, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "e2e-pivot"})
	if err != nil {
		t.Fatal(err)
	}
	n2 := n2Raw.(CampaignNextView)
	for _, h := range n2.ToolHints() {
		if strings.Contains(h, "[ResidualDiagnosis:") {
			t.Fatalf("expected consecutive Next to throttle [ResidualDiagnosis] hint, got %v", n2.ToolHints())
		}
	}

	// 2. Seed archive with specialist c1 (wins case 0), overall champion c2 (different family & code), then 2 barren regressions.
	c1Path := writeCand("cand1.py", "def run(x):\n    return persistent_split_kv_specialist(x, stage=2, block=128)\n")
	c2Path := writeCand("cand2.py", "def run(x):\n    return single_pass_vec_add_champion(x, vec=8, warp=4)\n")
	arch := NewArchive(StrategyMAPElites, 3, 2, 4)
	rootC := &Candidate{ID: "root", SourcePath: basePath, Valid: true, CaseLatenciesUs: map[int]float64{0: 100, 1: 100, 2: 100}}
	c1 := &Candidate{ID: "e2e-pivot-s0003", ParentID: "root", SourcePath: c1Path, Family: "split-kv", Valid: true, SpeedupPct: 20, CaseLatenciesUs: map[int]float64{0: 30, 1: 90, 2: 110}}
	c2 := &Candidate{ID: "e2e-pivot-s0004", ParentID: "root", SourcePath: c2Path, Family: "vec-load", Valid: true, SpeedupPct: 40, CaseLatenciesUs: map[int]float64{0: 70, 1: 50, 2: 50}}
	arch.All = []*Candidate{rootC, c1, c2}
	arch.byID["root"], arch.byID[c1.ID], arch.byID[c2.ID] = rootC, c1, c2
	if err := arch.Save(filepath.Join(campDir, "state.json")); err != nil {
		t.Fatal(err)
	}

	repG1 := recordScore("d-g1", "split-kv", c1Path, `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":20}`)
	if repG1.NextState == nil || repG1.NextState.ResidualDiagnosis != nil {
		t.Fatalf("expected ResidualDiagnosis cleared once champion GAIN exists, got %+v", repG1.NextState)
	}
	_ = recordScore("d-g2", "vec-load", c2Path, `{"verdict":"GAIN","accepted":true,"gain_vs_baseline_pct":40}`)
	_ = recordScore("d-r1", "vec-load", writeCand("reg1.py", "def run(x):\n    return x * 2\n"), `{"verdict":"REGRESSION_VS_PARENT","gain_vs_baseline_pct":10}`)
	repR2 := recordScore("d-r2", "vec-load", writeCand("reg2.py", "def run(x):\n    return x * 3\n"), `{"verdict":"REGRESSION_VS_PARENT","gain_vs_baseline_pct":5}`)

	if repR2.NextState == nil || repR2.NextState.ArchivePivot == nil || repR2.NextState.ArchivePivot.ParentID != c1.ID {
		t.Fatalf("expected Submit NextState ArchivePivot=%s, got %+v", c1.ID, repR2.NextState)
	}
	if !strings.Contains(repR2.NextStep, c1.ID) {
		t.Fatalf("expected Submit NextStep to name pivot parent %s, got %q", c1.ID, repR2.NextStep)
	}
	n3Raw, err := svc.Next(ctx, tools.CampaignNextArgs{Campaign: "e2e-pivot"})
	if err != nil {
		t.Fatal(err)
	}
	n3 := n3Raw.(CampaignNextView)
	if n3.ArchivePivot == nil || n3.ArchivePivot.ParentID != c1.ID {
		t.Fatalf("expected Next ArchivePivot=%s, got %+v", c1.ID, n3.ArchivePivot)
	}
	if !strings.Contains(n3.NextStep, c1.ID) {
		t.Fatalf("expected NextStep to name pivot parent %s, got %q", c1.ID, n3.NextStep)
	}
}
