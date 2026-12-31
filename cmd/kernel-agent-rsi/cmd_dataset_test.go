package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/bench"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCampaignFinishAutoArchivesToDatasetAndCLIHarvestSuite(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	base := f.write("base.c", kernelSource(100, ""))
	fast := f.write("fast.c", kernelSource(40, "/* vectorized */"))

	var startView map[string]any
	f.run(&startView, "start", "--campaign", "live-arch-c1", "--adapter-spec", f.spec, "--config", f.cfg, "--baseline", base)

	var subRep map[string]any
	f.run(&subRep, "submit", "--campaign", "live-arch-c1", "--parent", "root", "--purpose", "score", "--path", fast, "--family", "vectorize", "--hypothesis", "halve latency", "--wait", "30")

	var finRep map[string]any
	f.run(&finRep, "finish", "--campaign", "live-arch-c1", "--wait", "30")

	// Acceptance criterion 5: campaign finish automatically writes full sources & normalized run/steps into <root>/dataset.
	dsDir := store.DatasetDir(f.root)
	if err := datarsi.VerifyCorpusIntegrity(dsDir); err != nil {
		t.Fatalf("VerifyCorpusIntegrity after campaign finish: %v", err)
	}
	runs, err := datarsi.ReadCorpusRuns(dsDir, datarsi.VisibilityPublic)
	if err != nil {
		t.Fatalf("ReadCorpusRuns: %v", err)
	}
	found := false
	for _, r := range runs {
		if r.RunID == "live-arch-c1" {
			found = true
			if r.CompletenessTier != datarsi.CompletenessFull || r.FullSourceSteps == 0 {
				t.Fatalf("expected T_full auto-archived campaign with full source blobs, got %+v", r)
			}
			if r.SpeedupVsBase < 2.0 {
				t.Fatalf("expected speedup_vs_base >= 2.0x (100us -> 40us), got %.3f", r.SpeedupVsBase)
			}
		}
	}
	if !found {
		t.Fatalf("campaign live-arch-c1 missing from auto-archived dataset runs: %+v", runs)
	}

	// Foreign flag rejection check (W1 CLI surface contract).
	badOut, badErr := f.command("rsi", "harvest", "--arm", "A_raw").CombinedOutput()
	if badErr == nil || !strings.Contains(string(badOut), "not defined") {
		t.Fatalf("expected rsi harvest to reject foreign --arm flag, got err=%v out=%s", badErr, badOut)
	}

	// Plant a mixed JSONL with public MACA arch, explicit nda-private marker, AND nested slice of /root/... paths to verify CLI transparency + NDA isolation.
	rootSlash := "/" + "root/secret_karsi/worker.py"
	mixedJSONL := strings.Join([]string{
		`{"lesson":"C600 WSM cliff","arch":["xcore1500","c600","maca"],"operators":"mla_paged_decode","evidence":"131072 B"}`,
		`{"lesson":"NDA prototype check","arch":["nda-private"],"operators":"proto_op","evidence":"internal"}`,
		`{"lesson":"RDNA3 stall check","arch":["gfx1100"],"operators":"rms_norm","procs":[{"pid":12,"cmd":"python3 ` + rootSlash + `"}]}`,
	}, "\n") + "\n"
	f.write("campaigns/mixed_lessons.jsonl", mixedJSONL)

	// End-to-end CLI subprocess test for `rsi harvest` + `bench suite` + strict leak-check.
	harvestOutDir := filepath.Join(f.dir, "harvested-ds")
	pubDoc := filepath.Join(f.dir, "dataset-catalog.json")
	hCmd := f.command("rsi", "harvest", "--db", f.root, "--out-dir", harvestOutDir, "--out", pubDoc, "--strict")
	var hNote strings.Builder
	hCmd.Stderr = &hNote
	hOut, hErr := hCmd.Output()
	if hErr != nil {
		t.Fatalf("rsi harvest CLI failed: %v\n%s", hErr, hNote.String())
	}
	if !strings.Contains(hNote.String(), "not in the dataset") {
		t.Errorf("rsi harvest did not name the folders with unknown .json files: %q", hNote.String())
	}
	var hParsed struct {
		Catalog        datarsi.CorpusCatalog        `json:"catalog"`
		BenchmarkSuite bench.BenchmarkSuiteManifest `json:"benchmark_suite"`
		T0Audit        *harness.T0Audit             `json:"t0_audit"`
	}
	if err := json.Unmarshal(hOut, &hParsed); err != nil {
		t.Fatalf("parse rsi harvest output: %v\n%s", err, hOut)
	}
	if a := hParsed.T0Audit; a == nil || a.FasterKernels == 0 || len(a.Rejected) != 0 {
		t.Errorf("t0_audit = %+v; want the faster kernels of the harvested campaign, none of them rejected", a)
	}
	if hParsed.Catalog.DedupedRuns == 0 || len(hParsed.Catalog.UnparsedErrors) != 0 || hParsed.Catalog.PrivateRuns == 0 {
		t.Fatalf("unexpected harvest catalog (expected private run isolated): %+v", hParsed.Catalog)
	}
	// Verify incremental campaign finish into an existing harvested dataset preserves TotalFilesInspected & DBInlineSourceCampaigns.
	hOut2, hErr2 := f.command("rsi", "harvest", "--db", f.root, "--out-dir", dsDir, "--strict").CombinedOutput()
	if hErr2 != nil {
		t.Fatalf("rsi harvest into campaign dsDir failed: %v\n%s", hErr2, hOut2)
	}
	beforeCat, err := datarsi.LoadCorpusCatalog(dsDir)
	if err != nil {
		t.Fatal(err)
	}
	f.run(&startView, "start", "--campaign", "live-arch-c2", "--adapter-spec", f.spec, "--config", f.cfg, "--baseline", base)
	f.run(&subRep, "submit", "--campaign", "live-arch-c2", "--parent", "root", "--purpose", "score", "--path", fast, "--family", "vectorize", "--hypothesis", "second run", "--wait", "30")
	f.run(&finRep, "finish", "--campaign", "live-arch-c2", "--wait", "30")
	afterCat, err := datarsi.LoadCorpusCatalog(dsDir)
	if err != nil {
		t.Fatal(err)
	}
	if afterCat.TotalFilesInspected < beforeCat.TotalFilesInspected || afterCat.PrivateRuns < beforeCat.PrivateRuns {
		t.Fatalf("incremental finish clobbered catalog stats: before=%+v after=%+v", beforeCat, afterCat)
	}
	if err := datarsi.VerifyCorpusIntegrity(dsDir); err != nil {
		t.Fatalf("VerifyCorpusIntegrity after incremental finish: %v", err)
	}

	suiteOut := filepath.Join(f.dir, "standalone-suite")
	bOut, bErr := f.command("bench", "suite", "--file", harvestOutDir, "--out-dir", suiteOut, "--arch", "gfx1100").CombinedOutput()
	if bErr != nil {
		t.Fatalf("bench suite CLI failed: %v\n%s", bErr, bOut)
	}
	if _, err := bench.VerifyBenchmarkSuite(suiteOut); err != nil {
		t.Fatalf("VerifyBenchmarkSuite on CLI output: %v", err)
	}
}
