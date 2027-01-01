package main

import (
	"encoding/json"
	"errors"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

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

	typo := filepath.Join(f.dir, "datset")
	if out, err := f.command("bench", "suite", "--file", typo).CombinedOutput(); err == nil {
		t.Errorf("bench suite accepted a dataset that does not exist: %s", out)
	}
	if _, err := os.Stat(typo); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("bench suite created the mistyped dataset folder: %v", err)
	}

	// The suite reads every table, so it must wait for a writer that is replacing them.
	unlock, err := datarsi.LockDataset(t.Context(), harvestOutDir)
	if err != nil {
		t.Fatal(err)
	}
	suiteOut := filepath.Join(f.dir, "standalone-suite")
	bCmd := f.command("bench", "suite", "--file", harvestOutDir, "--out-dir", suiteOut, "--arch", "gfx1100")
	var bOut strings.Builder
	bCmd.Stdout, bCmd.Stderr = &bOut, &bOut
	if err := bCmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- bCmd.Wait() }()
	select {
	case err := <-done:
		t.Errorf("bench suite read the tables of a locked dataset (%v)", err)
		done <- err
	case <-time.After(time.Second):
	}
	unlock()
	if bErr := <-done; bErr != nil {
		t.Fatalf("bench suite CLI failed: %v\n%s", bErr, bOut.String())
	}
	if _, err := bench.VerifyBenchmarkSuite(suiteOut); err != nil {
		t.Fatalf("VerifyBenchmarkSuite on CLI output: %v", err)
	}
}

// The README of the public dataset gives its readers a command that checks a clone. A clone has the public partition,
// the tracks and the published catalog. It has no CATALOG.json and no private partition.
func TestReadmeCommandChecksACloneOfThePublicDataset(t *testing.T) {
	t.Parallel()
	script, err := os.ReadFile("../../scripts/sync_github_dataset.sh") // writes that README
	if err != nil {
		t.Fatal(err)
	}
	command := regexp.MustCompile(`(?m)^\./bin/kernel-agent-rsi (bench .*)$`).FindSubmatch(script)
	if command == nil {
		t.Fatal("the README of the public dataset has no command that checks a clone")
	}

	f := newCampaignFixture(t)
	dataset, catalog := filepath.Join(f.dir, "dataset"), filepath.Join(f.dir, "dataset-catalog.json")
	if err := os.Mkdir(filepath.Join(f.dir, "runs"), 0o755); err != nil {
		t.Fatal(err)
	}
	f.write("runs/kernel.py", "def kernel(x):\n    return x\n")
	f.write("runs/op_report.json", `{"campaign_id": "published-1", "operator": "rms_norm", "confirmation": "CONFIRMED", "vs_ref": 2,
		"submissions": [{"id": "published-1-s0001", "file": "kernel.py", "parent": "root"}]}`)
	// The public tables differ in length, and one row is private, so no count can stand in for another.
	f.write("runs/lessons.jsonl", `{"lesson":"stall","arch":["gfx1100"],"operators":"rms_norm","evidence":"x"}
{"lesson":"spill","arch":["gfx1100"],"operators":"rms_norm","evidence":"y"}
{"lesson":"kept back","arch":["nda-private"],"operators":"proto_op","evidence":"x"}
`)
	if out, err := f.command("rsi", "harvest", "--db", filepath.Join(f.dir, "runs"), "--out-dir", dataset, "--out", catalog, "--strict").CombinedOutput(); err != nil {
		t.Fatalf("rsi harvest: %v\n%s", err, out)
	}
	sources, err := filepath.Glob(filepath.Join(dataset, "public/blobs/sha256/*/*"))
	if err != nil || len(sources) != 1 {
		t.Fatalf("want one published source, got %v (%v)", sources, err)
	}
	source, err := filepath.Rel(dataset, sources[0])
	if err != nil {
		t.Fatal(err)
	}

	dropRow := func(path string) error {
		raw, err := os.ReadFile(path)
		_, rest, _ := strings.Cut(string(raw), "\n")
		return errors.Join(err, os.WriteFile(path, []byte(rest), 0o644))
	}
	leak := func(text string) func(string) error {
		return func(path string) error {
			raw, err := os.ReadFile(path)
			return errors.Join(err, os.WriteFile(path, []byte(strings.ReplaceAll(string(raw), "rms_norm", text)), 0o644))
		}
	}
	for _, tc := range []struct {
		name, file string
		damage     func(path string) error
		want       string // in the error, and "" when the clone is whole
	}{
		{"whole", "", nil, ""},
		{"a run is gone", "public/runs.jsonl", dropRow, "run count"},
		{"a step is gone", "public/steps.jsonl", dropRow, "step count"},
		{"a measurement is gone", "public/measurements.jsonl", dropRow, "measurement count"},
		{"a table is gone", "public/measurements.jsonl", os.Remove, "public/measurements.jsonl"},
		{"a source is gone", source, os.Remove, source},
		{"a source differs", source, func(path string) error { return os.WriteFile(path, []byte("x"), 0o644) }, source},
		{"a row has a host path", "public/steps.jsonl", leak("/" + "root/x"), "leaked host path"},
		{"a row has a token", "public/steps.jsonl", leak("gh" + "p_" + strings.Repeat("a", 20)), "leaked secret token"},
		{"a row is private", "public/runs.jsonl", leak("nda-private"), "leaked restricted"},
		{"the catalog is gone", "dataset-catalog.json", os.Remove, "dataset-catalog.json"},
	} {
		clone := t.TempDir()
		if err := errors.Join(
			os.CopyFS(filepath.Join(clone, "public"), os.DirFS(filepath.Join(dataset, "public"))),
			os.CopyFS(filepath.Join(clone, "benchmarks"), os.DirFS(filepath.Join(dataset, "benchmarks"))),
			os.Link(catalog, filepath.Join(clone, "dataset-catalog.json")),
		); err != nil {
			t.Fatal(err)
		}
		if tc.damage != nil {
			if err := tc.damage(filepath.Join(clone, tc.file)); err != nil {
				t.Fatal(err)
			}
		}
		before := snapshotFiles(t, clone)
		args := strings.Fields(string(command[1]))
		for i, a := range args {
			args[i] = strings.Replace(a, "/path/to/karsi-dataset", clone, 1)
		}
		out, err := f.command(args...).CombinedOutput()
		if tc.want != "" {
			if err == nil || !strings.Contains(string(out), tc.want) {
				t.Errorf("%s: want a failure that names %q, got %v:\n%s", tc.name, tc.want, err, out)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v\n%s", tc.name, err, out)
		}
		after, manifest := snapshotFiles(t, clone), filepath.Join(clone, "benchmarks", bench.BenchManifestFile)
		before[manifest] = after[manifest] // holds the time of the build
		if !maps.Equal(before, after) {
			t.Errorf("%s: the command changed the clone: %d files before, %d after", tc.name, len(before), len(after))
		}
	}
}

// A sync publishes rows and a commit. The rows must come from the program of this checkout, and the commit must show the
// identity that the checkout states. Git makes one from the login and the host name when a clone has none.
func TestSyncScriptPublishesWithTheProgramAndIdentityOfItsCheckout(t *testing.T) {
	t.Parallel()
	script, err := os.ReadFile("../../scripts/sync_github_dataset.sh")
	if err != nil {
		t.Fatal(err)
	}
	f := newCampaignFixture(t)
	for _, d := range []string{"checkout/bin", "checkout/docs", "checkout/scratch/runs", "checkout/scripts", "stubs"} {
		if err := os.MkdirAll(filepath.Join(f.dir, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	checkout, remote := filepath.Join(f.dir, "checkout"), filepath.Join(f.dir, "remote", "owner", "dataset.git")
	target := f.write("checkout/scripts/sync_github_dataset.sh", string(script))
	f.write("checkout/bin/kernel-agent-rsi", "#!/bin/sh\necho 'this program is older than the sources' >&2\nexit 1\n")
	f.write("checkout/Makefile", "build:\n\tln -sf '"+f.bin+"' bin/kernel-agent-rsi\n")
	f.write("checkout/scratch/runs/kernel.py", "def kernel(x):\n    return x\n")
	f.write("checkout/scratch/runs/op_report.json", `{"campaign_id": "published-1", "operator": "rms_norm", "confirmation": "CONFIRMED", "vs_ref": 2,
		"submissions": [{"id": "published-1-s0001", "file": "kernel.py", "parent": "root"}]}`)
	// No request can leave this machine: git takes the address of GitHub for a local folder, speaks no network protocol,
	// and the GitHub client is a stub.
	f.write("stubs/gh", "#!/bin/sh\nexit 1\n")
	// A GIT_DIR of the caller, as in a hook, would point the git calls below at a real repository.
	own := slices.DeleteFunc(f.command().Env, func(kv string) bool { return strings.HasPrefix(kv, "GIT_") })
	env := append(own, "PATH="+filepath.Join(f.dir, "stubs")+string(os.PathListSeparator)+os.Getenv("PATH"),
		"GIT_ALLOW_PROTOCOL=file", "GIT_CONFIG_NOSYSTEM=1", "LC_ALL=C",
		"GIT_CONFIG_GLOBAL="+f.write("gitconfig", "[url \"file://"+filepath.Join(f.dir, "remote")+"/\"]\n\tinsteadOf = https://github.com/\n"))
	run := func(name string, args ...string) (string, error) {
		cmd := exec.Command(name, args...)
		cmd.Dir, cmd.Env = f.dir, env
		out, err := cmd.CombinedOutput()
		return string(out), err
	}
	git := func(args ...string) string {
		out, err := run("git", args...)
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
		return strings.TrimSpace(out)
	}
	git("init", "-q", "--bare", "-b", "main", remote)
	git("init", "-q", checkout)

	publish := func() (string, error) { return run("sh", target, "--repo", "owner/dataset") }
	for _, tc := range []struct{ name, user, email, want string }{
		{"no identity", "", "", "set user.name"},
		{"an empty name", " ", "publisher@example.com", "empty ident name"},
		{"the alias of a private host", "Publisher", "publisher@homeserver", "identity of its commit"},
	} {
		if tc.user != "" {
			git("-C", checkout, "config", "user.name", strings.TrimSpace(tc.user))
			git("-C", checkout, "config", "user.email", tc.email)
		}
		if out, err := publish(); err == nil || !strings.Contains(out, tc.want) {
			t.Errorf("%s: want a refusal that says %q, got %v:\n%s", tc.name, tc.want, err, out)
		}
		if refs := git("-C", remote, "for-each-ref"); refs != "" {
			t.Fatalf("%s: the refused sync published %s", tc.name, refs)
		}
	}
	git("-C", checkout, "config", "user.email", "publisher@example.com")
	if out, err := publish(); err != nil {
		t.Fatalf("sync: %v\n%s", err, out)
	}
	if got := git("-C", remote, "log", "--format=%an <%ae> %cn <%ce>", "main"); got != "Publisher <publisher@example.com> Publisher <publisher@example.com>" {
		t.Errorf("the public commit shows %q", got)
	}
	if rows := git("-C", remote, "show", "main:public/runs.jsonl"); !strings.Contains(rows, "published-1") {
		t.Errorf("the published run is missing: %s", rows)
	}
}
