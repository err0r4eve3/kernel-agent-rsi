package search

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

// A campaign gets its own sealed copy of the shared rules together with the names that failed elsewhere. The shared
// file stays as it is, so that no other campaign gets rules from a dataset that it does not read.
func TestStartSealsTheNamesThatFailedElsewhere(t *testing.T) {
	shared := t.TempDir()
	t.Setenv(store.SharedDatasetEnv, shared)
	src := "def run(kernel, x):\n    kernel[(1,)](x, maxnreg=64)\n    return x\n"
	sha := hashContent(src)
	blob := filepath.Join("blobs", sha+".py")
	writeDatasetSteps(t, shared, datarsi.CorpusStep{StepID: "far-s1", RunID: "far", ArchTag: "gfx1100", Verdict: "FAIL_COMPILE", SourceExt: ".py",
		SourceSHA256: sha, BlobRelPath: blob, Failure: "KeyError: 'Keyword argument maxnreg was specified but unrecognised'"})
	full := filepath.Join(shared, datarsi.VisibilityPublic, blob)
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(full, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	svc, base := newLongEffTestService(t, t.TempDir(), "def eval_latency_for_case(src, c):\n    return 100.0\n")
	path := store.VerifierRulesPathInDir(store.RSIDir(svc.Root))
	var named string // the folder with rules that the config names
	prepare := svc.Prepare
	svc.Prepare = func(a tools.CampaignStartArgs) (CampaignSpec, []string, error) { // as the program does it
		spec, seal, err := prepare(a)
		spec.Optimize.VerifierRulesDir = named
		for _, dir := range []string{named, store.RSIDir(svc.Root)} {
			if _, serr := os.Stat(store.VerifierRulesPathInDir(dir)); dir != "" && serr == nil {
				return spec, append(seal, store.VerifierRulesPathInDir(dir)), err
			}
		}
		return spec, seal, err
	}
	start := func(id string) (ids []string, friction string) {
		t.Helper()
		if _, err := svc.Start(t.Context(), tools.CampaignStartArgs{Campaign: id, Baseline: base}); err != nil {
			t.Fatal(err)
		}
		db, err := store.Open(store.CampaignsDBPath(svc.Root))
		if err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		contract, err := db.GetCampaignContract(t.Context(), id)
		if err != nil {
			t.Fatal(err)
		}
		dir := filepath.Join(svc.Root, id)
		rules, err := harness.LoadVerifierRules(dir)
		if err != nil {
			t.Fatal(err)
		}
		for _, r := range rules {
			ids = append(ids, r.ID)
		}
		raw, err := os.ReadFile(store.VerifierRulesPathInDir(dir))
		if len(rules) > 0 && (err != nil || contract.VerifierRulesSHA256 != hashContent(string(raw))) {
			t.Errorf("%s: the contract does not name the rules: %q, %v", id, contract.VerifierRulesSHA256, err)
		}
		sealed, err := db.ListSealedManifests(t.Context(), id)
		if err != nil {
			t.Fatal(err)
		}
		want := strings.TrimPrefix(store.VerifierRulesPathInDir(dir), "/")
		if named != "" {
			want = strings.TrimPrefix(store.VerifierRulesPathInDir(named), "/")
		}
		for _, m := range sealed {
			if strings.HasSuffix(m.RelPath, store.VerifierRulesFile) && m.RelPath != want {
				t.Errorf("%s seals the rules of others: %s", id, m.RelPath)
			}
		}
		if !slices.ContainsFunc(sealed, func(m store.SealedEntry) bool { return m.RelPath == want }) {
			t.Errorf("%s does not seal its rules: %+v", id, sealed)
		}
		frictions, err := db.ListFrictions(t.Context(), id)
		if err != nil {
			t.Fatal(err)
		}
		for _, fr := range frictions {
			friction += fr.Signature + " " + fr.Text + "\n"
		}
		return ids, friction
	}
	const name = "ER-API-ROCM-ARG-MAXNREG"
	if ids, friction := start("no-shared-rules"); !slices.Equal(ids, []string{name}) || strings.Contains(friction, "name_rules") {
		t.Errorf("without shared rules: %v, %s", ids, friction)
	}

	hand, _ := json.Marshal([]harness.VerifierRule{{ID: "ER-HAND", Pattern: "forbidden", Severity: "error"}})
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, hand, 0o644); err != nil {
		t.Fatal(err)
	}
	if ids, _ := start("shared-rules"); !slices.Equal(ids, []string{"ER-HAND", name}) {
		t.Errorf("with shared rules: %v", ids)
	}
	if raw, err := os.ReadFile(path); err != nil || string(raw) != string(hand) {
		t.Errorf("the shared rules changed: %s, %v", raw, err)
	}

	named = t.TempDir()
	if err := os.WriteFile(store.VerifierRulesPathInDir(named), []byte("[]"), 0o644); err != nil {
		t.Fatal(err)
	}
	if ids, _ := start("named-rules"); len(ids) > 0 {
		t.Errorf("the config names its rules, and the campaign got others: %v", ids)
	}

	named = ""
	if err := os.Remove(full); err != nil {
		t.Fatal(err)
	}
	if ids, friction := start("damaged-dataset"); !slices.Equal(ids, []string{"ER-HAND"}) || !strings.Contains(friction, "rsi:name_rules_failed") || !strings.Contains(friction, "far-s1") {
		t.Errorf("with a damaged dataset: %v, %s", ids, friction)
	}
}
