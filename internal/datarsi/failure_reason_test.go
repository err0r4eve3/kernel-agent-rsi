package datarsi

import (
	"context"
	"encoding/json"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// rootHome is a host path that no file of this repository may spell out.
const rootHome = "/ro" + "ot/"

// failedResults are texts that real campaigns recorded, shortened, with the line that says why the kernel failed.
var failedResults = map[string]struct {
	result map[string]any
	want   string
}{
	"a launch option that the backend does not know": {
		map[string]any{"verdict": "FAIL_COMPILE", "error_stage": "compile", "errors": []string{
			"cases [1]: KeyError: 'Keyword argument maxnreg was specified but unrecognised'",
			"cases [2 3 4 5 6]: skipped after case 1 compile failure: KeyError: 'Keyword argument maxnreg was specified but unrecognised'"}},
		"KeyError: 'Keyword argument maxnreg was specified but unrecognised'"},
	"a Triton error that names its exception": {
		map[string]any{"verdict": "FAIL_COMPILE", "error_stage": "compile", "errors": []string{
			"cases [1]: triton.compiler.errors.CompilationError: at 44:15:\n    gate = tl.where(keep, tl.exp(gdiff), 0.0)\n    o = tl.dot(q, hs) * tl.exp(gg)[:, None]\n               ^\nNameError('q is not defined')"}},
		"NameError('q is not defined')"},
	"a Triton error without the name of an exception": {
		map[string]any{"verdict": "FAIL_COMPILE", "error_stage": "compile", "errors": []string{
			"cases [1]: Traceback (most recent call last):\n  File \"" + rootHome + "venv/triton/language/core.py\", line 43, in wrapper\n    return fn(*args, **kwargs)\n           ^^^^^^^^^^^^^^^^^^^\n  File \"core.py\", line 2126, in load\n...[truncated]...\n        idx = tl.load(sp_ptr + t * ss0, other=-1)\n              ^\n`other` cannot be provided without `mask`"}},
		"`other` cannot be provided without `mask`"},
	"a shared memory limit": {
		map[string]any{"verdict": "FAIL_COMPILE", "error_stage": "compile", "errors": []string{
			"cases [1]: Traceback (most recent call last):\n  File \"" + rootHome + "pkg/fi_harness.py\", line 1562, in measure_case\n    errors = _run_candidate_checks(\n             ^^^^^^^^^^^^^^^^^^^^^^\ntriton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 65536."}},
		"triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 131072, Hardware limit: 65536."},
	"wrong numbers behind a note of the harness": {
		map[string]any{"verdict": "FAIL_CHECK", "errors": []string{
			"cases [1 8]: compiled 2 kernel binaries for cases [1, 8]\nWarning: Resource leak detected by SharedSignalPool, 2 Signals leaked.\ncheck-multi failed: case 1 lse[A]: 16/16 elements outside atol=0.0001"}},
		"check-multi failed: case 1 lse[A]: 16/16 elements outside atol=0.0001"},
	"a static rule": {
		map[string]any{"error_stage": "lint", "lint_result": map[string]any{"errors": []map[string]any{
			{"rule_id": "KP39", "severity": "error", "line": 168, "message": "graph-capture-host-sync: '.item()' triggers device-to-host sync"}}}},
		"KP39: graph-capture-host-sync: '.item()' triggers device-to-host sync"},
	"a corner case": {
		map[string]any{"verdict": "FAIL_CORNER_CHECK", "corner_error": "corner[near_tie].out0: 3/512 integer elements mismatch"},
		"corner[near_tie].out0: 3/512 integer elements mismatch"},
	"the frames of a traceback without its end": {
		map[string]any{"verdict": "COMPILE_ERROR", "stage": "T1", "reason": "T1 compile failed on case=1",
			"diagnostic": "Traceback (most recent call last):\nFile \"" + rootHome + "pkg/fi_harness.py\", line 634, in measure_case\nouts_a = as_tuple(fn(**inputs))"},
		""},
	"a slower kernel": {
		map[string]any{"verdict": "REGRESSION", "reason": "GAIN on some case but another case REGRESSED"}, ""},
	"a faster kernel": {map[string]any{"verdict": "GAIN", "gain_vs_baseline_pct": 40.0}, ""},
}

func TestFailureReasonFindsTheLineThatSaysWhy(t *testing.T) {
	t.Parallel()
	for name, tc := range failedResults {
		raw, err := json.Marshal(tc.result)
		if err != nil {
			t.Fatal(err)
		}
		if got := FailureReason(string(raw)); got != tc.want {
			t.Errorf("%s: got %q, want %q", name, got, tc.want)
		}
	}
	if got := FailureReason("{broken"); got != "" {
		t.Errorf("a broken record has a reason: %q", got)
	}
}

// Without the reason, a dataset can say that a kernel failed to build and no later campaign can learn from it.
func TestDatasetKeepsTheReasonOfAFailure(t *testing.T) {
	t.Parallel()
	ctx, ws := context.Background(), t.TempDir()
	db, err := store.Open(filepath.Join(ws, "scan", "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "c1"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "c1", ConfigJSON: "{}", BaselineSHA256: "b"}); err != nil {
		t.Fatal(err)
	}
	want := make(map[string]string) // by step
	record := func(name string, result map[string]any, reason string) {
		t.Helper()
		raw, err := json.Marshal(result)
		if err != nil {
			t.Fatal(err)
		}
		sub, _, err := db.ReserveSubmission(ctx, store.Submission{CampaignID: "c1", Purpose: "score", DedupKey: name, Attempt: 1, SourceSHA256: name, SourceExt: ".py"})
		if err != nil {
			t.Fatal(err)
		}
		if ok, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(raw)}); err != nil || !ok {
			t.Fatal(ok, err)
		}
		want[sub.ID] = reason
	}
	for name, tc := range failedResults {
		record(name, tc.result, tc.want)
	}
	record("a host path", map[string]any{"verdict": "COMPILE_ERROR", "stage": "T1", "diagnostic": "FileNotFoundError: no such file " + rootHome + "pkg/a.py"},
		"FileNotFoundError: no such file <path>")
	out := filepath.Join(ws, "out")
	if err := ArchiveCampaignToDataset(ctx, db, "c1", filepath.Join(ws, "scan"), out, ""); err != nil {
		t.Fatal(err)
	}
	steps, err := ReadCorpusSteps(out, VisibilityPublic)
	if err != nil {
		t.Fatal(err)
	}
	if len(steps) != len(want) {
		t.Fatalf("got %d steps, want %d", len(steps), len(want))
	}
	for _, st := range steps {
		if st.Failure != want[st.StepID] {
			t.Errorf("%s: got %q, want %q", st.StepID, st.Failure, want[st.StepID])
		}
	}
	if err := VerifyCorpusIntegrity(out); err != nil {
		t.Error(err)
	}
}
