package search

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

func writeDatasetSteps(t *testing.T, dir string, steps ...datarsi.CorpusStep) {
	t.Helper()
	var b strings.Builder
	for _, st := range steps {
		raw, err := json.Marshal(st)
		if err != nil {
			t.Fatal(err)
		}
		b.Write(append(raw, '\n'))
	}
	path := filepath.Join(dir, datarsi.VisibilityPublic, datarsi.CorpusStepsFile)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

func datasetStep(id, verdict string, change func(*datarsi.CorpusStep)) datarsi.CorpusStep {
	st := datarsi.CorpusStep{StepID: id, RunID: "far", Purpose: "quick", State: "done", OriginRegime: datarsi.OriginAutonomousAgent,
		Visibility: datarsi.VisibilityPublic, ArchTag: "gfx1100", OperatorID: "ring_shift", Hypothesis: "tile the ring", Verdict: verdict, SourceSHA256: "sha-" + id}
	if change != nil {
		change(&st)
	}
	return st
}

func TestDatasetAttemptsKeepIsolation(t *testing.T) {
	shared := t.TempDir()
	t.Setenv(store.SharedDatasetEnv, shared)
	writeDatasetSteps(t, shared,
		datasetStep("wrong", "FAIL_CHECK", nil),
		datasetStep("win-quick", "PASS_FASTER", func(s *datarsi.CorpusStep) { s.SourceSHA256 = "win"; s.Seq = 1 }),
		datasetStep("win-score", "GAIN", func(s *datarsi.CorpusStep) { s.SourceSHA256 = "win"; s.Seq = 2; s.Purpose = "score" }),
		datasetStep("win-confirm", "CONFIRMED", func(s *datarsi.CorpusStep) {
			s.SourceSHA256, s.Seq, s.Purpose, s.Hypothesis = "win", 3, "confirm", ""
		}),
		datasetStep("lone", "GAIN", nil),
		datasetStep("refuted", "GAIN", func(s *datarsi.CorpusStep) { s.SourceSHA256 = "ref"; s.Seq = 1 }),
		datasetStep("refuted-confirm", "NOT_CONFIRMED", func(s *datarsi.CorpusStep) { s.SourceSHA256, s.Seq, s.Purpose = "ref", 2, "confirm" }),
		datasetStep("cuda", "GAIN", func(s *datarsi.CorpusStep) { s.ArchTag = "sm_89" }),
		datasetStep("no-arch", "GAIN", func(s *datarsi.CorpusStep) { s.ArchTag = "" }),
		datasetStep("private", "GAIN", func(s *datarsi.CorpusStep) { s.Visibility = datarsi.VisibilityPrivate }),
		datasetStep("synthetic", "GAIN", func(s *datarsi.CorpusStep) { s.OriginRegime = datarsi.OriginSyntheticCI }),
		datasetStep("void", "VOID", func(s *datarsi.CorpusStep) { s.State = "void" }),
		datasetStep("noisy", "NOISY", nil),
		datasetStep("amd-rx7900xtx-1", "GAIN", nil),
	)
	svc := &CampaignService{Root: t.TempDir()}
	ids := func(q tools.AttemptQuery) []string {
		t.Helper()
		q.Query, q.Options.Limit = "tile the ring", 50
		hits, err := svc.SearchAttempts(context.Background(), q)
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, h := range hits {
			out = append(out, h.ID)
		}
		slices.Sort(out)
		return out
	}
	gfx := memory.RecallOptions{Arch: "gfx1100"}
	if got, want := ids(tools.AttemptQuery{Options: gfx}), []string{"amd-rx7900xtx-1", "lone", "refuted", "win-score", "wrong"}; !slices.Equal(got, want) {
		t.Errorf("hits = %v, want %v", got, want)
	}
	// An evicted quick test takes its later score along, and IDs with a host alias match their public form.
	gfx.ExcludedIDs = map[string]bool{"ep:win-quick": true}
	if got, want := ids(tools.AttemptQuery{Options: gfx, Skip: map[string]bool{"winHome-1": true}}), []string{"lone", "refuted", "wrong"}; !slices.Equal(got, want) {
		t.Errorf("hits after eviction = %v, want %v", got, want)
	}
	if got := ids(tools.AttemptQuery{Options: memory.RecallOptions{Arch: "gfx1100", HoldoutTask: "other_op"}}); len(got) != 0 {
		t.Errorf("a holdout shows dataset attempts, whose operator names are not reliable: %v", got)
	}
	read := func(id string) string {
		t.Helper()
		item, err := svc.ReadAttempt(context.Background(), id, 1, 80, tools.AttemptQuery{Options: memory.RecallOptions{Arch: "gfx1100"}})
		if err != nil {
			t.Fatal(err)
		}
		if item == nil {
			return ""
		}
		return item.Content
	}
	if got := read("win-quick"); !strings.Contains(got, "verdict: PASS_FASTER\n") {
		t.Errorf("a confirmed source is marked unconfirmed, or the folded test is not readable: %s", got)
	}
	if got := read("lone"); !strings.Contains(got, "GAIN (unconfirmed)") {
		t.Errorf("a win without a re-test must say so: %s", got)
	}
	if got := read("refuted"); !strings.Contains(got, "GAIN (a re-test did not confirm it)") {
		t.Errorf("a refuted win must say so: %s", got)
	}
	for _, id := range []string{"cuda", "no-arch", "private", "synthetic", "void"} {
		if got := read(id); got != "" {
			t.Errorf("read(%s) = %s", id, got)
		}
	}
}

func TestDatasetAttemptSourceAndDamage(t *testing.T) {
	shared := t.TempDir()
	t.Setenv(store.SharedDatasetEnv, shared)
	src := "void ring(void) {}\n"
	sum := sha256.Sum256([]byte(src))
	sha := hex.EncodeToString(sum[:])
	const blob = "blobs/ring.c"
	writeDatasetSteps(t, shared,
		datasetStep("full", "GAIN", func(s *datarsi.CorpusStep) { s.SourceSHA256, s.BlobRelPath, s.SourceExt = sha, blob, ".c" }),
		datasetStep("diff", "GAIN", func(s *datarsi.CorpusStep) { s.BlobRelPath, s.DiffHunk = "blobs/gone.c", "+ int a;" }),
		datasetStep("forged", "GAIN", func(s *datarsi.CorpusStep) { s.BlobRelPath = blob }),
		datasetStep("escape", "GAIN", func(s *datarsi.CorpusStep) { s.BlobRelPath = "../../secret" }),
	)
	path := filepath.Join(shared, datarsi.VisibilityPublic, filepath.FromSlash(blob))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	svc := &CampaignService{Root: t.TempDir()}
	for id, want := range map[string]string{"full": "source (c):\n" + src, "diff": "diff to the parent:\n+ int a;"} {
		item, err := svc.ReadAttempt(context.Background(), id, 1, 80, tools.AttemptQuery{})
		if err != nil || item == nil || !strings.Contains(item.Content+"\n", strings.TrimSpace(want)) {
			t.Errorf("read(%s) = %+v, %v", id, item, err)
		}
	}
	for _, id := range []string{"forged", "escape"} {
		if item, err := svc.ReadAttempt(context.Background(), id, 1, 80, tools.AttemptQuery{}); err == nil {
			t.Errorf("read(%s) gives a source that is not the recorded one: %+v", id, item)
		}
	}

	// A damaged shared dataset is reported, and the readable one still answers.
	writeDatasetSteps(t, store.DatasetDir(svc.Root), datasetStep("own", "GAIN", nil))
	if err := os.WriteFile(filepath.Join(shared, datarsi.VisibilityPublic, datarsi.CorpusStepsFile), []byte("{broken\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	hits, err := svc.SearchAttempts(context.Background(), tools.AttemptQuery{Query: "tile the ring"})
	if err == nil || len(hits) != 1 || hits[0].ID != "own" {
		t.Errorf("hits = %v, err = %v", hits, err)
	}
	t.Setenv(store.SharedDatasetEnv, "none")
	if hits, err := svc.SearchAttempts(context.Background(), tools.AttemptQuery{Query: "tile the ring"}); err != nil || len(hits) != 1 {
		t.Errorf("with the shared dataset off: hits = %v, err = %v", hits, err)
	}
}

// An agent does not search a history that nobody mentions, so the first screen says what is there.
func TestFirstScreenNamesThePastAttemptsOnThisChip(t *testing.T) {
	shared := t.TempDir()
	t.Setenv(store.SharedDatasetEnv, shared)
	on := func(op string) func(*datarsi.CorpusStep) { return func(s *datarsi.CorpusStep) { s.OperatorID = op } }
	writeDatasetSteps(t, shared,
		datasetStep("a1", "GAIN", on("attention")),
		datasetStep("a1-quick", "PASS_FASTER", func(s *datarsi.CorpusStep) { s.OperatorID, s.SourceSHA256 = "attention", "sha-a1" }),
		datasetStep("a2", "PASS_SLOWER", on("attention")),
		datasetStep("r1", "PASS_FASTER", nil),
		datasetStep("mine", "GAIN", func(s *datarsi.CorpusStep) { s.RunID = "this" }),
		datasetStep("cuda", "GAIN", func(s *datarsi.CorpusStep) { s.ArchTag = "sm_89" }),
	)
	svc := &CampaignService{Root: t.TempDir()}
	line := func(opt memory.RecallOptions) string {
		t.Helper()
		got, err := svc.pastAttemptsRoute(context.Background(), "this", "ring_shift", opt)
		if err != nil {
			t.Fatal(err)
		}
		return got
	}
	got := line(memory.RecallOptions{Arch: "gfx1100"})
	for _, want := range []string{"tested 3 candidates on gfx1100, 2 of them faster", "(ring_shift x1, attention x2)", "recall(query="} {
		if !strings.Contains(got, want) {
			t.Errorf("%q lacks %q", got, want)
		}
	}
	for name, opt := range map[string]memory.RecallOptions{
		"another chip": {Arch: "xcore1500"}, "no chip": {}, "a held-out task": {Arch: "gfx1100", HoldoutTask: "ring_shift"},
	} {
		if got := line(opt); got != "" {
			t.Errorf("%s: %q", name, got)
		}
	}
}

// The text of a compile failure starts with the frames of the harness. A hit has room for 420 bytes, so it must
// lead with the exception.
func TestAnAttemptSaysWhyItFailed(t *testing.T) {
	const why = "NameError('q is not defined')"
	shared := t.TempDir()
	t.Setenv(store.SharedDatasetEnv, shared)
	writeDatasetSteps(t, shared, datasetStep("far-1", "FAIL_COMPILE", func(s *datarsi.CorpusStep) { s.Failure = why }))

	ctx := context.Background()
	svc := &CampaignService{Root: t.TempDir()}
	db, err := store.Open(store.CampaignsDBPath(svc.Root))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, store.Campaign{ID: "near"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, store.CampaignContract{CampaignID: "near", ConfigJSON: "{}", BaselineSHA256: "b"}); err != nil {
		t.Fatal(err)
	}
	sub, _, err := db.ReserveSubmission(ctx, store.Submission{CampaignID: "near", Purpose: "quick", DedupKey: "1", Attempt: 1, SourceSHA256: "s", SourceExt: ".py", Hypothesis: "tile the ring"})
	if err != nil {
		t.Fatal(err)
	}
	frames := strings.Repeat("  File \"fi_harness.py\", line 1819, in measure_case\n    return fn(*args)\n", 30)
	result, err := json.Marshal(map[string]any{"verdict": "FAIL_COMPILE", "error_stage": "compile",
		"errors": []string{"cases [1]: Traceback (most recent call last):\n" + frames + "    o = tl.dot(q, hs)\n               ^\n" + why}})
	if err != nil {
		t.Fatal(err)
	}
	if ok, err := db.FinishSubmission(ctx, sub.ID, store.SubmissionOutcome{State: store.SubmissionDone, ResultJSON: string(result)}); err != nil || !ok {
		t.Fatal(ok, err)
	}

	hits, err := svc.SearchAttempts(ctx, tools.AttemptQuery{Query: "tile the ring"})
	if err != nil || len(hits) != 2 {
		t.Fatalf("hits = %v, err = %v", hits, err)
	}
	for _, h := range hits {
		if !strings.Contains(h.Snippet, "failure: "+why) {
			t.Errorf("%s does not say why the kernel failed: %s", h.ID, h.Snippet)
		}
	}
	item, err := svc.ReadAttempt(ctx, sub.ID, 1, 80, tools.AttemptQuery{})
	if err != nil || item == nil || strings.Count(item.Content, why) < 2 {
		t.Errorf("the attempt lacks its reason, or the end of the error text: %+v, %v", item, err)
	}
	if sub, err = db.GetSubmission(ctx, sub.ID); err != nil {
		t.Fatal(err)
	}
	if got := summarizeSubmission(sub).Failure; got != why {
		t.Errorf("the list of recent submissions gives %q as the reason", got)
	}
}
