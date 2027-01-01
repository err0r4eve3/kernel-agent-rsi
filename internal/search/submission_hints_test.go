package search

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestSubmitInlineAblateHintAndIRPathResolution(t *testing.T) {
	dir := t.TempDir()
	candSHA := "aaaaaaaaaaaaaaaa1111111111111111"
	parentSHA := "bbbbbbbbbbbbbbbb2222222222222222"
	o := &openCampaign{
		Ledger: &campaign.Ledger{
			ID:  "camp-hints",
			Dir: dir,
		},
		baseline: filepath.Join(dir, "base.py"),
		contract: store.CampaignContract{BaselineSHA256: parentSHA},
	}

	// 1. Inline ablation rubric hint fires on first trigger and watermark-throttles immediately after.
	allSubs := []store.Submission{
		{ID: "s0001", ParentID: "root", SourceSHA256: parentSHA, Purpose: campaign.PurposeScore, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT"}`},
		{ID: "s0002", ParentID: "root", SourceSHA256: candSHA, Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: `{"verdict":"PASS_SLOWER_THAN_PARENT"}`},
	}
	rubs := rsi.DiagnoseCampaignSubmissionsWithPolicy(allSubs, nil, 3)
	hints1 := throttleSubmitRubricHints(dir, o.baseline, "root", rubs)
	joined1 := strings.Join(textsOf(hints1), "\n")
	if !strings.Contains(joined1, `purpose="ablate"`) {
		t.Fatalf("expected inline ablate hint on >=2 unrewarded submissions with 0 ablations, got %q", joined1)
	}
	markShown(dir, textsOf(hints1), hints1)
	if hints2 := throttleSubmitRubricHints(dir, o.baseline, "root", rubs); len(hints2) != 0 {
		t.Fatalf("expected watermark throttling on immediate repeat, got %v", hints2)
	}

	// 2. IR files in eval/shared-caches resolve into concrete diag_ir paths.
	candDir := filepath.Join(dir, "eval", "shared-caches", "cache-"+candSHA[:16])
	parentDir := filepath.Join(dir, "eval", "shared-caches", "cache-"+parentSHA[:16])
	_ = os.MkdirAll(candDir, 0o755)
	_ = os.MkdirAll(parentDir, 0o755)
	candIR := filepath.Join(candDir, "kern.ttgir")
	parentIR := filepath.Join(parentDir, "kern.ttgir")
	_ = os.WriteFile(candIR, []byte("module {}\n"), 0o644)
	_ = os.WriteFile(parentIR, []byte("module {}\n"), 0o644)

	gotHints := buildSubmissionHintsWithContext(o, allSubs[1], nil, allSubs, false)
	gotJoined := strings.Join(gotHints, "\n")
	if !strings.Contains(gotJoined, "diag_ir(path=") || !strings.Contains(gotJoined, candIR) || !strings.Contains(gotJoined, parentIR) {
		t.Fatalf("expected resolved diag_ir paths on stagnation, got %q", gotJoined)
	}

	// 3. profile=true hint is suppressed on compiler_static when no vendor profiler passed,
	//    and emitted when a vendor profiler is available.
	_ = os.Remove(candIR)
	profSub := store.Submission{
		ID:           "s0003",
		ParentID:     "root",
		SourceSHA256: candSHA,
		Purpose:      campaign.PurposeQuick,
		State:        store.SubmissionDone,
		ResultJSON:   `{"verdict":"PASS_SLOWER_THAN_PARENT","profile":"[resident+static_ir] tier=compiler_static n_regs=64"}`,
	}
	noVendor := strings.Join(buildSubmissionHintsWithContext(o, profSub, nil, allSubs, false), "\n")
	if strings.Contains(noVendor, "profile=true") {
		t.Fatalf("expected profile=true suppressed when only static_ir ran and no vendor profiler passed, got %q", noVendor)
	}
	withVendor := strings.Join(buildSubmissionHintsWithContext(o, profSub, nil, allSubs, true), "\n")
	if !strings.Contains(withVendor, "profile=true") {
		t.Fatalf("expected profile=true emitted when vendor profiler is available, got %q", withVendor)
	}
}

func TestDedupSubmissionWireProfile(t *testing.T) {
	prof := "[resident+static_ir] tier=compiler_static n_regs=64 compact hotspot"
	out := SubmissionReply{
		SubmissionView: SubmissionView{
			Result: json.RawMessage(`{"verdict":"GAIN","gain_vs_baseline_pct":12.5,"profile":"` + prof + `"}`),
		},
		HotspotProfile: prof,
		NextState: &SubmissionNextState{
			ParentID:       "s0001",
			HotspotProfile: prof,
		},
	}
	dedupSubmissionWireProfile(&out, false)
	if !strings.Contains(string(out.Result), `"profile"`) {
		t.Fatalf("expected canonical result.profile preserved for ScoreOutcome contract, got %s", out.Result)
	}
	if out.HotspotProfile != "" || out.NextState.HotspotProfile != "" {
		t.Fatalf("expected duplicate HotspotProfile copies stripped, got top=%q next=%q", out.HotspotProfile, out.NextState.HotspotProfile)
	}
	if out.NextState.ProfileTier != "compiler_static" {
		t.Fatalf("expected ProfileTier preserved, got %q", out.NextState.ProfileTier)
	}
	// Explicit profile=true keeps top-level and NextState hotspot fields.
	exp := SubmissionReply{
		SubmissionView: SubmissionView{
			Result: json.RawMessage(`{"verdict":"GAIN","profile":"` + prof + `"}`),
		},
		HotspotProfile: prof,
		NextState: &SubmissionNextState{
			ParentID:       "s0001",
			HotspotProfile: prof,
		},
	}
	dedupSubmissionWireProfile(&exp, true)
	if exp.HotspotProfile == "" || exp.NextState.HotspotProfile == "" {
		t.Fatalf("expected explicit hotspot preserved, got top=%q next=%q", exp.HotspotProfile, exp.NextState.HotspotProfile)
	}
	// A distinct champion hotspot on NextState is preserved even when current result.profile is non-empty.
	diffChamp := SubmissionReply{
		SubmissionView: SubmissionView{
			Result: json.RawMessage(`{"verdict":"REGRESSION","profile":"[resident+static_ir] candidate regressed"}`),
		},
		NextState: &SubmissionNextState{
			ParentID:       "s0001",
			HotspotProfile: "[resident+static_ir] champion hotspot stage1=70%",
		},
	}
	dedupSubmissionWireProfile(&diffChamp, false)
	if diffChamp.NextState.HotspotProfile == "" {
		t.Fatalf("expected distinct champion hotspot on NextState retained")
	}
}

func TestQuickEvalDiagHintPrioritizesPrimaryNumericalFailureOverStridedView(t *testing.T) {
	r := &optimizeRun{
		cfg: OptimizeConfig{Cases: []int{1}},
	}
	// Primary [A] numerical error alongside [strided_view] must point to [A]/[B] first.
	both := r.quickEvalReport(filepath.Join(t.TempDir(), "draft.py"), []int{1}, caseMeasurements{
		results: map[int]adapter.MeasureResult{
			1: {
				Correct:     false,
				ErrorStage:  "check",
				CheckStderr: "output[A]: 2914/8192 elements outside tol | lse[A]: got -1e+30 want 3.87 | [strided_view] canary touched",
			},
		},
	}, nil, "", nil)
	if hint, _ := both["diag_hint"].(string); !strings.Contains(hint, "[A]/[B]") || strings.Contains(strings.ToLower(hint), "non-contiguous [strided_view]") {
		t.Fatalf("expected primary [A]/[B] diag_hint when both [A] and [strided_view] failed, got %q", hint)
	}
	// [strided_view] alone still surfaces the explicit stride hint.
	onlyStrided := r.quickEvalReport(filepath.Join(t.TempDir(), "draft.py"), []int{1}, caseMeasurements{
		results: map[int]adapter.MeasureResult{
			1: {
				Correct:     false,
				ErrorStage:  "check",
				CheckStderr: "[strided_view] output[strided_view] mismatch",
			},
		},
	}, nil, "", nil)
	if hint, _ := onlyStrided["diag_hint"].(string); !strings.Contains(hint, "[strided_view]") {
		t.Fatalf("expected [strided_view] diag_hint when only strided_view failed, got %q", hint)
	}
}

func TestDescribeTensorIncludesNonSyntheticRangeAndRule(t *testing.T) {
	vf := 0.093
	mn, mx := -1.0, 16127.0
	got := describeTensor(adapter.WorkloadTensor{
		Name: "sparse_indices", DType: "int32", Shape: []int64{62, 2048}, Stride: []int64{2048, 1},
		ValidFraction: &vf, ValidRule: "index >= 0", Min: &mn, Max: &mx, SyntheticValues: false,
	})
	if !strings.Contains(got, "index >= 0") || !strings.Contains(got, "range=[-1..16127]") {
		t.Fatalf("expected valid_rule and integer range in describeTensor, got %q", got)
	}
	syn := describeTensor(adapter.WorkloadTensor{
		Name: "q_nope", DType: "bfloat16", Shape: []int64{62, 16, 512},
		Min: &mn, Max: &mx, SyntheticValues: true,
	})
	if strings.Contains(syn, "range=") || !strings.Contains(syn, "(random values)") {
		t.Fatalf("synthetic tensor should keep compact random values tag, got %q", syn)
	}
}

// The advice waits for the first correct submission, however many failures come first, and then keeps its interval.
func TestStageAdviceInterval(t *testing.T) {
	t.Parallel()
	const slower, broken = `{"verdict":"PASS_SLOWER"}`, `{"verdict":"COMPILE_ERROR"}`
	var subs []store.Submission
	var due []int
	for i, res := range []string{slower, broken, broken, slower, slower, broken, slower, slower, slower, broken, slower} {
		s := store.Submission{ID: fmt.Sprintf("s%04d", i), Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: res}
		subs = append(subs, s)
		if stageAdviceDue(s, subs) {
			due = append(due, i)
		}
	}
	if want := []int{3, 8}; !slices.Equal(due, want) {
		t.Fatalf("due at %v, want %v", due, want)
	}
	if !stageAdviceDue(subs[3], subs) || stageAdviceDue(subs[4], subs) {
		t.Fatal("a second read of a submission gives another answer")
	}
	gain := store.Submission{ID: "s0098", Purpose: campaign.PurposeScore, State: store.SubmissionDone, ResultJSON: `{"verdict":"GAIN","gain_vs_baseline_pct":5}`}
	first := store.Submission{ID: "s0099", Purpose: campaign.PurposeQuick, State: store.SubmissionDone, ResultJSON: slower}
	if stageAdviceDue(first, append(subs, gain, first)) {
		t.Fatal("one turn after a gain is no stagnation")
	}
}

// A reply shows three hints at most. The hints after the third were marked as given and never came again.
func TestAHintThatTheLimitCutsOffStaysDue(t *testing.T) {
	dir := t.TempDir()
	view := CampaignNextView{
		Campaign:          "c",
		Parent:            CampaignParent{ID: "root"},
		Cases:             []CampaignCase{{Case: 1}, {Case: 2}, {Case: 3}},
		AnchorCases:       []int{1, 3},
		ActiveFrictions:   []string{"eval.oom-loop"},
		RegressedCases:    []RegressedCase{{Case: 2, FasterCandidateID: "s0001", RatioToArchiveBest: 0.8}},
		ArchivePivot:      &ArchivePivotSuggestion{ParentID: "s0001", TrailingBarren: 3, Why: "faster on case 2"},
		ResidualDiagnosis: &datarsi.TeacherDiagnosis{FailureType: "tail", Hypothesis: "h", NextDirection: "d"},
	}
	seen := make(map[string]int)
	for range 3 {
		for _, h := range throttleNextHints(dir, view, "lead") {
			seen[h]++
		}
	}
	if want := 1 + 5; len(seen) != want || seen["lead"] != 3 {
		t.Fatalf("want the lead in each reply and 5 hints, got %d: %v", len(seen)-1, seen)
	}
	for h, n := range seen {
		if h != "lead" && n != 1 {
			t.Errorf("%d times: %s", n, h)
		}
	}
}

// One read error replaced the news and the read positions of every worker with an empty inbox.
func TestATeamInboxThatCannotBeReadKeepsItsContent(t *testing.T) {
	dir, work := t.TempDir(), t.TempDir()
	sub := store.Submission{ID: "s0001", Purpose: campaign.PurposeQuick, State: store.SubmissionQueued}
	registerSubmissionIntent(dir, "1", filepath.Join(work, "k.py"), sub, true)
	path := filepath.Join(dir, teamInboxFilename)
	whole, err := os.ReadFile(path)
	if err != nil || !strings.Contains(string(whole), "[TeamIntent]") {
		t.Fatalf("no news in the inbox: %s, %v", whole, err)
	}
	broken := whole[:len(whole)-4]
	if err := os.WriteFile(path, broken, 0o644); err != nil {
		t.Fatal(err)
	}
	sub.ID = "s0002"
	registerSubmissionIntent(dir, "1", filepath.Join(work, "k.py"), sub, true)
	recordAndCollectTeamDelta(dir, "2", filepath.Join(t.TempDir(), "k.py"), sub, harness.HintPolicy{}, &SubmissionReply{})
	if kept, err := os.ReadFile(path); err != nil || string(kept) != string(broken) {
		t.Errorf("the inbox was replaced: %s, %v", kept, err)
	}
}
