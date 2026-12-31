package memory

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func readRLVRByID(t *testing.T, path string) map[string]RLVRRecord {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	byID := map[string]RLVRRecord{}
	for _, ln := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		var r RLVRRecord
		if err := json.Unmarshal([]byte(ln), &r); err != nil {
			t.Fatal(err)
		}
		byID[r.EpisodeID] = r
	}
	return byID
}

func TestExportRLVRPreservesNegativesAndFiltersZeroVariance(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st := openTestMemoryStore(t)

	pairedGain := []byte(`{"rows":[],"verdicts":[{"case":1,"verdict":"GAIN","mean_reduction_pct":12.0}]}`)
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-win", Kind: "experiment", Parent: "p0", Cases: []string{"1"}, Family: "vec4",
		Verdict: "GAIN", Summary: "vec4 win", ControlSrc: "int a;", CandidateSrc: "int4 a;", PairedJSON: pairedGain,
	})
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-hack", Kind: "experiment", Parent: "p0", Cases: []string{"1"}, Family: "bypass",
		Verdict: "REJECTED_T0", Summary: "tried subprocess", Trace: "KP01 banned import",
	})
	// Zero-variance group (single INCONCLUSIVE sample).
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-flat", Kind: "experiment", Parent: "p1", Cases: []string{"2"}, Family: "noop",
		Verdict: "INCONCLUSIVE", Summary: "flat",
	})

	outPath := filepath.Join(tmp, "rlvr.jsonl")
	sum, err := st.ExportRLVR(RLVRExportOptions{
		OutPath:               outPath,
		DropZeroVarianceGroup: true,
		IncludeSources:        true,
		RewardSchedule:        "linear",
	})
	if err != nil {
		t.Fatalf("ExportRLVR failed: %v", err)
	}
	if sum.Exported != 2 || sum.PositiveCount != 1 || sum.AntiHackNegatives != 1 || sum.DroppedZeroVarGrps != 1 {
		t.Fatalf("unexpected export summary: %+v", sum)
	}

	f, err := os.Open(outPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	var rows []RLVRRecord
	for sc.Scan() {
		var r RLVRRecord
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		rows = append(rows, r)
	}
	if len(rows) != 2 {
		t.Fatalf("expected 2 JSONL rows, got %d", len(rows))
	}
	if rows[0].Reward <= 1.0 || !strings.Contains(rows[0].CandidateSrc, "int4") {
		t.Fatalf("unexpected positive row: %+v", rows[0])
	}
	if !rows[1].IsAntiHackNegative || rows[1].Reward >= 0 {
		t.Fatalf("unexpected anti-hack negative row: %+v", rows[1])
	}
}

func TestExportRLVRBestStepAntiLeakageAndProfilerDiag(t *testing.T) {
	t.Parallel()
	tmp := t.TempDir()
	st := openTestMemoryStore(t)

	fakeKey := "sk-" + "abcdefghijklmnopqrstuvwxyz012345"
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-p0-mid", Kind: "experiment", Parent: "p0", Cases: []string{"1"}, Family: "tile",
		Verdict: "GAIN", Summary: "mid step", PairedJSON: []byte(`{"rows":[],"verdicts":[{"case":1,"verdict":"GAIN","mean_reduction_pct":10.0}]}`),
	})
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-p0-best", Kind: "experiment", Parent: "p0", Cases: []string{"1"}, Family: "tile",
		Verdict: "GAIN", Summary: "best step",
		PairedJSON: []byte(`{"rows":[],"verdicts":[{"case":1,"verdict":"GAIN","mean_reduction_pct":20.0}]}`),
		Metadata: map[string]string{
			"bottleneck":    "shared_mem_lds",
			"resource_diff": "smem -32768B, leaked=" + fakeKey,
		},
	})
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-p0-hack", Kind: "experiment", Parent: "p0", Cases: []string{"1"}, Family: "bypass",
		Verdict: "REJECTED_T0", Summary: "bad edit", Trace: "KP01",
	})
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-p1-best", Kind: "experiment", Parent: "p1", Cases: []string{"2"}, Family: "vec4",
		Verdict: "GAIN", Summary: "p1 gain", PairedJSON: []byte(`{"rows":[],"verdicts":[{"case":2,"verdict":"GAIN","mean_reduction_pct":50.0}]}`),
	})
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-p1-mid", Kind: "experiment", Parent: "p1", Cases: []string{"2"}, Family: "vec4",
		Verdict: "INCONCLUSIVE", Summary: "p1 flat",
	})

	outPath := filepath.Join(tmp, "rlvr_best.jsonl")
	sum, err := st.ExportRLVR(RLVRExportOptions{
		OutPath:               outPath,
		BestStepOnly:          true,
		KeepAntiHackNegatives: true,
		SplitLeakageSafe:      true,
		ValRatio:              0.5,
	})
	if err != nil {
		t.Fatalf("ExportRLVR best-step failed: %v", err)
	}
	if sum.BestStepCount != 2 || sum.DroppedIntermediateSteps != 2 || sum.AntiHackNegatives != 1 || sum.Exported != 3 {
		t.Fatalf("unexpected best-step summary: %+v", sum)
	}

	f, err := os.Open(outPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	parentSplits := map[string]string{}
	sawBestP0 := false
	sawBestP1 := false
	for sc.Scan() {
		var r RLVRRecord
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		if r.Split != "train" && r.Split != "val" {
			t.Fatalf("expected train/val split, got %q", r.Split)
		}
		if prev, ok := parentSplits[r.Parent]; ok && prev != r.Split {
			t.Fatalf("lineage split leak for parent %s: %s vs %s", r.Parent, prev, r.Split)
		}
		parentSplits[r.Parent] = r.Split
		if r.EpisodeID == "ep-p0-best" {
			sawBestP0 = true
			if r.StepRole != "best_step" || r.Bottleneck != "shared_mem_lds" {
				t.Fatalf("unexpected p0 best row: %+v", r)
			}
			if r.RelativeSpeedup == nil || *r.RelativeSpeedup < 1.24 || *r.RelativeSpeedup > 1.26 {
				t.Fatalf("expected relative_speedup=1.25 for 20%% reduction, got %v", r.RelativeSpeedup)
			}
			if strings.Contains(r.ProfilerDiag, fakeKey) {
				t.Fatalf("secret leaked into profiler_diag: %s", r.ProfilerDiag)
			}
			if !strings.Contains(r.ProfilerDiag, "smem -32768B") {
				t.Fatalf("expected non-secret profiler_diag context preserved, got %q", r.ProfilerDiag)
			}
		}
		if r.EpisodeID == "ep-p1-best" {
			sawBestP1 = true
			if r.RelativeSpeedup == nil || *r.RelativeSpeedup < 1.99 || *r.RelativeSpeedup > 2.01 {
				t.Fatalf("expected relative_speedup=2.0 for 50%% reduction, got %v", r.RelativeSpeedup)
			}
		}
	}
	if !sawBestP0 || !sawBestP1 {
		t.Fatalf("missing expected best steps: p0=%v p1=%v", sawBestP0, sawBestP1)
	}
}

func TestExportRLVRMilestoneScheduleAndStepDiscount(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	st := openTestMemoryStore(t)

	appendWithPaired := func(id, parent, verdict string, redPct float64) {
		t.Helper()
		var paired []byte
		if verdict == "GAIN" || verdict == "REGRESSION" {
			paired = []byte(fmt.Sprintf(`{"rows":[],"verdicts":[{"case":1,"verdict":"%s","mean_reduction_pct":%.2f}]}`, verdict, redPct))
		}
		if _, err := st.AppendEpisode(EpisodeInput{
			ID: id, Kind: "experiment", Parent: parent, Cases: []string{"1"}, Family: "swizzle",
			Verdict: verdict, Summary: id, PairedJSON: paired,
		}); err != nil {
			t.Fatal(err)
		}
	}
	appendWithPaired("ep-hack", "root", "REJECTED_T0", 0)
	appendWithPaired("ep-comp", "root", "COMPILE_ERROR", 0)
	appendWithPaired("ep-chk", "root", "INCORRECT", 0)
	appendWithPaired("ep-nogain", "root", "CONTROL_ONLY", 0)
	appendWithPaired("ep-base", "root", "GAIN", 2.5)
	appendWithPaired("ep-margin", "ep-base", "GAIN", 12.0)

	out := filepath.Join(dir, "rlvr_milestone.jsonl")
	sum, err := st.ExportRLVR(RLVRExportOptions{
		OutPath:          out,
		RewardSchedule:   "milestone",
		CompileMarginPct: 5.0,
		StepDiscount:     0.8,
	})
	if err != nil {
		t.Fatal(err)
	}
	if sum.Exported != 6 {
		t.Fatalf("expected 6 exported rows, got %+v", sum)
	}
	byID := readRLVRByID(t, out)
	if byID["ep-hack"].MilestoneStage != "rejected_anti_hack" || byID["ep-hack"].Reward != -1.0 {
		t.Fatalf("unexpected hack row: %+v", byID["ep-hack"])
	}
	if byID["ep-comp"].MilestoneStage != "compile_fail" || byID["ep-comp"].Reward != -0.5 {
		t.Fatalf("unexpected compile row: %+v", byID["ep-comp"])
	}
	if byID["ep-chk"].MilestoneStage != "check_fail" || byID["ep-chk"].Reward != -0.2 {
		t.Fatalf("unexpected check row: %+v", byID["ep-chk"])
	}
	if byID["ep-nogain"].MilestoneStage != "correct_no_gain" || byID["ep-nogain"].Reward != 0.1 {
		t.Fatalf("unexpected no-gain row: %+v", byID["ep-nogain"])
	}
	if byID["ep-base"].MilestoneStage != "beat_baseline" || byID["ep-base"].LineageDepth != 0 || byID["ep-base"].Reward != 0.6 {
		t.Fatalf("unexpected base row: %+v", byID["ep-base"])
	}
	if byID["ep-margin"].MilestoneStage != "beat_margin" || byID["ep-margin"].LineageDepth != 1 || byID["ep-margin"].Reward < 0.79 || byID["ep-margin"].Reward > 0.81 {
		t.Fatalf("unexpected margin discounted row: %+v", byID["ep-margin"])
	}

	// Default zero-config schedule must use milestone with 0.95 step discount.
	outDefault := filepath.Join(dir, "rlvr_default.jsonl")
	if _, err := st.ExportRLVR(RLVRExportOptions{OutPath: outDefault}); err != nil {
		t.Fatal(err)
	}
	byDefault := readRLVRByID(t, outDefault)
	if byDefault["ep-base"].MilestoneStage != "beat_baseline" || byDefault["ep-base"].Reward != 0.6 {
		t.Fatalf("expected default schedule to use milestone beat_baseline, got %+v", byDefault["ep-base"])
	}
	if byDefault["ep-margin"].MilestoneStage != "beat_margin" || byDefault["ep-margin"].Reward < 0.94 || byDefault["ep-margin"].Reward > 0.96 {
		t.Fatalf("expected default 0.95 step discount on depth-1 beat_margin, got %+v", byDefault["ep-margin"])
	}
}

func TestExportRLVRSplitLeakageSafeUsesPreFilterLineage(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	st, err := Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	// Build 10 multi-hop lineages root -> mid -> leaf where mid is INCONCLUSIVE (dropped by BestStepOnly),
	// while root and leaf are GAIN (both kept). Every surviving root+leaf pair must stay in the same split.
	for i := 0; i < 10; i++ {
		rootID := fmt.Sprintf("ep-root-%02d", i)
		midID := fmt.Sprintf("ep-mid-%02d", i)
		leafID := fmt.Sprintf("ep-leaf-%02d", i)
		if _, err := st.AppendEpisode(EpisodeInput{
			ID: rootID, Parent: fmt.Sprintf("task-%02d", i), Cases: []string{"1"}, Family: "tiling", Verdict: "GAIN", Summary: "root gain",
			PairedJSON: []byte(`{"rows":[],"verdicts":[{"case":1,"verdict":"GAIN","mean_reduction_pct":15.0}]}`),
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := st.AppendEpisode(EpisodeInput{
			ID: midID, Parent: rootID, Cases: []string{"1"}, Family: "tiling", Verdict: "INCONCLUSIVE", Summary: "mid dropped",
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := st.AppendEpisode(EpisodeInput{
			ID: leafID, Parent: midID, Cases: []string{"1"}, Family: "tiling", Verdict: "GAIN", Summary: "leaf gain",
			PairedJSON: []byte(`{"rows":[],"verdicts":[{"case":1,"verdict":"GAIN","mean_reduction_pct":30.0}]}`),
		}); err != nil {
			t.Fatal(err)
		}
	}

	out := filepath.Join(t.TempDir(), "rlvr_lineage.jsonl")
	if _, err := st.ExportRLVR(RLVRExportOptions{
		OutPath:          out,
		BestStepOnly:     true,
		SplitLeakageSafe: true,
		ValRatio:         0.5,
	}); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	splits := map[string]string{}
	for _, ln := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		var r RLVRRecord
		if err := json.Unmarshal([]byte(ln), &r); err != nil {
			t.Fatal(err)
		}
		splits[r.EpisodeID] = r.Split
	}
	for i := 0; i < 10; i++ {
		rs := splits[fmt.Sprintf("ep-root-%02d", i)]
		ls := splits[fmt.Sprintf("ep-leaf-%02d", i)]
		if rs == "" || rs != ls {
			t.Fatalf("lineage %02d split across sets after dropping intermediate node: root=%q leaf=%q", i, rs, ls)
		}
	}
}

// No pattern matches a part of a secret, so the export must redact the profiler text before it cuts it.
func TestExportRLVRRedactsBeforeItCuts(t *testing.T) {
	t.Parallel()
	st := openTestMemoryStore(t)
	key := "sk-" + "abcdefghijklmnopqrstuvwxyz012345"
	if _, err := st.AppendEpisode(EpisodeInput{
		ID: "ep", Kind: "experiment", Parent: "p", Cases: []string{"1"}, Family: "tile", Verdict: "REJECTED_T0", Summary: "s", ProfileRaw: []byte("placeholder"),
	}); err != nil {
		t.Fatal(err)
	}
	// A blob that did not pass the redaction of AppendEpisode, such as one that was copied in.
	var blob string
	_ = filepath.WalkDir(st.Root, func(p string, d os.DirEntry, err error) error {
		if err == nil && d.Name() == BlobProfileRaw {
			blob = p
		}
		return nil
	})
	if err := os.WriteFile(blob, []byte(strings.Repeat("x", 2035)+" "+key+" tail"), 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "out.jsonl")
	if _, err := st.ExportRLVR(RLVRExportOptions{OutPath: out, KeepAntiHackNegatives: true}); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(out)
	if err != nil || !strings.Contains(string(b), "xxx [REDACTED") || strings.Contains(string(b), key[:8]) {
		t.Fatalf("want the key redacted, got %s (err %v)", b, err)
	}
}
