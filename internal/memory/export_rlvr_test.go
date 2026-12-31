package memory

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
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

func TestExportRLVRPreservesNegatives(t *testing.T) {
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

	outPath := filepath.Join(tmp, "rlvr.jsonl")
	sum, err := st.ExportRLVR(RLVRExportOptions{
		OutPath:        outPath,
		IncludeSources: true,
		RewardSchedule: "linear",
	})
	if err != nil {
		t.Fatalf("ExportRLVR failed: %v", err)
	}
	if sum.Exported != 2 || sum.PositiveCount != 1 || sum.AntiHackNegatives != 1 {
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

func TestExportRLVRProfilerDiagAndRelativeSpeedup(t *testing.T) {
	t.Parallel()
	st := openTestMemoryStore(t)

	fakeKey := "sk-" + "abcdefghijklmnopqrstuvwxyz012345"
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-p0", Kind: "experiment", Parent: "p0", Cases: []string{"1"}, Family: "tile",
		Verdict: "GAIN", Summary: "p0 gain",
		PairedJSON: []byte(`{"rows":[],"verdicts":[{"case":1,"verdict":"GAIN","mean_reduction_pct":20.0}]}`),
		Metadata: map[string]string{
			"bottleneck":    "shared_mem_lds",
			"resource_diff": "smem -32768B, leaked=" + fakeKey,
		},
	})
	_, _ = st.AppendEpisode(EpisodeInput{
		ID: "ep-p1", Kind: "experiment", Parent: "p1", Cases: []string{"2"}, Family: "vec4",
		Verdict: "GAIN", Summary: "p1 gain", PairedJSON: []byte(`{"rows":[],"verdicts":[{"case":2,"verdict":"GAIN","mean_reduction_pct":50.0}]}`),
	})

	outPath := filepath.Join(t.TempDir(), "rlvr_diag.jsonl")
	if _, err := st.ExportRLVR(RLVRExportOptions{OutPath: outPath}); err != nil {
		t.Fatalf("ExportRLVR failed: %v", err)
	}
	byID := readRLVRByID(t, outPath)
	p0, p1 := byID["ep-p0"], byID["ep-p1"]
	if p0.Bottleneck != "shared_mem_lds" {
		t.Fatalf("unexpected p0 row: %+v", p0)
	}
	if p0.RelativeSpeedup == nil || *p0.RelativeSpeedup < 1.24 || *p0.RelativeSpeedup > 1.26 {
		t.Fatalf("expected relative_speedup=1.25 for 20%% reduction, got %v", p0.RelativeSpeedup)
	}
	if strings.Contains(p0.ProfilerDiag, fakeKey) {
		t.Fatalf("secret leaked into profiler_diag: %s", p0.ProfilerDiag)
	}
	if !strings.Contains(p0.ProfilerDiag, "smem -32768B") {
		t.Fatalf("expected non-secret profiler_diag context preserved, got %q", p0.ProfilerDiag)
	}
	if p1.RelativeSpeedup == nil || *p1.RelativeSpeedup < 1.99 || *p1.RelativeSpeedup > 2.01 {
		t.Fatalf("expected relative_speedup=2.0 for 50%% reduction, got %v", p1.RelativeSpeedup)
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
		OutPath:        out,
		RewardSchedule: "milestone",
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
	if byID["ep-margin"].MilestoneStage != "beat_margin" || byID["ep-margin"].LineageDepth != 1 || byID["ep-margin"].Reward < 0.94 || byID["ep-margin"].Reward > 0.96 {
		t.Fatalf("expected 0.95 step discount on depth-1 beat_margin: %+v", byID["ep-margin"])
	}

	// The empty schedule must use milestone.
	outDefault := filepath.Join(dir, "rlvr_default.jsonl")
	if _, err := st.ExportRLVR(RLVRExportOptions{OutPath: outDefault}); err != nil {
		t.Fatal(err)
	}
	byDefault := readRLVRByID(t, outDefault)
	if byDefault["ep-base"].MilestoneStage != "beat_baseline" || byDefault["ep-base"].Reward != 0.6 {
		t.Fatalf("expected default schedule to use milestone beat_baseline, got %+v", byDefault["ep-base"])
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
	if _, err := st.ExportRLVR(RLVRExportOptions{OutPath: out}); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(out)
	if err != nil || !strings.Contains(string(b), "xxx [REDACTED") || strings.Contains(string(b), key[:8]) {
		t.Fatalf("want the key redacted, got %s (err %v)", b, err)
	}
}
