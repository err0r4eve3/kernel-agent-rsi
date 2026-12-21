package memory

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestExportRLVRPreservesNegativesAndFiltersZeroVariance(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer c.Close()

	tmp := t.TempDir()
	st, err := Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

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
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer c.Close()

	tmp := t.TempDir()
	st, err := Open(filepath.Join(tmp, "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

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
