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
