package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
)

type fakeHintPayload struct {
	Verdict string `json:"verdict"`
	hints   []string
}

func (f fakeHintPayload) ToolHints() []string { return f.hints }

func TestPrintCampaignJSONAttachesClampedHints(t *testing.T) {
	var buf bytes.Buffer
	orig := printJSONTo
	_ = orig
	p := fakeHintPayload{
		Verdict: "GAIN",
		hints:   []string{"hint-1", "hint-2", "hint-1", "hint-3", "hint-4-clamped"},
	}
	raw, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var base map[string]any
	if err := json.Unmarshal(raw, &base); err != nil {
		t.Fatal(err)
	}
	if _, exists := base["hints"]; exists {
		t.Fatalf("expected unexported hints omitted by raw json.Marshal")
	}

	if err := printCampaignJSONTo(&buf, p); err != nil {
		t.Fatal(err)
	}
	var out struct {
		Verdict string   `json:"verdict"`
		Hints   []string `json:"hints"`
	}
	if err := json.Unmarshal(buf.Bytes(), &out); err != nil {
		t.Fatalf("invalid JSON emitted by printCampaignJSONTo: %v\n%s", err, buf.String())
	}
	if out.Verdict != "GAIN" {
		t.Fatalf("got verdict %q, want GAIN", out.Verdict)
	}
	if len(out.Hints) != 3 || out.Hints[0] != "hint-1" || out.Hints[2] != "hint-3" {
		t.Fatalf("unexpected clamped hints: %+v", out.Hints)
	}
}

func TestToolPolicyGuidanceModes(t *testing.T) {
	if g := toolPolicyGuidance("on_demand"); g != "" {
		t.Fatalf("on_demand should append no forced block, got %q", g)
	}
	forced := toolPolicyGuidance("forced")
	for _, want := range []string{"FORCED", "KP44", "KP59", "t0_warnings", "baseline_ir_path", "lint(domain=", "evidence_refs", "ablate", "campaign_sweep"} {
		if !strings.Contains(forced, want) {
			t.Fatalf("forced guidance missing %q:\n%s", want, forced)
		}
	}
	if strings.Contains(forced, "run `profile`") {
		t.Fatalf("forced guidance must not instruct bare nonexistent MCP tool `profile`:\n%s", forced)
	}
}

func TestBuildWorkerSessionSnapshotSurfacesIRFailedAndRegressed(t *testing.T) {
	snap := buildWorkerSessionSnapshot("", search.CampaignNextView{
		Campaign:       "c1",
		Arch:           "xcore1020",
		ObjectiveMode:  "geomean",
		Parent:         search.CampaignParent{ID: "root"},
		BaselineIRPath: "/tmp/cache/baseline_bin.maca_asm",
		FailedDirections: []search.FailedDirection{
			{Family: "split_k_bad", Status: "CLOSED_REFUTED", Cases: []string{"1", "2"}},
		},
		RegressedCases: []search.RegressedCase{
			{Case: 4, FasterCandidateID: "s0003", RatioToArchiveBest: 1.18},
		},
	}, "", 0, 1, nil, "")
	for _, want := range []string{"baseline_bin.maca_asm", "diag_ir(path=", "split_k_bad [CLOSED_REFUTED]", "case 4 trails s0003", `campaign_sweep(mode="synthesize", promote=true)`} {
		if !strings.Contains(snap, want) {
			t.Fatalf("snapshot missing %q:\n%s", want, snap)
		}
	}
}
