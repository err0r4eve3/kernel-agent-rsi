package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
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
	if g := harness.ToolPolicyGuidance("on_demand", true); g != "" {
		t.Fatalf("on_demand should append no forced block, got %q", g)
	}
	forced := harness.ToolPolicyGuidance("forced", true)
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
	snap, _ := session.BuildWorkerSessionSnapshot("", search.CampaignNextView{
		Campaign:       "c1",
		Arch:           "xcore1020",
		ObjectiveMode:  "geomean",
		Parent:         search.CampaignParent{ID: "root"},
		BaselineIRPath: "/tmp/cache/baseline_bin.maca_asm",
		ParentIRPath:   "/tmp/cache/parent_bin.maca_asm",
		FailedDirections: []search.FailedDirection{
			{Family: "split_k_bad", Status: "CLOSED_REFUTED", Cases: []string{"1", "2"}},
		},
		RegressedCases: []search.RegressedCase{
			{Case: 4, FasterCandidateID: "s0003", RatioToArchiveBest: 1.18},
		},
	}, "", 0, 1, nil, "")
	for _, want := range []string{"IR of the baseline: call diag_ir(path=\"/tmp/cache/baseline_bin.maca_asm", "IR of the current parent: call diag_ir(path=\"/tmp/cache/parent_bin.maca_asm", "diag_ir(path=", "split_k_bad [CLOSED_REFUTED]", "case 4 trails s0003", `campaign_sweep(mode="synthesize", promote=true)`} {
		if !strings.Contains(snap, want) {
			t.Fatalf("snapshot missing %q:\n%s", want, snap)
		}
	}
}

func TestStartModelSwitchProxySingleModelPreservesResolvedModelID(t *testing.T) {
	var seenModel string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var doc map[string]any
		_ = json.Unmarshal(raw, &doc)
		seenModel, _ = doc["model"].(string)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_1","content":[{"type":"text","text":"ok"}]}`))
	}))
	defer up.Close()

	l := &session.Launcher{
		Service:       &search.CampaignService{Root: t.TempDir()},
		Campaign:      "c1",
		Agent:         "claude",
		Model:         "sonnet",
		FastModel:     "",
		ProxyUpstream: up.URL,
	}
	gw, _, err := l.StartModelSwitchProxy(t.Context())
	if err != nil {
		t.Fatalf("startModelSwitchProxy: %v", err)
	}
	defer gw.Close()

	req, err := http.NewRequest(http.MethodPost, gw.URL()+"/v1/messages", strings.NewReader(`{"model":"claude-sonnet-5-5","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/messages: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("unexpected status %d", resp.StatusCode)
	}
	if seenModel != "claude-sonnet-5-5" {
		t.Fatalf("single-model proxy clobbered resolved model ID: got %q want claude-sonnet-5-5", seenModel)
	}
}
