package mcp

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

type stubFusedCampaignOps struct {
	gotSubmit tools.CampaignSubmitArgs
}

func (s *stubFusedCampaignOps) Start(context.Context, tools.CampaignStartArgs) (any, error) {
	return map[string]any{"ok": true}, nil
}
func (s *stubFusedCampaignOps) Next(context.Context, tools.CampaignNextArgs) (any, error) {
	return map[string]any{"ok": true}, nil
}
func (s *stubFusedCampaignOps) Submit(_ context.Context, a tools.CampaignSubmitArgs) (any, error) {
	s.gotSubmit = a
	return map[string]any{
		"fused_edits":        len(a.Edits),
		"fused_applied_from": "parent",
		"patch_economy":      "[PatchEconomy] ok",
		"next_state": map[string]any{
			"parent_id":           "s0001",
			"owned_bucket_cases":  []int{1, 2},
			"auto_synthesized_id": "c-s0004",
			"team_delta":          []string{"[TeamAutoSynth] merged"},
		},
	}, nil
}
func (s *stubFusedCampaignOps) RestoreParent(context.Context, tools.CampaignRestoreArgs) (any, error) {
	return map[string]any{"ok": true}, nil
}
func (s *stubFusedCampaignOps) Sweep(context.Context, tools.CampaignSweepArgs) (any, error) {
	return map[string]any{"ok": true}, nil
}
func (s *stubFusedCampaignOps) Result(context.Context, tools.CampaignResultArgs) (any, error) {
	return map[string]any{"ok": true}, nil
}
func (s *stubFusedCampaignOps) Finish(context.Context, tools.CampaignFinishArgs) (any, error) {
	return map[string]any{"ok": true}, nil
}
func (s *stubFusedCampaignOps) Friction(context.Context, tools.CampaignFrictionArgs) (any, error) {
	return map[string]any{"ok": true}, nil
}
func (s *stubFusedCampaignOps) ObserveToolError(context.Context, string, string, string) string {
	return ""
}

func TestMCPCampaignSubmitAdvertisesAndForwardsActionFusionAndTeamDelta(t *testing.T) {
	dir := t.TempDir()
	stub := &stubFusedCampaignOps{}
	srv := &Server{Roots: []string{dir}, Campaigns: stub, Focused: true, NoFinish: true}

	found := false
	for _, def := range srv.toolDefs() {
		if def["name"] != "campaign_submit" {
			continue
		}
		found = true
		desc, _ := def["description"].(string)
		if !strings.Contains(desc, "PRIMARY single-turn edit+eval") || !strings.Contains(desc, "Action Fusion") {
			t.Fatalf("expected Action Fusion highlighted as primary path in campaign_submit description, got: %s", desc)
		}
		props := def["inputSchema"].(map[string]any)["properties"].(map[string]any)
		if props["edits"] == nil || props["patch"] == nil {
			t.Fatalf("missing edits or patch schema in campaign_submit: %v", props)
		}
	}
	if !found {
		t.Fatal("campaign_submit not listed in focused toolDefs")
	}

	argsRaw, _ := json.Marshal(map[string]any{
		"path":   dir + "/kernel.py",
		"parent": "root",
		"edits":  []map[string]any{{"search": "a = 1", "replace": "a = 2"}},
	})
	res := srv.callTool("campaign_submit", argsRaw)
	if res["isError"] != false {
		t.Fatalf("campaign_submit failed over MCP: %v", res)
	}
	if len(stub.gotSubmit.Edits) != 1 || stub.gotSubmit.Edits[0].Replace != "a = 2" {
		t.Fatalf("expected inline edits forwarded intact, got %+v", stub.gotSubmit.Edits)
	}
	text := res["content"].([]map[string]any)[0]["text"].(string)
	for _, want := range []string{`"fused_edits":1`, `"owned_bucket_cases":[1,2]`, `"auto_synthesized_id":"c-s0004"`, `"team_delta":["[TeamAutoSynth] merged"]`} {
		if !strings.Contains(text, want) {
			t.Fatalf("MCP reply missing %s: %s", want, text)
		}
	}
}
