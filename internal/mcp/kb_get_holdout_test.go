package mcp

import (
	"encoding/json"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestKBGetOptEpisodeEnforcesHoldoutAndArchIsolation(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	mem, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:       "opt-holdout-ep",
		Family:   "tiling",
		Verdict:  "GAIN",
		Summary:  "same-task secret optimization",
		Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "target_op"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:       "opt-ok-ep",
		Family:   "tiling",
		Verdict:  "GAIN",
		Summary:  "cross-task safe lesson",
		Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "other_op"},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:       "opt-wrong-arch-ep",
		Family:   "tiling",
		Verdict:  "GAIN",
		Summary:  "foreign-arch lesson",
		Metadata: map[string]string{memory.MetaArch: "sm_90", memory.MetaTask: "other_op"},
	}); err != nil {
		t.Fatal(err)
	}
	srv := &Server{
		Memory: mem,
		KBDir:  "../../kb",
		Campaigns: &scopedCampaignOpsStub{
			scope: kb.SearchOptions{
				RequireArch: "gfx1100",
				HoldoutTask: "target_op",
			},
		},
	}
	blockedRaw, _ := json.Marshal(map[string]any{"id": "opt-holdout-ep"})
	blocked := srv.callTool("kb_get", blockedRaw)
	if isErr, _ := blocked["isError"].(bool); !isErr {
		t.Fatalf("expected kb_get(opt-holdout-ep) to be denied under holdout, got %+v", blocked)
	}
	wrongArchRaw, _ := json.Marshal(map[string]any{"id": "opt-wrong-arch-ep"})
	wrongArch := srv.callTool("kb_get", wrongArchRaw)
	if isErr, _ := wrongArch["isError"].(bool); !isErr {
		t.Fatalf("expected kb_get(opt-wrong-arch-ep) to be denied under arch isolation, got %+v", wrongArch)
	}
	okRaw, _ := json.Marshal(map[string]any{"id": "opt-ok-ep"})
	okRes := srv.callTool("kb_get", okRaw)
	if isErr, _ := okRes["isError"].(bool); isErr {
		t.Fatalf("expected kb_get(opt-ok-ep) to succeed, got %+v", okRes)
	}
}
