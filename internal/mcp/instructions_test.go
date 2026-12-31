package mcp

import (
	"bytes"
	"encoding/json"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// The handshake names only tools that the same server lists, in every mode.
func TestInitializeInstructionsNameListedTools(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	everyTool := callableTools(t)
	word := regexp.MustCompile(`[a-z_]+`)
	for _, m := range []struct {
		name string
		srv  *Server
		want []string
	}{
		{"no campaigns", &Server{Verifier: vc}, []string{"kb_search", "recall", "hw_get"}},
		{"focused", &Server{Verifier: vc, Campaigns: &stubFusedCampaignOps{}, Focused: true}, []string{"campaign_start", "recall", "campaign_finish"}},
		{"launcher", &Server{Verifier: vc, Campaigns: &stubFusedCampaignOps{}, Focused: true, NoFinish: true}, []string{"campaign_next", "recall", "campaign_submit"}},
	} {
		var out bytes.Buffer
		if err := m.srv.Serve(strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}`+"\n"), &out); err != nil {
			t.Fatal(err)
		}
		var resp struct {
			Result struct {
				Instructions string `json:"instructions"`
			} `json:"result"`
		}
		if err := json.Unmarshal(out.Bytes(), &resp); err != nil {
			t.Fatal(err)
		}
		var listed []string
		for _, d := range m.srv.toolDefs() {
			listed = append(listed, d["name"].(string))
		}
		named := word.FindAllString(resp.Result.Instructions, -1)
		for _, w := range named {
			if (strings.HasPrefix(w, "campaign_") || slices.Contains(everyTool, w)) && !slices.Contains(listed, w) {
				t.Errorf("%s: the instructions name %s, which the server does not list", m.name, w)
			}
		}
		for _, w := range m.want {
			if !slices.Contains(named, w) {
				t.Errorf("%s: the instructions leave out %s:\n%s", m.name, w, resp.Result.Instructions)
			}
		}
	}
}
