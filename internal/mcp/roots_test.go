package mcp

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func resultText(res map[string]any) string {
	return res["content"].([]map[string]any)[0]["text"].(string)
}

// nonPathArgs lists string arguments that no tool opens as a file. Any other string argument is
// treated as a path, so a new one fails the test until it is confined or listed here.
var nonPathArgs = map[string]bool{
	"arch":             true,
	"backend":          true,
	"campaign":         true,
	"candidate_stderr": true,
	"case":             true,
	"category":         true,
	"check_stderr":     true,
	"content":          true,
	"control_ir":       true,
	"control_stderr":   true,
	"device_name":      true,
	"diagnostic":       true,
	"domain":           true,
	"dominant_bound":   true,
	"episode_id":       true,
	"evidence":         true,
	"family":           true,
	"format":           true,
	"friction":         true,
	"file_path":        true,
	"hypothesis":       true,
	"id":               true,
	"id_a":             true,
	"id_b":             true,
	"intended_family":  true,
	"ir_text":          true,
	"key":              true,
	"keyword":          true,
	"kind":             true,
	"method":           true,
	"mode":             true,
	"monitor":          true,
	"notes":            true,
	"oracle_version":   true,
	"output":           true,
	"parent":           true,
	"parent_id":        true,
	"patch":            true,
	"pattern":          true,
	"profile_id":       true,
	"profile_summary":  true,
	"purpose":          true,
	"query":            true,
	"raw_evidence":     true,
	"scope":            true,
	"slug":             true,
	"source":           true,
	"candidate_source": true,
	"stage":            true,
	"status":           true,
	"stderr":           true,
	"strategy":         true,
	"profiler_backend": true,
	"submission":       true,
	"summary":          true,
	"symbol":           true,
	"text":             true,
	"timing_mode":      true,
	"tried":            true,
	"unit":             true,
	"verdict":          true,
	"wave_mode":        true,
	"workaround":       true,
}

func isPathArg(arg string, schema any) bool {
	m, _ := schema.(map[string]any)
	return m["type"] == "string" && !nonPathArgs[arg]
}

// okCampaigns accepts every call, so a path that reaches it was not confined.
type okCampaigns struct{}

func (okCampaigns) Start(context.Context, tools.CampaignStartArgs) (any, error)   { return "ok", nil }
func (okCampaigns) Next(context.Context, tools.CampaignNextArgs) (any, error)     { return "ok", nil }
func (okCampaigns) Submit(context.Context, tools.CampaignSubmitArgs) (any, error) { return "ok", nil }
func (okCampaigns) RestoreParent(context.Context, tools.CampaignRestoreArgs) (any, error) {
	return "ok", nil
}
func (okCampaigns) Sweep(context.Context, tools.CampaignSweepArgs) (any, error)   { return "ok", nil }
func (okCampaigns) Result(context.Context, tools.CampaignResultArgs) (any, error) { return "ok", nil }
func (okCampaigns) Finish(context.Context, tools.CampaignFinishArgs) (any, error) { return "ok", nil }
func (okCampaigns) Friction(context.Context, tools.CampaignFrictionArgs) (any, error) {
	return "ok", nil
}
func (okCampaigns) ObserveToolError(context.Context, string, string, string) string { return "" }

func newRootedServer(t *testing.T, root string) *Server {
	t.Helper()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { vc.Close() })
	st, err := memory.Open(t.TempDir(), vc)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { st.Close() })
	return &Server{Verifier: vc, Memory: st, Adapter: &adapter.Runner{BridgeCmd: []string{"false"}}, Roots: []string{root}, Campaigns: okCampaigns{}}
}

// Every path argument in a published schema must be confined to the allowed roots, for a plain
// outside path and for a symlink inside the root that points outside.
func TestEveryPathArgumentIsConfinedToRoots(t *testing.T) {
	root, outside := t.TempDir(), t.TempDir()
	secret := filepath.Join(outside, "secret.json")
	for _, p := range []string{secret, filepath.Join(root, "ok.json")} {
		if err := os.WriteFile(p, []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for link, target := range map[string]string{
		"file": secret, "dir": outside, "dangling": filepath.Join(outside, "new.json"),
	} {
		if err := os.Symlink(target, filepath.Join(root, link)); err != nil {
			t.Fatal(err)
		}
	}
	bad := []string{
		secret,
		outside,
		filepath.Join(outside, "new", "x.json"),
		filepath.Join(root, "file"),
		filepath.Join(root, "dir", "new", "x.json"),
		filepath.Join(root, "dangling"),
	}
	s := newRootedServer(t, root)
	checked := 0
	for _, def := range s.toolDefs() {
		name := def["name"].(string)
		props, _ := def["inputSchema"].(map[string]any)["properties"].(map[string]any)
		for arg, schema := range props {
			if !isPathArg(arg, schema) {
				continue
			}
			checked++
			for _, p := range bad {
				args := map[string]any{}
				required, _ := def["inputSchema"].(map[string]any)["required"].([]string)
				for _, k := range required {
					args[k] = "x"
				}
				if !strings.HasPrefix(name, "campaign_") {
					for k, v := range map[string]any{
						"cases":     []any{},
						"backend":   "mcprofiler",
						"features":  [][]float64{{1}, {2}},
						"latencies": [][]float64{{1, 2}, {2, 1}},
					} {
						if _, declared := props[k]; declared {
							args[k] = v
						}
					}
				}
				for other, otherSchema := range props {
					if isPathArg(other, otherSchema) {
						args[other] = filepath.Join(root, "ok.json")
					}
				}
				args[arg] = p
				raw, _ := json.Marshal(args)
				res := s.callTool(name, raw)
				if res["isError"] != true || !strings.Contains(resultText(res), "outside the allowed roots") {
					t.Errorf("%s accepted %s=%s: %.200s", name, arg, p, resultText(res))
				}
			}
		}
	}
	if checked < 15 {
		t.Errorf("checked only %d path arguments", checked)
	}
	if ents, _ := os.ReadDir(outside); len(ents) != 1 {
		t.Errorf("a tool wrote outside the root: %v", ents)
	}
	if b, _ := os.ReadFile(secret); string(b) != "{}" {
		t.Errorf("a tool overwrote a file outside the root: %s", b)
	}
}

func TestKBSearchDirAcceptsConfiguredKB(t *testing.T) {
	s := newRootedServer(t, t.TempDir())
	s.KBDir = filepath.Join(repoRoot(t), "kb")
	raw, _ := json.Marshal(map[string]any{"query": "FlashMLA"})
	if res := s.callTool("kb_search", raw); res["isError"] != false {
		t.Errorf("configured KB dir rejected: %v", res)
	}
	getRaw, _ := json.Marshal(map[string]any{"id": "flash-mla-split-kv-lse", "dir": s.KBDir})
	if res := s.callTool("kb_get", getRaw); res["isError"] != false {
		t.Errorf("kb_get with configured KB dir rejected: %v", res)
	}
	badDir := filepath.Join(t.TempDir(), "outside")
	badRaw, _ := json.Marshal(map[string]any{"id": "flash-mla-split-kv-lse", "dir": badDir})
	if res := s.callTool("kb_get", badRaw); res["isError"] != true {
		t.Errorf("kb_get accepted outside dir: %v", res)
	}
}
