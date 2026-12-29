package mcp

import (
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// callableTools reads the tool names from the switch in callTool.
func callableTools(t *testing.T) []string {
	t.Helper()
	f, err := parser.ParseFile(token.NewFileSet(), "server.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, d := range f.Decls {
		fn, ok := d.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "callTool" {
			continue
		}
		ast.Inspect(fn, func(n ast.Node) bool {
			if cc, ok := n.(*ast.CaseClause); ok {
				for _, e := range cc.List {
					if lit, ok := e.(*ast.BasicLit); ok {
						name, _ := strconv.Unquote(lit.Value)
						names = append(names, name)
					}
				}
			}
			return true
		})
	}
	if len(names) != 14 {
		t.Fatalf("found %d callable tools (want 14): %v", len(names), names)
	}
	return names
}

func TestEveryCallableToolIsListedOnce(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	listed := map[string]int{}
	for _, d := range (&Server{Verifier: vc}).toolDefs() {
		listed[d["name"].(string)]++
	}
	callable := callableTools(t)
	for _, name := range callable {
		if listed[name] != 1 {
			t.Errorf("tool %s is callable but listed %d times", name, listed[name])
		}
	}
	if len(listed) != len(callable) {
		t.Errorf("%d tools listed, %d callable", len(listed), len(callable))
	}
}

func TestSharedToolsAdvertiseAndAcceptPath(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	dir := t.TempDir()
	src := filepath.Join(dir, "k.cu")
	if err := os.WriteFile(src, []byte("int a;\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	s := &Server{Verifier: vc, Roots: []string{dir}}
	found := 0
	for _, d := range s.toolDefs() {
		name := d["name"].(string)
		if name != "lint_and_check_patch" && name != "read_hashlines" {
			continue
		}
		found++
		props := d["inputSchema"].(map[string]any)["properties"].(map[string]any)
		if props["path"] == nil || props["source"] == nil {
			t.Errorf("%s schema lacks path or source: %v", name, props)
		}
	}
	if found != 2 {
		t.Fatalf("found %d shared tools, want 2", found)
	}
	args, _ := json.Marshal(map[string]any{"path": src})
	if res := s.callTool("read_hashlines", args); res["isError"] != false {
		t.Errorf("read_hashlines by path failed: %v", res)
	}
}

// Whatever a tool set lists it also serves, and the rest is refused.
func TestToolSetsListWhatTheyServe(t *testing.T) {
	all := newRootedServer(t, t.TempDir())
	names := func(s *Server) map[string]bool {
		out := map[string]bool{}
		for _, d := range s.toolDefs() {
			out[d["name"].(string)] = true
		}
		return out
	}
	everything := names(all)
	focused, launched := *all, *all
	focused.Focused = true
	launched.Focused, launched.NoFinish = true, true
	for _, c := range []struct {
		s    *Server
		want int
	}{{all, 8 + len(callableTools(t))}, {&focused, 8 + len(focusedTools)}, {&launched, 6 + len(focusedTools)}} {
		listed := names(c.s)
		if len(listed) != c.want {
			t.Errorf("listed %d tools, want %d: %v", len(listed), c.want, listed)
		}
		for name := range everything {
			if refused := !c.s.offers(name); refused == listed[name] {
				t.Errorf("tool %s: listed=%v refused=%v", name, listed[name], refused)
			}
			if !listed[name] {
				res := c.s.callTool(name, json.RawMessage(`{}`))
				if res["isError"] != true {
					t.Errorf("unlisted tool %s was not refused by callTool: %v", name, res)
					continue
				}
				raw, _ := json.Marshal(res)
				if !strings.Contains(string(raw), "is off in this server") && !strings.Contains(string(raw), "the launcher") {
					t.Errorf("unlisted tool %s failed with unexpected reason: %s", name, raw)
				}
			}
		}
	}
	if res := launched.callTool("campaign_finish", nil); res["isError"] != true {
		t.Errorf("an agent under the launcher can close the campaign: %v", res)
	}
	if res := launched.callTool("campaign_start", nil); res["isError"] != true {
		t.Errorf("an agent under the launcher can start a nested campaign: %v", res)
	}
}

func TestEveryListedToolCarriesAnnotations(t *testing.T) {
	all := newRootedServer(t, t.TempDir())
	wantReadOnly := map[string]bool{
		"campaign_next":           true,
		"campaign_result":         true,
		"campaign_start":          false,
		"campaign_submit":         false,
		"campaign_restore_parent": false,
		"campaign_friction":       false,
		"campaign_sweep":          false,
		"campaign_finish":         false,
		"read_hashlines":          true,
		"lint_and_check_patch":    true,
		"kb_search":               true,
		"kb_get":                  true,
		"hw_get":                  true,
		"diag_resource_diff":      true,
		"diag_ptxas":              true,
		"diag_ir":                 true,
		"hw_record":               false,
	}
	for _, d := range all.toolDefs() {
		name := d["name"].(string)
		b, err := json.Marshal(d["annotations"])
		if err != nil || d["annotations"] == nil {
			t.Fatalf("tool %s lacks annotations: %v", name, d)
		}
		var ann struct {
			ReadOnlyHint    *bool `json:"readOnlyHint"`
			DestructiveHint *bool `json:"destructiveHint"`
			IdempotentHint  *bool `json:"idempotentHint"`
		}
		if err := json.Unmarshal(b, &ann); err != nil || ann.ReadOnlyHint == nil || ann.DestructiveHint == nil || ann.IdempotentHint == nil {
			t.Fatalf("tool %s has incomplete annotations %s: %v", name, b, err)
		}
		if want, ok := wantReadOnly[name]; ok && *ann.ReadOnlyHint != want {
			t.Errorf("tool %s readOnlyHint=%v, want %v", name, *ann.ReadOnlyHint, want)
		}
	}
}

func TestToolListByteIdenticalAcrossRestarts(t *testing.T) {
	root := t.TempDir()
	for _, mode := range []struct {
		name     string
		focused  bool
		noFinish bool
	}{
		{"all", false, false},
		{"focused", true, false},
		{"launched", true, true},
	} {
		s1 := newRootedServer(t, root)
		s1.Focused, s1.NoFinish = mode.focused, mode.noFinish
		b1, err := json.Marshal(s1.toolDefs())
		if err != nil {
			t.Fatalf("%s marshal 1: %v", mode.name, err)
		}
		for i := 0; i < 4; i++ {
			s2 := newRootedServer(t, root)
			s2.Focused, s2.NoFinish = mode.focused, mode.noFinish
			b2, err := json.Marshal(s2.toolDefs())
			if err != nil {
				t.Fatalf("%s marshal 2: %v", mode.name, err)
			}
			if string(b1) != string(b2) {
				t.Fatalf("%s tools/list drifted across restarts:\nrun1=%s\nrun2=%s", mode.name, b1, b2)
			}
		}
	}
}
