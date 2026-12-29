package search

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

func readNonTestGoFiles(dir string) (map[string]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	out := map[string]string{}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return nil, err
		}
		out[name] = string(b)
	}
	return out, nil
}

func checkOptimizeConfigFieldsConsumed(dir string, cliOnly map[string]bool) ([]string, error) {
	fset := token.NewFileSet()
	cfgPath := filepath.Join(dir, "optimize_config.go")
	f, err := parser.ParseFile(fset, cfgPath, nil, 0)
	if err != nil {
		return nil, err
	}
	var fields []string
	ast.Inspect(f, func(n ast.Node) bool {
		ts, ok := n.(*ast.TypeSpec)
		if !ok || ts.Name.Name != "OptimizeConfig" {
			return true
		}
		st, ok := ts.Type.(*ast.StructType)
		if !ok || st.Fields == nil {
			return false
		}
		for _, fl := range st.Fields.List {
			for _, id := range fl.Names {
				if id.IsExported() && !cliOnly[id.Name] {
					fields = append(fields, id.Name)
				}
			}
		}
		return false
	})
	files, err := readNonTestGoFiles(dir)
	if err != nil {
		return nil, err
	}
	used := map[string]bool{}
	for name, src := range files {
		if name == "optimize_config.go" {
			continue
		}
		pf, perr := parser.ParseFile(fset, filepath.Join(dir, name), src, 0)
		if perr != nil {
			return nil, perr
		}
		ast.Inspect(pf, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok {
				used[sel.Sel.Name] = true
			}
			if kv, ok := n.(*ast.KeyValueExpr); ok {
				if id, ok := kv.Key.(*ast.Ident); ok {
					used[id.Name] = true
				}
			}
			return true
		})
	}
	var unread []string
	for _, fl := range fields {
		if !used[fl] {
			unread = append(unread, fl)
		}
	}
	sort.Strings(unread)
	return unread, nil
}

// TestOptimizeConfigFieldsConsumedInSearch guards against dead OptimizeConfig fields.
func TestOptimizeConfigFieldsConsumedInSearch(t *testing.T) {
	cliOnly := map[string]bool{
		"MemoryRoot":  true,
		"ResidentCmd": true,
	}
	unread, err := checkOptimizeConfigFieldsConsumed(".", cliOnly)
	if err != nil {
		t.Fatal(err)
	}
	if len(unread) > 0 {
		t.Fatalf("OptimizeConfig fields never referenced in internal/search/ (outside optimize_config.go): %v", unread)
	}
	// Verify every cliOnly field is actually consumed in cmd/kernel-agent-rsi/.
	cmdDir := filepath.Join("..", "..", "cmd", "kernel-agent-rsi")
	cmdFiles, err := readNonTestGoFiles(cmdDir)
	if err != nil {
		t.Fatal(err)
	}
	cmdUsed := map[string]bool{}
	fset := token.NewFileSet()
	for name, src := range cmdFiles {
		pf, perr := parser.ParseFile(fset, filepath.Join(cmdDir, name), src, 0)
		if perr != nil {
			t.Fatal(perr)
		}
		ast.Inspect(pf, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok {
				cmdUsed[sel.Sel.Name] = true
			}
			return true
		})
	}
	for fl := range cliOnly {
		if !cmdUsed[fl] {
			t.Fatalf("cliOnly OptimizeConfig field %s is never consumed in cmd/kernel-agent-rsi/", fl)
		}
	}

	t.Run("catches_unread_field", func(t *testing.T) {
		tmp := t.TempDir()
		_ = os.WriteFile(filepath.Join(tmp, "optimize_config.go"), []byte("package search\ntype OptimizeConfig struct {\n\tUsed string\n\tUnusedFlag string\n}\n"), 0o644)
		_ = os.WriteFile(filepath.Join(tmp, "run.go"), []byte("package search\nfunc f(c OptimizeConfig) string { return c.Used }\n"), 0o644)
		got, err := checkOptimizeConfigFieldsConsumed(tmp, nil)
		if err != nil || len(got) != 1 || got[0] != "UnusedFlag" {
			t.Fatalf("expected [UnusedFlag], got %v err=%v", got, err)
		}
	})
}

func checkNoBareVerdictGainCalls(dir string) ([]string, error) {
	files, err := readNonTestGoFiles(dir)
	if err != nil {
		return nil, err
	}
	fset := token.NewFileSet()
	var issues []string
	for name, src := range files {
		pf, perr := parser.ParseFile(fset, filepath.Join(dir, name), src, 0)
		if perr != nil {
			return nil, perr
		}
		ast.Inspect(pf, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			id, ok := call.Fun.(*ast.Ident)
			if !ok {
				return true
			}
			if id.Name == "meanVerdictGain" || id.Name == "weightedVerdictGain" || id.Name == "meanT1GainPct" {
				pos := fset.Position(id.Pos())
				issues = append(issues, fmt.Sprintf("%s:%d calls %s (must use ObjectiveMode-aware helper)", name, pos.Line, id.Name))
			}
			return true
		})
	}
	sort.Strings(issues)
	return issues, nil
}

// TestObjectiveModePropagatedToAllScoringSites prevents autotune/dropout from dropping ObjectiveMode.
func TestObjectiveModePropagatedToAllScoringSites(t *testing.T) {
	if issues, err := checkNoBareVerdictGainCalls("."); err != nil {
		t.Fatal(err)
	} else if len(issues) > 0 {
		t.Fatalf("bare verdict gain calls violate ObjectiveMode propagation:\n%s", strings.Join(issues, "\n"))
	}

	t.Run("catches_bare_meanVerdictGain", func(t *testing.T) {
		tmp := t.TempDir()
		_ = os.WriteFile(filepath.Join(tmp, "bad.go"), []byte("package search\nfunc f(){ meanVerdictGain(nil) }\n"), 0o644)
		issues, err := checkNoBareVerdictGainCalls(tmp)
		if err != nil || len(issues) != 1 || !strings.Contains(issues[0], "meanVerdictGain") {
			t.Fatalf("expected bare meanVerdictGain caught, got %v err=%v", issues, err)
		}
	})
}

func checkNoDeadUnexportedFuncs(dir string) ([]string, error) {
	files, err := readNonTestGoFiles(dir)
	if err != nil {
		return nil, err
	}
	fset := token.NewFileSet()
	defs := map[string]string{}
	refs := map[string]int{}
	for name, src := range files {
		pf, perr := parser.ParseFile(fset, filepath.Join(dir, name), src, 0)
		if perr != nil {
			return nil, perr
		}
		for _, d := range pf.Decls {
			fn, ok := d.(*ast.FuncDecl)
			if !ok || fn.Name.IsExported() || fn.Name.Name == "init" || fn.Name.Name == "main" {
				continue
			}
			defs[fn.Name.Name] = fmt.Sprintf("%s:%d", name, fset.Position(fn.Pos()).Line)
		}
		ast.Inspect(pf, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok {
				refs[id.Name]++
			}
			return true
		})
	}
	var dead []string
	for name, loc := range defs {
		if refs[name] <= 1 {
			dead = append(dead, fmt.Sprintf("%s (%s)", name, loc))
		}
	}
	sort.Strings(dead)
	return dead, nil
}

// TestZeroDeadUnexportedFuncsInSearch prevents unused helper accumulation.
func TestZeroDeadUnexportedFuncsInSearch(t *testing.T) {
	dead, err := checkNoDeadUnexportedFuncs(".")
	if err != nil {
		t.Fatal(err)
	}
	if len(dead) > 0 {
		t.Fatalf("dead unexported funcs in internal/search: %v", dead)
	}

	t.Run("catches_unused_helper", func(t *testing.T) {
		tmp := t.TempDir()
		_ = os.WriteFile(filepath.Join(tmp, "h.go"), []byte("package search\nfunc unusedHelper() {}\nfunc usedHelper() {}\nfunc Caller() { usedHelper() }\n"), 0o644)
		dead, err := checkNoDeadUnexportedFuncs(tmp)
		if err != nil || len(dead) != 1 || !strings.Contains(dead[0], "unusedHelper") {
			t.Fatalf("expected unusedHelper caught, got %v err=%v", dead, err)
		}
	})
}

func TestLoadOptimizeConfigFilePreservesZeroAndExplicitOverrides(t *testing.T) {
	tmp := filepath.Join(t.TempDir(), "cfg.json")
	raw := `{"flush_bytes": 0, "adaptive_t2": false, "guardrail_pct": 0, "multi_start": {"starts": 3, "structures": ["sA"]}}`
	if err := os.WriteFile(tmp, []byte(raw), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, keys, err := LoadOptimizeConfigFile(tmp)
	if err != nil {
		t.Fatalf("LoadOptimizeConfigFile: %v", err)
	}
	if cfg.FlushBytes != 0 || cfg.AdaptiveT2 || cfg.GuardrailPct != 0 || !keys["flush_bytes"] {
		t.Fatalf("zero/false JSON values were clobbered: %+v keys=%v", cfg, keys)
	}
	if cfg.MultiStart == nil || cfg.MultiStart.Starts != 3 || len(cfg.MultiStart.Structures) != 1 || cfg.MultiStart.Structures[0] != "sA" {
		t.Fatalf("multi_start config lost: %+v", cfg.MultiStart)
	}
}

func TestOptimizeConfigPublicJSONSurfaceBounded(t *testing.T) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "optimize_config.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	internalOnly := map[string]bool{
		"StateFile": true, "OutputDir": true, "CacheFile": true, "SealRoot": true,
		"EnableDropout": true, "ForbidWholeFile": true, "SkipChampionConfirm": true,
		"BeamWidth": true, "NumIslands": true, "MigrationInterval": true,
		"WallBudgetSec": true, "MaxRepairAttempts": true, "RSIDreamInterval": true,
		"EnableAutoRouter": true, "ShortBudget": true, "DdminMaxTests": true,
	}
	publicCount := 0
	ast.Inspect(f, func(n ast.Node) bool {
		ts, ok := n.(*ast.TypeSpec)
		if !ok || ts.Name.Name != "OptimizeConfig" {
			return true
		}
		st, ok := ts.Type.(*ast.StructType)
		if !ok || st.Fields == nil {
			return false
		}
		for _, fl := range st.Fields.List {
			if fl.Tag == nil {
				continue
			}
			tag := fl.Tag.Value
			isHidden := strings.Contains(tag, `json:"-"`)
			for _, id := range fl.Names {
				if internalOnly[id.Name] && !isHidden {
					t.Errorf("OptimizeConfig.%s must be json:\"-\"", id.Name)
				}
				if id.IsExported() && !isHidden {
					publicCount++
				}
			}
		}
		return false
	})
	if publicCount > 39 { // 38: multi_start, 39: case_specs
		t.Fatalf("OptimizeConfig exposes %d public JSON fields (limit 39)", publicCount)
	}
	// Hidden defaults must survive JSON roundtrip when pre-seeded with DefaultCampaignOptimizeConfig().
	roundtrip := CampaignSpec{Optimize: DefaultCampaignOptimizeConfig()}
	raw := []byte(`{"optimize":{"cases":[1,2]}}`)
	if err := json.Unmarshal(raw, &roundtrip); err != nil {
		t.Fatal(err)
	}
	if !roundtrip.Optimize.ReuseResults || roundtrip.Optimize.T1PruneMaxRegressionPct != -2.0 || roundtrip.Optimize.T1PruneAuditRate != 0.10 || roundtrip.Optimize.DdminMaxTests != 8 {
		t.Fatalf("hidden defaults clobbered after JSON unmarshal: %+v", roundtrip.Optimize)
	}
}
