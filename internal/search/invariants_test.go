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
		// Collect write-only LHS selector targets (e.g. cfg.Foo = 1) so pure writes do not count as reads.
		writeOnlySel := map[*ast.SelectorExpr]bool{}
		ast.Inspect(pf, func(n ast.Node) bool {
			if as, ok := n.(*ast.AssignStmt); ok && as.Tok == token.ASSIGN {
				for _, lhs := range as.Lhs {
					if sel, ok := lhs.(*ast.SelectorExpr); ok {
						writeOnlySel[sel] = true
					}
				}
			}
			return true
		})
		ast.Inspect(pf, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok {
				if !writeOnlySel[sel] {
					used[sel.Sel.Name] = true
				}
			}
			// Only count KeyValueExpr keys inside OptimizeConfig composite literals (not unrelated structs).
			if cl, ok := n.(*ast.CompositeLit); ok {
				if id, ok := cl.Type.(*ast.Ident); ok && id.Name == "OptimizeConfig" {
					for _, elt := range cl.Elts {
						if kv, ok := elt.(*ast.KeyValueExpr); ok {
							if kid, ok := kv.Key.(*ast.Ident); ok {
								used[kid.Name] = true
							}
						}
					}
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
	t.Parallel()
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
		_ = os.WriteFile(filepath.Join(tmp, "optimize_config.go"), []byte("package search\ntype OptimizeConfig struct {\n\tUsed string\n\tUnusedFlag string\n\tWriteOnly string\n\tOtherStructName string\n}\n"), 0o644)
		_ = os.WriteFile(filepath.Join(tmp, "run.go"), []byte("package search\ntype Other struct{ OtherStructName string }\nfunc f(c *OptimizeConfig) string {\n\tc.WriteOnly = \"x\"\n\t_ = Other{OtherStructName: \"y\"}\n\treturn c.Used\n}\n"), 0o644)
		got, err := checkOptimizeConfigFieldsConsumed(tmp, nil)
		if err != nil || len(got) != 3 || got[0] != "OtherStructName" || got[1] != "UnusedFlag" || got[2] != "WriteOnly" {
			t.Fatalf("expected [OtherStructName UnusedFlag WriteOnly], got %v err=%v", got, err)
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
	t.Parallel()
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
	type funcDef struct {
		name     string
		isMethod bool
		loc      string
		decl     *ast.FuncDecl
	}
	var allDefs []funcDef
	parsed := make(map[string]*ast.File, len(files))
	for name, src := range files {
		pf, perr := parser.ParseFile(fset, filepath.Join(dir, name), src, 0)
		if perr != nil {
			return nil, perr
		}
		parsed[name] = pf
		for _, d := range pf.Decls {
			fn, ok := d.(*ast.FuncDecl)
			if !ok || fn.Name.IsExported() || fn.Name.Name == "init" || fn.Name.Name == "main" {
				continue
			}
			allDefs = append(allDefs, funcDef{
				name:     fn.Name.Name,
				isMethod: fn.Recv != nil && len(fn.Recv.List) > 0,
				loc:      fmt.Sprintf("%s:%d", name, fset.Position(fn.Pos()).Line),
				decl:     fn,
			})
		}
	}
	// Count external references per symbol: exclude each function's own declaration and self-recursive
	// calls inside its own body, and exclude local variable declarations/shadowing in other functions.
	extRefs := map[string]int{}
	for _, pf := range parsed {
		for _, d := range pf.Decls {
			switch decl := d.(type) {
			case *ast.FuncDecl:
				selfName := decl.Name.Name
				// Collect local variable / param names declared in this function to ignore shadowed idents.
				locals := map[string]bool{}
				if decl.Type != nil && decl.Type.Params != nil {
					for _, fl := range decl.Type.Params.List {
						for _, id := range fl.Names {
							locals[id.Name] = true
						}
					}
				}
				if decl.Recv != nil {
					for _, fl := range decl.Recv.List {
						for _, id := range fl.Names {
							locals[id.Name] = true
						}
					}
				}
				if decl.Body != nil {
					ast.Inspect(decl.Body, func(n ast.Node) bool {
						switch x := n.(type) {
						case *ast.AssignStmt:
							if x.Tok == token.DEFINE {
								for _, lhs := range x.Lhs {
									if id, ok := lhs.(*ast.Ident); ok {
										locals[id.Name] = true
									}
								}
							}
						case *ast.ValueSpec:
							for _, id := range x.Names {
								locals[id.Name] = true
							}
						}
						return true
					})
					ast.Inspect(decl.Body, func(n ast.Node) bool {
						switch x := n.(type) {
						case *ast.SelectorExpr:
							if x.Sel.Name != selfName {
								extRefs[x.Sel.Name]++
							}
							ast.Inspect(x.X, func(inner ast.Node) bool { return true })
							return true
						case *ast.Ident:
							if x.Name != selfName && !locals[x.Name] {
								extRefs[x.Name]++
							}
						}
						return true
					})
				}
			default:
				ast.Inspect(decl, func(n ast.Node) bool {
					if id, ok := n.(*ast.Ident); ok {
						extRefs[id.Name]++
					}
					return true
				})
			}
		}
	}
	var dead []string
	seen := map[string]bool{}
	for _, def := range allDefs {
		if extRefs[def.name] == 0 && !seen[def.name] {
			seen[def.name] = true
			dead = append(dead, fmt.Sprintf("%s (%s)", def.name, def.loc))
		}
	}
	sort.Strings(dead)
	return dead, nil
}

// TestZeroDeadUnexportedFuncsInSearch prevents unused helper accumulation.
func TestZeroDeadUnexportedFuncsInSearch(t *testing.T) {
	t.Parallel()
	dead, err := checkNoDeadUnexportedFuncs(".")
	if err != nil {
		t.Fatal(err)
	}
	if len(dead) > 0 {
		t.Fatalf("dead unexported funcs in internal/search: %v", dead)
	}

	t.Run("catches_unused_helper", func(t *testing.T) {
		tmp := t.TempDir()
		_ = os.WriteFile(filepath.Join(tmp, "h.go"), []byte("package search\nfunc unusedHelper() {}\nfunc selfRec() { selfRec() }\nfunc shadowed() {}\nfunc usedHelper() {}\nfunc Caller() { shadowed := 1; _ = shadowed; usedHelper() }\n"), 0o644)
		dead, err := checkNoDeadUnexportedFuncs(tmp)
		if err != nil || len(dead) != 3 {
			t.Fatalf("expected [selfRec shadowed unusedHelper] caught, got %v err=%v", dead, err)
		}
	})
}

func TestLoadOptimizeConfigFilePreservesZeroAndExplicitOverrides(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "optimize_config.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	internalOnly := map[string]bool{
		"StateFile": true, "OutputDir": true, "CacheFile": true, "SealRoot": true,
		"EnableDropout": true, "ForbidWholeFile": true, "SkipChampionConfirm": true,
		"BeamWidth": true, "NumIslands": true, "MigrationInterval": true,
		"WallBudgetSec": true, "MaxRepairAttempts": true,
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
			tag := ""
			if fl.Tag != nil {
				tag = fl.Tag.Value
			}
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
	if publicCount > 39 { // 39: case_specs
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
