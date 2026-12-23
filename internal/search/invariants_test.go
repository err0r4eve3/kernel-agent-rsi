package search

import (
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

func findProposalRequestLiterals(dir string) (map[string]int, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	fset := token.NewFileSet()
	counts := map[string]int{}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", name, err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			lit, ok := n.(*ast.CompositeLit)
			if !ok {
				return true
			}
			id, ok := lit.Type.(*ast.Ident)
			if ok && id.Name == "ProposalRequest" {
				counts[name]++
			}
			return true
		})
	}
	return counts, nil
}

func checkSingleProposalRequestBuilder(dir string) []string {
	counts, err := findProposalRequestLiterals(dir)
	if err != nil {
		return []string{err.Error()}
	}
	var issues []string
	if counts["optimize_turn.go"] == 0 {
		issues = append(issues, "optimize_turn.go must contain the single ProposalRequest builder (buildTurn)")
	}
	var extras []string
	for name, n := range counts {
		if name != "optimize_turn.go" && n > 0 {
			extras = append(extras, fmt.Sprintf("%s (%d)", name, n))
		}
	}
	sort.Strings(extras)
	for _, ex := range extras {
		issues = append(issues, fmt.Sprintf("%s constructs ProposalRequest directly; route through optimize_turn.go buildTurn", ex))
	}
	return issues
}

// TestSingleProposalRequestBuilder prevents modes from drifting back to separate ProposalRequest
// assembly (regression for 953c050 where PrefixSession dropped candidate feedback and parent diffs).
func TestSingleProposalRequestBuilder(t *testing.T) {
	if issues := checkSingleProposalRequestBuilder("."); len(issues) > 0 {
		t.Fatalf("single ProposalRequest builder violated:\n%s", strings.Join(issues, "\n"))
	}

	t.Run("catches_second_builder", func(t *testing.T) {
		tmp := t.TempDir()
		_ = os.WriteFile(filepath.Join(tmp, "optimize_turn.go"), []byte("package search\nvar a = ProposalRequest{}\n"), 0o644)
		_ = os.WriteFile(filepath.Join(tmp, "mode_bad.go"), []byte("package search\nvar b = ProposalRequest{}\n"), 0o644)
		issues := checkSingleProposalRequestBuilder(tmp)
		if len(issues) == 0 || !strings.Contains(strings.Join(issues, "\n"), "mode_bad.go") {
			t.Fatalf("expected check to flag mode_bad.go, got %v", issues)
		}
	})
}

func isTrueIdent(expr ast.Expr) bool {
	id, ok := expr.(*ast.Ident)
	return ok && id.Name == "true"
}

func optimizeConfigBoolTrue(lit *ast.CompositeLit, field string) bool {
	for _, el := range lit.Elts {
		kv, ok := el.(*ast.KeyValueExpr)
		if !ok {
			continue
		}
		k, ok := kv.Key.(*ast.Ident)
		if ok && k.Name == field && isTrueIdent(kv.Value) {
			return true
		}
	}
	return false
}

type realGateCoverage struct {
	TotalCalls         int
	WithT0Enabled      int
	WithConfirmEnabled int
}

func auditRealGateTestCoverage(dir string) (realGateCoverage, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return realGateCoverage{}, err
	}
	fset := token.NewFileSet()
	var cov realGateCoverage
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			return cov, fmt.Errorf("parse %s: %w", name, err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			fn, ok := n.(*ast.FuncDecl)
			if !ok || fn.Body == nil || !strings.HasPrefix(fn.Name.Name, "Test") {
				return true
			}
			// Collect OptimizeConfig literals in this test function.
			cfgByVar := map[string]*ast.CompositeLit{}
			var inlineCalls []*ast.CompositeLit
			callsRunOptimize := false
			ast.Inspect(fn.Body, func(inner ast.Node) bool {
				switch x := inner.(type) {
				case *ast.AssignStmt:
					if len(x.Lhs) == 1 && len(x.Rhs) == 1 {
						if id, ok := x.Lhs[0].(*ast.Ident); ok {
							if lit, ok := x.Rhs[0].(*ast.CompositeLit); ok {
								if tid, ok := lit.Type.(*ast.Ident); ok && tid.Name == "OptimizeConfig" {
									cfgByVar[id.Name] = lit
								}
							}
						}
					}
				case *ast.CallExpr:
					cid, ok := x.Fun.(*ast.Ident)
					if !ok || cid.Name != "RunOptimize" || len(x.Args) < 2 {
						return true
					}
					callsRunOptimize = true
					switch arg := x.Args[1].(type) {
					case *ast.CompositeLit:
						inlineCalls = append(inlineCalls, arg)
					case *ast.Ident:
						if lit, ok := cfgByVar[arg.Name]; ok {
							inlineCalls = append(inlineCalls, lit)
						}
					}
				}
				return true
			})
			if !callsRunOptimize {
				return false
			}
			for _, lit := range inlineCalls {
				cov.TotalCalls++
				if !optimizeConfigBoolTrue(lit, "SkipT0") {
					cov.WithT0Enabled++
				}
				if !optimizeConfigBoolTrue(lit, "SkipChampionConfirm") {
					cov.WithConfirmEnabled++
				}
			}
			return false
		})
	}
	return cov, nil
}

// TestSearchTestsCoverRealGates guards against every RunOptimize test bypassing T0 lint or
// champion confirmation (audit report section C.6).
func TestSearchTestsCoverRealGates(t *testing.T) {
	cov, err := auditRealGateTestCoverage(".")
	if err != nil {
		t.Fatal(err)
	}
	if cov.TotalCalls == 0 {
		t.Fatalf("found 0 RunOptimize test calls; audit cannot verify coverage")
	}
	if cov.WithT0Enabled == 0 {
		t.Errorf("all %d RunOptimize tests set SkipT0: true; at least one must exercise T0 lint", cov.TotalCalls)
	}
	if cov.WithConfirmEnabled == 0 {
		t.Errorf("all %d RunOptimize tests set SkipChampionConfirm: true; at least one must exercise champion confirmation", cov.TotalCalls)
	}

	t.Run("catches_all_skipped_suite", func(t *testing.T) {
		tmp := t.TempDir()
		bad := `package search
import "context"
func TestAllSkipped() {
	_, _ = RunOptimize(context.Background(), OptimizeConfig{SkipT0: true, SkipChampionConfirm: true})
}
`
		if err := os.WriteFile(filepath.Join(tmp, "bad_test.go"), []byte(bad), 0o644); err != nil {
			t.Fatal(err)
		}
		bc, err := auditRealGateTestCoverage(tmp)
		if err != nil {
			t.Fatal(err)
		}
		if bc.TotalCalls != 1 || bc.WithT0Enabled != 0 || bc.WithConfirmEnabled != 0 {
			t.Fatalf("expected all-skipped bad fixture to report 0 enabled gates, got %+v", bc)
		}
	})
}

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

// TestOptimizeConfigFieldsConsumedInSearch guards against unwired flags like --profiler-backend.
func TestOptimizeConfigFieldsConsumedInSearch(t *testing.T) {
	cliOnly := map[string]bool{
		"MemoryRoot":  true,
		"DBPath":      true,
		"ResidentCmd": true,
	}
	unread, err := checkOptimizeConfigFieldsConsumed(".", cliOnly)
	if err != nil {
		t.Fatal(err)
	}
	if len(unread) > 0 {
		t.Fatalf("OptimizeConfig fields never referenced in internal/search/ (outside optimize_config.go): %v", unread)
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

// TestObjectiveModePropagatedToAllScoringSites prevents autotune/crossover/dropout from dropping ObjectiveMode.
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

func checkToolLoopProposalFields(filePath string, required []string) ([]string, error) {
	fset := token.NewFileSet()
	pf, err := parser.ParseFile(fset, filePath, nil, 0)
	if err != nil {
		return nil, err
	}
	seen := map[string]bool{}
	ast.Inspect(pf, func(n ast.Node) bool {
		if sel, ok := n.(*ast.SelectorExpr); ok {
			if id, ok := sel.X.(*ast.Ident); ok && id.Name == "req" {
				seen[sel.Sel.Name] = true
			}
		}
		return true
	})
	var missing []string
	for _, r := range required {
		if !seen[r] {
			missing = append(missing, r)
		}
	}
	sort.Strings(missing)
	return missing, nil
}

// TestToolLoopProposerPreservesProposalRequestContract guards against tool-loop dropping
// broken source, rejection feedback, or planner step instructions.
func TestToolLoopProposerPreservesProposalRequestContract(t *testing.T) {
	required := []string{
		"ParentSource",
		"BrokenSource",
		"ErrorWindow",
		"DiagnosticTrace",
		"Brief",
		"StaticPrefix",
		"PlanStepInstruction",
		"RepairAttempt",
		"LastOutcome",
		"GuardrailLine",
		"ActiveLessons",
		"RecentFeedback",
	}
	missing, err := checkToolLoopProposalFields("tool_loop_proposer.go", required)
	if err != nil {
		t.Fatal(err)
	}
	if len(missing) > 0 {
		t.Fatalf("tool_loop_proposer.go drops ProposalRequest fields: %v", missing)
	}

	t.Run("catches_dropped_field", func(t *testing.T) {
		tmp := filepath.Join(t.TempDir(), "tlp.go")
		_ = os.WriteFile(tmp, []byte("package search\nfunc f(req struct{ ParentSource, BrokenSource string }){ _ = req.ParentSource }\n"), 0o644)
		got, err := checkToolLoopProposalFields(tmp, []string{"ParentSource", "BrokenSource"})
		if err != nil || len(got) != 1 || got[0] != "BrokenSource" {
			t.Fatalf("expected [BrokenSource] missing, got %v err=%v", got, err)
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

// TestZeroDeadUnexportedFuncsInSearchAndOrchestrate prevents unused helper accumulation.
func TestZeroDeadUnexportedFuncsInSearchAndOrchestrate(t *testing.T) {
	for _, dir := range []string{".", "../orchestrate"} {
		dead, err := checkNoDeadUnexportedFuncs(dir)
		if err != nil {
			t.Fatal(err)
		}
		if len(dead) > 0 {
			t.Fatalf("dead unexported funcs in %s: %v", dir, dead)
		}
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
