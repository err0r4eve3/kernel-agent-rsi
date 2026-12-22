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
