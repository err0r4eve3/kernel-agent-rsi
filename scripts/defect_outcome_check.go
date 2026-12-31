package main

import (
	"go/ast"
	"go/token"
	"go/types"
	"regexp"
	"slices"
	"strings"
)

// outcomeTables reads the closed vocabulary of verdicts from the package-level maps of the module:
//   - "...Outcomes" gives every verdict name its outcome, a constant
//   - "...Synonyms" gives other names of a verdict
//   - "...StageVerdicts" (or stageVerdicts) names the verdict of a run that stopped at a stage
//
// class maps a name to its outcome, members lists the names of an outcome, and stages holds the stage names.
func (s *classScan) outcomeTables() (class map[string]string, members map[string][]string, stages map[string]bool) {
	class, members, stages = map[string]string{}, map[string][]string{}, map[string]bool{}
	synonyms := map[string]string{}
	s.eachFile(func(_ *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			gd, ok := d.(*ast.GenDecl)
			if !ok || gd.Tok != token.VAR {
				continue
			}
			for _, sp := range gd.Specs {
				vs := sp.(*ast.ValueSpec)
				if len(vs.Names) != 1 || len(vs.Values) != 1 {
					continue
				}
				lit, ok := vs.Values[0].(*ast.CompositeLit)
				if !ok {
					continue
				}
				table := strings.ToLower(vs.Names[0].Name)
				for _, el := range lit.Elts {
					kv, ok := el.(*ast.KeyValueExpr)
					if !ok || stringLit(kv.Key) == "" {
						continue
					}
					name := stringLit(kv.Key)
					switch id, isConst := kv.Value.(*ast.Ident); {
					case strings.HasSuffix(table, "outcomes") && isConst:
						class[name] = id.Name
						members[id.Name] = append(members[id.Name], name)
					case strings.HasSuffix(table, "synonyms"):
						synonyms[name] = stringLit(kv.Value)
					case strings.HasSuffix(table, "stageverdicts"):
						stages[name] = true
					}
				}
			}
		}
	})
	for name, to := range synonyms {
		if c := class[to]; c != "" && class[name] == "" {
			class[name] = c
		}
	}
	return class, members, stages
}

// comparedNames collects the string literals that e compares with each operand.
func comparedNames(e ast.Node, into map[string][]string) {
	ast.Inspect(e, func(n ast.Node) bool {
		if _, ok := n.(*ast.FuncLit); ok {
			return false
		}
		if b, ok := n.(*ast.BinaryExpr); ok && (b.Op == token.EQL || b.Op == token.NEQ) {
			if name := stringLit(b.Y); name != "" {
				k := types.ExprString(b.X)
				into[k] = append(into[k], name)
			}
		}
		return true
	})
}

// scanHalfOutcome is D10. A decision that names two or more verdicts of one outcome, and not all of them, has its
// own copy of the outcome, and the next name that a producer adds is missing from it. A switch is one decision,
// because its cases can split an outcome on purpose. Synonyms are left to D5.
func (s *classScan) scanHalfOutcome() {
	class, members, _ := s.outcomeTables()
	if len(class) == 0 {
		return
	}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			where := pi.pkg.Name() + "." + funcLabel(fd)
			judge := func(byOperand map[string][]string, at token.Pos) {
				operands := make([]string, 0, len(byOperand))
				for k := range byOperand {
					operands = append(operands, k)
				}
				slices.Sort(operands)
				for _, k := range operands {
					named := map[string]int{}
					for _, n := range slices.Compact(slices.Sorted(slices.Values(byOperand[k]))) {
						if slices.Contains(members[class[n]], n) {
							named[class[n]]++
						}
					}
					for _, o := range slices.Sorted(func(yield func(string) bool) {
						for o := range named {
							if !yield(o) {
								return
							}
						}
					}) {
						s.checked["D10"]++
						if named[o] < 2 || named[o] == len(members[o]) {
							continue
						}
						var missing []string
						for _, m := range members[o] {
							if !slices.Contains(byOperand[k], m) {
								missing = append(missing, m)
							}
						}
						s.add("D10", where+" -> "+k+" "+o, at, "the decision names some verdicts of one outcome and misses "+strings.Join(missing, ", "))
					}
				}
			}
			seen := map[ast.Node]bool{}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch v := n.(type) {
				case *ast.SwitchStmt:
					byOperand := map[string][]string{}
					for _, c := range v.Body.List {
						for _, e := range c.(*ast.CaseClause).List {
							if v.Tag == nil {
								comparedNames(e, byOperand)
								seen[e] = true
							} else if name := stringLit(e); name != "" {
								k := types.ExprString(v.Tag)
								byOperand[k] = append(byOperand[k], name)
							}
						}
					}
					judge(byOperand, v.Pos())
				case *ast.BinaryExpr:
					if !seen[v] && v.Op != token.EQL && v.Op != token.NEQ {
						byOperand := map[string][]string{}
						comparedNames(v, byOperand)
						judge(byOperand, v.Pos())
					}
					seen[v.X], seen[v.Y] = true, true
				case *ast.ParenExpr:
					seen[v.X] = seen[v.X] || seen[v]
				}
				return true
			})
		}
	})
}

var verdictNameRe = regexp.MustCompile(`^[A-Z][A-Z0-9]*(_[A-Z0-9]+)*$`)

// scanUnknownNames is D11. A verdict or an error stage that a producer writes is in the vocabulary. A name that is
// in no table has no outcome, so every reader takes it for something else.
func (s *classScan) scanUnknownNames() {
	class, _, stages := s.outcomeTables()
	if len(class) == 0 || len(stages) == 0 {
		return
	}
	reported := map[string]bool{}
	judge := func(target string, value ast.Expr) {
		name := stringLit(value)
		if name == "" {
			return
		}
		kind, known := "", false
		switch strings.ReplaceAll(strings.ToLower(target), "_", "") {
		case "verdict", "originalverdict":
			if !verdictNameRe.MatchString(name) {
				return
			}
			kind, known = "verdict", class[name] != ""
		case "errorstage":
			kind, known = "stage", stages[strings.ToLower(name)]
		default:
			return
		}
		s.checked["D11"]++
		if key := kind + " " + name; !known && !reported[key] {
			reported[key] = true
			s.add("D11", key, value.Pos(), "a producer writes this name, and the vocabulary does not have it")
		}
	}
	s.eachFile(func(_ *pkgInfo, f *ast.File) {
		ast.Inspect(f, func(n ast.Node) bool {
			switch v := n.(type) {
			case *ast.KeyValueExpr:
				if id, ok := v.Key.(*ast.Ident); ok {
					judge(id.Name, v.Value)
				} else {
					judge(stringLit(v.Key), v.Value)
				}
			case *ast.AssignStmt:
				if len(v.Lhs) == len(v.Rhs) {
					for i, l := range v.Lhs {
						judge(lastName(l), v.Rhs[i])
					}
				}
			}
			return true
		})
	})
}

// lastName is the field, variable, or string key that an assignment sets.
func lastName(e ast.Expr) string {
	switch v := e.(type) {
	case *ast.Ident:
		return v.Name
	case *ast.SelectorExpr:
		return v.Sel.Name
	case *ast.IndexExpr:
		return stringLit(v.Index)
	}
	return ""
}
