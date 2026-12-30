package main

import (
	"go/ast"
	"go/token"
	"go/types"
	"slices"
	"strconv"
	"strings"
)

// synonymTables reads every package-level map[string]string whose name ends in "Synonyms". Each table lists the
// names that different producers give to one outcome. The result maps a name to all names of its outcome.
// normalizers holds the functions that read such a table, and the functions that return only their results.
func (s *classScan) synonymTables() (groups map[string][]string, normalizers map[types.Object]bool) {
	groups, normalizers = map[string][]string{}, map[types.Object]bool{}
	tables := map[types.Object]bool{}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			gd, ok := d.(*ast.GenDecl)
			if !ok || gd.Tok != token.VAR {
				continue
			}
			for _, sp := range gd.Specs {
				vs := sp.(*ast.ValueSpec)
				if len(vs.Names) != 1 || len(vs.Values) != 1 || !strings.HasSuffix(vs.Names[0].Name, "Synonyms") {
					continue
				}
				lit, ok := vs.Values[0].(*ast.CompositeLit)
				if !ok {
					continue
				}
				tables[pi.info.Defs[vs.Names[0]]] = true
				byName := map[string][]string{}
				for _, el := range lit.Elts {
					if kv, ok := el.(*ast.KeyValueExpr); ok {
						name, to := stringLit(kv.Key), stringLit(kv.Value)
						byName[to] = append(byName[to], name)
					}
				}
				for to, names := range byName {
					all := append(names, to)
					slices.Sort(all)
					for _, n := range all {
						groups[n] = all
					}
				}
			}
		}
	})
	for grew := true; grew; { // a wrapper of a wrapper needs one more round
		grew = false
		s.eachFile(func(pi *pkgInfo, f *ast.File) {
			for _, d := range f.Decls {
				fd, ok := d.(*ast.FuncDecl)
				if !ok || fd.Body == nil || fd.Type.Results == nil || normalizers[pi.info.Defs[fd.Name]] {
					continue
				}
				if t := pi.info.TypeOf(fd.Type.Results.List[0].Type); t == nil || t.String() != "string" {
					continue
				}
				readsTable := false
				ast.Inspect(fd.Body, func(n ast.Node) bool {
					id, ok := n.(*ast.Ident)
					readsTable = readsTable || ok && tables[pi.info.Uses[id]]
					return !readsTable
				})
				if readsTable || returnsNormalized(pi.info, fd.Body, normalizers) {
					normalizers[pi.info.Defs[fd.Name]] = true
					grew = true
				}
			}
		})
	}
	return groups, normalizers
}

func stringLit(e ast.Expr) string {
	if b, ok := ast.Unparen(e).(*ast.BasicLit); ok && b.Kind == token.STRING {
		v, _ := strconv.Unquote(b.Value)
		return v
	}
	return ""
}

// returnsNormalized says that the first result of every return is a literal or a normalized name, and that at
// least one is a normalized name.
func returnsNormalized(info *types.Info, body *ast.BlockStmt, normalizers map[types.Object]bool) bool {
	some, all := false, true
	ast.Inspect(body, func(n ast.Node) bool {
		if _, ok := n.(*ast.FuncLit); ok {
			return false
		}
		if r, ok := n.(*ast.ReturnStmt); ok && len(r.Results) > 0 {
			if isNormalized(info, body, r.Results[0], normalizers) {
				some = true
			} else if tv := info.Types[r.Results[0]]; tv.Value == nil {
				all = false
			}
		}
		return true
	})
	return some && all
}

// isNormalized says that e is a call of a normalizer, or a local variable that only such calls and literals set.
func isNormalized(info *types.Info, body ast.Node, e ast.Expr, normalizers map[types.Object]bool) bool {
	e = ast.Unparen(e)
	if c, ok := e.(*ast.CallExpr); ok {
		f := calleeOf(info, c)
		return f != nil && normalizers[f]
	}
	id, ok := e.(*ast.Ident)
	if !ok {
		return false
	}
	obj := info.ObjectOf(id)
	some, all := false, true
	ast.Inspect(body, func(n ast.Node) bool {
		a, ok := n.(*ast.AssignStmt)
		if !ok {
			return true
		}
		for i, l := range a.Lhs {
			lid, ok := l.(*ast.Ident)
			if !ok || info.ObjectOf(lid) != obj {
				continue
			}
			rhs := a.Rhs[0]
			if len(a.Rhs) == len(a.Lhs) {
				rhs = a.Rhs[i]
			} else if i > 0 {
				all = false
				continue
			}
			if c, ok := ast.Unparen(rhs).(*ast.CallExpr); ok && calleeOf(info, c) != nil && normalizers[calleeOf(info, c)] {
				some = true
			} else if info.Types[rhs].Value == nil {
				all = false
			}
		}
		return true
	})
	return some && all
}

// scanHalfVocabulary is D5. Two producers can name one outcome differently. A decision that lists some of the
// names, and not all, treats the same outcome in two ways. It must list all of them or normalize first.
func (s *classScan) scanHalfVocabulary() {
	groups, normalizers := s.synonymTables()
	if len(groups) == 0 {
		return
	}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil || normalizers[pi.info.Defs[fd.Name]] {
				continue
			}
			where := pi.pkg.Name() + "." + funcLabel(fd)
			judge := func(operand ast.Expr, names []string, at token.Pos) {
				var missing []string
				known := false
				for _, n := range names {
					for _, other := range groups[n] {
						known = true
						if !slices.Contains(names, other) && !slices.Contains(missing, other) {
							missing = append(missing, other)
						}
					}
				}
				if !known {
					return
				}
				s.checked["D5"]++
				if len(missing) == 0 || isNormalized(pi.info, fd.Body, operand, normalizers) {
					return
				}
				slices.Sort(missing)
				s.add("D5", where+" -> "+types.ExprString(operand), at,
					"the decision knows some names of an outcome and misses "+strings.Join(missing, ", "))
			}
			seen := map[ast.Node]bool{}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch v := n.(type) {
				case *ast.SwitchStmt:
					if v.Tag == nil {
						return true
					}
					for _, c := range v.Body.List {
						var names []string
						for _, e := range c.(*ast.CaseClause).List {
							names = append(names, stringLit(e))
						}
						judge(v.Tag, names, c.Pos())
					}
				case *ast.BinaryExpr:
					if seen[v] {
						return true
					}
					byOperand := map[string][]string{}
					operands := map[string]*ast.BinaryExpr{}
					var order []string
					ast.Inspect(v, func(m ast.Node) bool {
						b, ok := m.(*ast.BinaryExpr)
						if !ok {
							return true
						}
						seen[b] = true
						if b.Op != token.EQL && b.Op != token.NEQ {
							return true
						}
						if name := stringLit(b.Y); name != "" {
							k := types.ExprString(b.X)
							if operands[k] == nil {
								operands[k] = b
								order = append(order, k)
							}
							byOperand[k] = append(byOperand[k], name)
						}
						return true
					})
					for _, k := range order {
						judge(operands[k].X, byOperand[k], operands[k].Pos())
					}
				}
				return true
			})
		}
	})
}
