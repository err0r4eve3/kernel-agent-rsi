package main

import (
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"reflect"
	"slices"
	"strings"
)

// twinCodeMin is the number of syntax nodes that two functions may share by chance or by idiom.
const twinCodeMin = 40

// scanTwinCode is D13. Two functions that run the same steps over at least twinCodeMin syntax nodes are copies, also
// when a copy uses other names for its variables. A fix in one copy does not reach the other one.
func (s *classScan) scanTwinCode() {
	type place struct {
		where string
		pos   token.Pos
	}
	first := map[string]place{}
	seen := map[string]bool{}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			s.checked["D13"]++
			where := pi.pkg.Name() + "." + funcLabel(fd)
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				var list []ast.Stmt
				switch v := n.(type) {
				case *ast.BlockStmt:
					list = v.List
				case *ast.CaseClause:
					list = v.Body
				case *ast.CommClause:
					list = v.Body
				}
				shapes, sizes := make([]string, len(list)), make([]int, len(list))
				for i, st := range list {
					shapes[i], sizes[i] = codeShape(pi.info, st)
				}
				for i := range list {
					// The shortest run of statements from i that is long enough. A longer copy starts with the same run.
					size, end := 0, i
					for ; end < len(list) && size < twinCodeMin; end++ {
						size += sizes[end]
					}
					if size < twinCodeMin {
						break
					}
					key := strings.Join(shapes[i:end], ";")
					p, dup := first[key]
					if !dup {
						first[key] = place{where, list[i].Pos()}
						continue
					}
					pair := []string{p.where, where}
					slices.Sort(pair)
					name := strings.Join(pair, " ~ ")
					if p.where == where || seen[name] {
						continue
					}
					seen[name] = true
					s.add("D13", name, list[i].Pos(), fmt.Sprintf("the same steps are at %s", s.pos(p.pos)))
				}
				return true
			})
		}
	})
}

// codeShape writes the syntax tree of n without the names of its local variables, and counts the nodes. Names of
// functions, fields, types and constants stay, because they say what the code does.
func codeShape(info *types.Info, n ast.Node) (string, int) {
	var sb strings.Builder
	size := 0
	ast.Inspect(n, func(n ast.Node) bool {
		if n == nil {
			sb.WriteByte(')')
			return false
		}
		size++
		sb.WriteByte('(')
		sb.WriteString(strings.TrimPrefix(reflect.TypeOf(n).String(), "*ast."))
		switch v := n.(type) {
		case *ast.Ident:
			if !isLocalVar(info, v) {
				sb.WriteString(" " + v.Name)
			}
		case *ast.BasicLit:
			sb.WriteString(" " + v.Value)
		case *ast.BinaryExpr:
			sb.WriteString(" " + v.Op.String())
		case *ast.UnaryExpr:
			sb.WriteString(" " + v.Op.String())
		case *ast.AssignStmt:
			sb.WriteString(" " + v.Tok.String())
		case *ast.IncDecStmt:
			sb.WriteString(" " + v.Tok.String())
		case *ast.BranchStmt:
			sb.WriteString(" " + v.Tok.String())
		}
		return true
	})
	return sb.String(), size
}

func isLocalVar(info *types.Info, id *ast.Ident) bool {
	obj := info.ObjectOf(id)
	if obj == nil {
		return true // the name in `switch x := v.(type)` has no object of its own
	}
	v, ok := obj.(*types.Var)
	return ok && !v.IsField() && (v.Pkg() == nil || v.Parent() != v.Pkg().Scope())
}
