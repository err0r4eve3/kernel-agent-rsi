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
			report := func(key string, pos token.Pos) {
				p, dup := first[key]
				if !dup {
					first[key] = place{where, pos}
					return
				}
				pair := []string{p.where, where}
				slices.Sort(pair)
				name := strings.Join(pair, " ~ ")
				if p.where == where || seen[name] {
					return
				}
				seen[name] = true
				s.add("D13", name, pos, fmt.Sprintf("the same steps are at %s", s.pos(p.pos)))
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				var list []ast.Stmt
				switch v := n.(type) {
				case *ast.CompositeLit: // a conversion between two types, whatever statement it stands in
					if key, size := codeShape(pi.info, v); size >= twinCodeMin {
						report(key, v.Pos())
					}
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
					report(strings.Join(shapes[i:end], ";"), list[i].Pos())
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

// scanPassThrough is the second half of D13. A function that only calls another function of this module, with its own
// parameters in the same order, is a second name for it. A function of the standard library is no such target: one
// package can own the use of it.
func (s *classScan) scanPassThrough() {
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Recv != nil || fd.Body == nil || len(fd.Body.List) != 1 {
				continue
			}
			var call *ast.CallExpr
			switch st := fd.Body.List[0].(type) {
			case *ast.ReturnStmt:
				if len(st.Results) == 1 {
					call, _ = st.Results[0].(*ast.CallExpr)
				}
			case *ast.ExprStmt:
				call, _ = st.X.(*ast.CallExpr)
			}
			if call == nil {
				continue
			}
			fn := calleeOf(pi.info, call)
			if fn == nil || !s.inModule(fn) || fn.Signature().Recv() != nil {
				continue
			}
			var params, args []string
			for _, fl := range fd.Type.Params.List {
				for _, n := range fl.Names {
					params = append(params, n.Name)
				}
			}
			for _, a := range call.Args {
				args = append(args, types.ExprString(a))
			}
			if len(params) > 0 && slices.Equal(params, args) {
				s.add("D13", pi.pkg.Name()+"."+fd.Name.Name+" -> "+fn.Name(), fd.Pos(), "the function only passes its parameters on to "+fn.Name())
			}
		}
	})
}
