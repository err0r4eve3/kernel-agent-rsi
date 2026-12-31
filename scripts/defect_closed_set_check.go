package main

import (
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"slices"
	"strings"
)

// closedSets reads the package-level lists of allowed field values. The list of field F of struct T is the []string
// variable <T><F>s in the package of T, for example FrictionKinds for Friction.Kind.
func (s *classScan) closedSets() map[string][]string {
	sets := map[string][]string{}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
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
				var names []string
				for _, el := range lit.Elts {
					if tv := pi.info.Types[el]; tv.Value != nil {
						names = append(names, constText(tv))
					}
				}
				if len(names) > 1 && len(names) == len(lit.Elts) {
					sets[pi.pkg.Path()+"."+vs.Names[0].Name] = names
				}
			}
		}
	})
	return sets
}

func constText(tv types.TypeAndValue) string {
	if tv.Value == nil || tv.Value.Kind() != constant.String {
		return ""
	}
	return constant.StringVal(tv.Value)
}

func namedOf(t types.Type) *types.Named {
	if p, ok := types.Unalias(t).(*types.Pointer); ok {
		t = p.Elem()
	}
	n, _ := types.Unalias(t).(*types.Named)
	return n
}

// scanClosedSets is the second half of D11. A constant that code puts into a field with a closed set is in the set.
// The writer of the field refuses another value, and the record is lost.
func (s *classScan) scanClosedSets() {
	sets := s.closedSets()
	judge := func(pi *pkgInfo, owner types.Type, field string, value ast.Expr) {
		n := namedOf(owner)
		tv := pi.info.Types[value]
		if n == nil || n.Obj().Pkg() == nil || tv.Value == nil {
			return
		}
		allowed := sets[n.Obj().Pkg().Path()+"."+n.Obj().Name()+field+"s"]
		if allowed == nil {
			return
		}
		s.checked["D11"]++
		if v := constText(tv); v != "" && !slices.Contains(allowed, v) {
			s.add("D11", n.Obj().Name()+"."+field+" "+v, value.Pos(), "the closed set of this field does not have the value: "+strings.Join(allowed, ", "))
		}
	}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		ast.Inspect(f, func(n ast.Node) bool {
			switch v := n.(type) {
			case *ast.CompositeLit:
				for _, el := range v.Elts {
					if kv, ok := el.(*ast.KeyValueExpr); ok {
						if id, ok := kv.Key.(*ast.Ident); ok {
							judge(pi, pi.info.TypeOf(v), id.Name, kv.Value)
						}
					}
				}
			case *ast.AssignStmt:
				if len(v.Lhs) == len(v.Rhs) {
					for i, l := range v.Lhs {
						if sel, ok := l.(*ast.SelectorExpr); ok {
							judge(pi, pi.info.TypeOf(sel.X), sel.Sel.Name, v.Rhs[i])
						}
					}
				}
			}
			return true
		})
	})
}

// scanOwnLogWriters is D12. Only package proc opens a file for append and writes to it. Another copy of these steps
// misses one of them: the end of a line that a crash cut off, the error of Close, or the error of Write. A file that
// becomes the output of a child process is no copy, also when the parent writes a line into it first.
func (s *classScan) scanOwnLogWriters() {
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			files := map[types.Object]token.Pos{}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				as, ok := n.(*ast.AssignStmt)
				if !ok || len(as.Rhs) != 1 {
					return true
				}
				call, ok := as.Rhs[0].(*ast.CallExpr)
				if !ok || !strings.HasSuffix(types.ExprString(call.Fun), "OpenFile") || !namesAppend(call) {
					return true
				}
				s.checked["D12"]++
				if id, ok := as.Lhs[0].(*ast.Ident); ok {
					if o := pi.info.ObjectOf(id); o != nil {
						files[o] = call.Pos()
					}
				}
				return true
			})
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				if as, ok := n.(*ast.AssignStmt); ok && len(as.Lhs) == 1 && len(as.Rhs) == 1 && lastName(as.Lhs[0]) == "Stdout" {
					if id, ok := as.Rhs[0].(*ast.Ident); ok {
						delete(files, pi.info.ObjectOf(id))
					}
				}
				return true
			})
			if pi.pkg.Name() == "proc" || len(files) == 0 {
				continue
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				var target ast.Expr
				if sel, ok := call.Fun.(*ast.SelectorExpr); ok {
					switch {
					case strings.HasPrefix(sel.Sel.Name, "Write"):
						target = sel.X
					case strings.HasPrefix(sel.Sel.Name, "Fprint") && len(call.Args) > 0:
						target = call.Args[0]
					}
				}
				if id, ok := target.(*ast.Ident); ok {
					if at, ok := files[pi.info.ObjectOf(id)]; ok {
						delete(files, pi.info.ObjectOf(id))
						s.add("D12", pi.pkg.Name()+"."+funcLabel(fd), at, "the function appends to a file with its own steps")
					}
				}
				return true
			})
		}
	})
}

func namesAppend(call *ast.CallExpr) bool {
	found := false
	ast.Inspect(call, func(n ast.Node) bool {
		if sel, ok := n.(*ast.SelectorExpr); ok && sel.Sel.Name == "O_APPEND" {
			found = true
		}
		return !found
	})
	return found
}

// scanOwnDocumentWriters is the second half of D12. Only package proc encodes a JSON document for a file. A copy of
// these steps drops the error of the encoder, and then the file is empty, or a reader can see half a document.
func (s *classScan) scanOwnDocumentWriters() {
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		if pi.pkg.Name() == "proc" {
			return
		}
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			docs := map[types.Object]token.Pos{}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				if as, ok := n.(*ast.AssignStmt); ok && len(as.Rhs) == 1 {
					call, isCall := as.Rhs[0].(*ast.CallExpr)
					if id, isID := as.Lhs[0].(*ast.Ident); isCall && isID {
						if fn := calleeOf(pi.info, call); fn != nil && fn.Pkg() != nil && fn.Pkg().Path() == "encoding/json" && strings.HasPrefix(fn.Name(), "Marshal") {
							s.checked["D12"]++
							docs[pi.info.ObjectOf(id)] = as.Pos()
						}
					}
				}
				return true
			})
			written := map[types.Object]int{}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				call, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				if fn := calleeOf(pi.info, call); fn == nil || !strings.HasPrefix(fn.Name(), "WriteFile") {
					return true
				}
				for o := range docs {
					written[o] += countUses(pi.info, call, o)
				}
				return true
			})
			for o, at := range docs {
				// Bytes that the function also hashes, checks or sends are more than a file.
				if n := written[o]; o != nil && n > 0 && n == countUses(pi.info, fd.Body, o) {
					s.add("D12", pi.pkg.Name()+"."+funcLabel(fd), at, "the function writes a JSON document with its own steps")
				}
			}
		}
	})
}

// countUses counts where n reads o. A definition of o is no use.
func countUses(info *types.Info, n ast.Node, o types.Object) int {
	uses := 0
	ast.Inspect(n, func(n ast.Node) bool {
		if id, ok := n.(*ast.Ident); ok && o != nil && info.Uses[id] == o {
			uses++
		}
		return true
	})
	return uses
}
