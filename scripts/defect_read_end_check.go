package main

import (
	"go/ast"
	"go/types"
)

// scanReadEnds is D8. A loop such as `for rows.Next()` or `for sc.Scan()` stops at the end of the data and also at
// an error. Only Err tells which one it was, so without it a partial read looks complete.
func (s *classScan) scanReadEnds() {
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			asked := map[types.Object]bool{}
			var loops []*ast.Ident
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch v := n.(type) {
				case *ast.CallExpr:
					if id, m := methodOnIdent(v); id != nil && m == "Err" {
						asked[pi.info.ObjectOf(id)] = true
					}
				case *ast.ForStmt:
					if v.Cond == nil {
						break
					}
					ast.Inspect(v.Cond, func(n ast.Node) bool { // the call can stand next to a limit
						if call, ok := n.(*ast.CallExpr); ok {
							if id, _ := methodOnIdent(call); id != nil && len(call.Args) == 0 && hasErrMethod(pi.info.TypeOf(id)) {
								loops = append(loops, id)
							}
						}
						return true
					})
				}
				return true
			})
			for _, id := range loops {
				s.checked["D8"]++
				if !asked[pi.info.ObjectOf(id)] {
					s.add("D8", pi.pkg.Name()+"."+funcLabel(fd)+" -> "+id.Name, id.Pos(), "the loop ends at an error as it does at the end of the data")
				}
			}
		}
	})
}

// methodOnIdent returns x and M of a call x.M(...).
func methodOnIdent(call *ast.CallExpr) (*ast.Ident, string) {
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return nil, ""
	}
	id, _ := sel.X.(*ast.Ident)
	return id, sel.Sel.Name
}

// hasErrMethod reports whether t is an iterator that keeps its error: it has the method Err() error. A context has
// one too, but its Err is what a loop condition calls.
func hasErrMethod(t types.Type) bool {
	if t == nil {
		return false
	}
	o, _, _ := types.LookupFieldOrMethod(t, true, nil, "Err")
	fn, ok := o.(*types.Func)
	if !ok {
		return false
	}
	sig := fn.Signature()
	return sig.Params().Len() == 0 && sig.Results().Len() == 1 && sig.Results().At(0).Type().String() == "error"
}
