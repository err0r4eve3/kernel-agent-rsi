package main

import (
	"fmt"
	"go/ast"
	"go/token"
	"slices"
	"strings"
)

// twinListMin is how many names two lists must share to state the same rule. twinListShare is the least part of
// the shorter list that must be shared.
const (
	twinListMin   = 5
	twinListShare = 0.7
)

type nameList struct {
	where string
	pos   token.Pos
	names []string
}

// scanTwinLists is D6. Two functions that list almost the same names, and not exactly the same, state one rule
// twice, and one of them was not updated. The rule belongs in one function that both call.
func (s *classScan) scanTwinLists() {
	var lists []nameList
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			where := pi.pkg.Name() + ".var"
			if fd, ok := d.(*ast.FuncDecl); ok {
				where = pi.pkg.Name() + "." + funcLabel(fd)
			} else if gd, ok := d.(*ast.GenDecl); ok && gd.Tok == token.VAR {
				if vs, ok := gd.Specs[0].(*ast.ValueSpec); ok {
					where = pi.pkg.Name() + "." + vs.Names[0].Name
				}
			}
			ast.Inspect(d, func(n ast.Node) bool {
				var es []ast.Expr
				switch v := n.(type) {
				case *ast.CaseClause:
					es = v.List
				case *ast.CompositeLit:
					if _, ok := v.Type.(*ast.ArrayType); ok {
						es = v.Elts
					}
				}
				var names []string
				for _, e := range es {
					if name := stringLit(e); name != "" && !slices.Contains(names, name) {
						names = append(names, name)
					}
				}
				if len(names) >= twinListMin {
					s.checked["D6"]++
					lists = append(lists, nameList{where, n.Pos(), names})
				}
				return true
			})
		}
	})
	for i, a := range lists {
		for _, b := range lists[i+1:] {
			if a.where == b.where {
				continue
			}
			shared := 0
			for _, n := range a.names {
				if slices.Contains(b.names, n) {
					shared++
				}
			}
			short := min(len(a.names), len(b.names))
			if shared < twinListMin || float64(shared) < twinListShare*float64(short) || shared == max(len(a.names), len(b.names)) {
				continue
			}
			pair := []string{a.where, b.where}
			slices.Sort(pair)
			s.add("D6", strings.Join(pair, " ~ "), b.pos, fmt.Sprintf("the lists share %d of %d names and differ in the rest", shared, short))
		}
	}
}
