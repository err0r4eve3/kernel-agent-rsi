package main

import (
	"fmt"
	"go/ast"
	"go/constant"
	"go/types"
)

// scanIdleParams is D14. A parameter of a private function that the function does not read is no input, and neither is an
// option that every caller leaves at the same true, false, nil, 0 or "": the code behind the other value does not run.
// A name or a size that all callers share is fine, because it says at the call what the function works on.
// Functions that are used as values keep the signature that their user asks for.
func (s *classScan) scanIdleParams() {
	type param struct {
		fd     *ast.FuncDecl
		pi     *pkgInfo
		index  int
		calls  int
		value  string
		varies bool
	}
	params := map[*types.Func][]*param{}
	byInterface := map[string]bool{} // a method of an interface keeps the signature of the interface
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil || ast.IsExported(fd.Name.Name) {
				continue
			}
			fn, ok := pi.info.Defs[fd.Name].(*types.Func)
			if !ok || fn.Signature().Variadic() {
				continue
			}
			for i := range fn.Signature().Params().Len() {
				params[fn] = append(params[fn], &param{fd: fd, pi: pi, index: i})
			}
		}
	})
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		called := map[*ast.Ident]bool{}
		ast.Inspect(f, func(n ast.Node) bool {
			switch v := n.(type) {
			case *ast.InterfaceType:
				for _, m := range v.Methods.List {
					for _, id := range m.Names {
						byInterface[id.Name] = true
					}
				}
			case *ast.CallExpr:
				fn := calleeOf(pi.info, v)
				switch id := ast.Unparen(v.Fun).(type) {
				case *ast.Ident:
					called[id] = true
				case *ast.SelectorExpr:
					called[id.Sel] = true
				}
				for _, p := range params[fn] {
					p.calls++
					if len(v.Args) <= p.index { // f(g()) passes the results of g
						p.varies = true
						continue
					}
					value := optionValue(pi.info.Types[v.Args[p.index]])
					if value == "" || p.value != "" && value != p.value {
						p.varies = true
					}
					p.value = value
				}
			case *ast.Ident:
				if fn, ok := pi.info.Uses[v].(*types.Func); ok && !called[v] {
					delete(params, fn)
				}
			}
			return true
		})
	})
	for fn, ps := range params {
		if fn.Signature().Recv() != nil && byInterface[fn.Name()] {
			continue
		}
		s.checked["D14"] += len(ps)
		for _, p := range ps {
			v := fn.Signature().Params().At(p.index)
			if v.Name() == "" || v.Name() == "_" {
				continue
			}
			where := p.pi.pkg.Name() + "." + funcLabel(p.fd) + "(" + v.Name() + ")"
			switch {
			case countUses(p.pi.info, p.fd.Body, v) == 0:
				s.add("D14", where, p.fd.Pos(), "the function does not read this parameter")
			case p.calls > 1 && !p.varies:
				s.add("D14", where, p.fd.Pos(), fmt.Sprintf("each of the %d calls passes %s", p.calls, p.value))
			}
		}
	}
}

// optionValue names a value that switches an option on or off, or returns "" for any other value.
func optionValue(tv types.TypeAndValue) string {
	switch {
	case tv.IsNil():
		return "nil"
	case tv.Value == nil:
		return ""
	case tv.Value.Kind() == constant.Bool:
		return tv.Value.String()
	case tv.Value.ExactString() == "0" || tv.Value.ExactString() == `""`:
		return tv.Value.ExactString()
	}
	return ""
}
