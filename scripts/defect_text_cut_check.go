package main

import (
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
)

// asciiCutMax is the longest constant cut that D7 accepts. Short cuts take the start of a hash or an ID.
const asciiCutMax = 16

// byteCutWaiver starts a comment that accepts one cut. The reason says why no reader can see half a character.
const byteCutWaiver = "// byte-cut: "

// scanTextCuts is D7. A string that is cut to a size limit can hold any language, and a cut at a byte index can
// split a character. The limit is a constant, a parameter, or arithmetic on them. An index that a search or a
// loop found is no limit, because it already stands between two characters.
func (s *classScan) scanTextCuts() {
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			c := cutScan{info: pi.info, defs: localValues(pi.info, fd.Body), params: map[types.Object]bool{}}
			ast.Inspect(fd, func(n ast.Node) bool {
				if ft, ok := n.(*ast.FuncType); ok { // the function and each closure in it
					for _, p := range ft.Params.List {
						for _, n := range p.Names {
							c.params[pi.info.Defs[n]] = true
						}
					}
				}
				return true
			})
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				sl, ok := n.(*ast.SliceExpr)
				if !ok || !isStringType(pi.info.TypeOf(sl.X)) {
					return true
				}
				s.checked["D7"]++
				limit := sl.High
				if sl.High == nil {
					limit = c.tailLimit(sl)
				} else if sl.Low != nil && !c.isZero(sl.Low) {
					return true
				}
				if limit != nil && c.isLimit(limit, 0) && !c.isShort(limit) {
					s.add("D7", pi.pkg.Name()+"."+funcLabel(fd)+" -> "+types.ExprString(sl.X), sl.Pos(), "a cut at a byte limit can split a character")
				}
				return true
			})
		}
	})
}

func isStringType(t types.Type) bool {
	if t == nil {
		return false
	}
	b, ok := t.Underlying().(*types.Basic)
	return ok && b.Info()&types.IsString != 0
}

type cutScan struct {
	info   *types.Info
	defs   map[types.Object][]ast.Expr
	params map[types.Object]bool
}

// localValues maps each local variable to every value that it gets. A nil value is one that has no expression of
// its own, such as a counter step or one result of a call.
func localValues(info *types.Info, body ast.Node) map[types.Object][]ast.Expr {
	vals := map[types.Object][]ast.Expr{}
	add := func(l, v ast.Expr) {
		if id, ok := l.(*ast.Ident); ok {
			vals[info.ObjectOf(id)] = append(vals[info.ObjectOf(id)], v)
		}
	}
	ast.Inspect(body, func(n ast.Node) bool {
		switch v := n.(type) {
		case *ast.AssignStmt:
			for i, l := range v.Lhs {
				if len(v.Lhs) == len(v.Rhs) && (v.Tok == token.DEFINE || v.Tok == token.ASSIGN) {
					add(l, v.Rhs[i])
				} else {
					add(l, nil)
				}
			}
		case *ast.ValueSpec:
			for i, l := range v.Names {
				if len(v.Names) == len(v.Values) {
					add(l, v.Values[i])
				} else if len(v.Values) > 0 { // without a value, the later assignments decide
					add(l, nil)
				}
			}
		case *ast.IncDecStmt:
			add(v.X, nil)
		case *ast.RangeStmt:
			add(v.Key, nil)
			add(v.Value, nil)
		}
		return true
	})
	return vals
}

// tailLimit returns n of s[len(s)-n:].
func (c cutScan) tailLimit(sl *ast.SliceExpr) ast.Expr {
	if b, ok := sl.Low.(*ast.BinaryExpr); ok && b.Op == token.SUB && c.isLenOf(b.X, sl.X) {
		return b.Y
	}
	return nil
}

func (c cutScan) isZero(e ast.Expr) bool {
	v := c.info.Types[e].Value
	return v != nil && constant.Sign(v) == 0
}

func (c cutScan) isLenOf(e, of ast.Expr) bool {
	call, ok := e.(*ast.CallExpr)
	return ok && c.builtin(call) == "len" && types.ExprString(call.Args[0]) == types.ExprString(of)
}

func (c cutScan) builtin(call *ast.CallExpr) string {
	if id, ok := call.Fun.(*ast.Ident); ok {
		if b, ok := c.info.Uses[id].(*types.Builtin); ok {
			return b.Name()
		}
	}
	return ""
}

// isLimit reports whether e is a size that does not depend on where characters start.
func (c cutScan) isLimit(e ast.Expr, depth int) bool {
	if e == nil || depth > 4 {
		return false
	}
	if c.info.Types[e].Value != nil {
		return true
	}
	switch v := e.(type) {
	case *ast.ParenExpr:
		return c.isLimit(v.X, depth+1)
	case *ast.BinaryExpr:
		return c.isLimit(v.X, depth+1) && (c.isLimit(v.Y, depth+1) || isLen(c, v.Y))
	case *ast.SelectorExpr:
		return c.info.Selections[v] != nil
	case *ast.Ident:
		o := c.info.ObjectOf(v)
		for _, v := range c.defs[o] {
			if !c.isLimit(v, depth+1) {
				return false
			}
		}
		return c.params[o] || len(c.defs[o]) > 0
	case *ast.CallExpr:
		if name := c.builtin(v); name == "min" || name == "max" {
			for _, a := range v.Args {
				if c.isLimit(a, depth+1) {
					return true
				}
			}
		}
	}
	return false
}

func isLen(c cutScan, e ast.Expr) bool {
	call, ok := e.(*ast.CallExpr)
	return ok && c.builtin(call) == "len"
}

// isShort reports whether the limit is a constant, or a min with a constant, of asciiCutMax or less.
func (c cutScan) isShort(e ast.Expr) bool {
	if v := c.info.Types[e].Value; v != nil {
		n, ok := constant.Int64Val(constant.ToInt(v))
		return ok && n <= asciiCutMax
	}
	if call, ok := e.(*ast.CallExpr); ok && c.builtin(call) == "min" {
		for _, a := range call.Args {
			if c.info.Types[a].Value != nil && c.isShort(a) {
				return true
			}
		}
	}
	return false
}
