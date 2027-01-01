package main

import (
	"go/ast"
	"strings"
)

// lockWaitHook is the function whose callback runs when the tested code starts to wait for a lock.
const lockWaitHook = "WithLockContendedHook"

// scanTimedReleases is D16. It reads the test files without types: a function with a name that starts with Lock
// returns what opens the lock. A goroutine that sleeps before it opens the lock, and a timer that opens it, count
// from the start of the test. A loaded machine reaches the lock later than that and finds it open.
func (s *classScan) scanTimedReleases() {
	eachTestFile(s.rt.root, s.rt.fset, func(f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			opens, locks := lockOpeners(fd.Body)
			s.checked["D16"] += locks
			hit := func(n ast.Node) {
				s.add("D16", f.Name.Name+"."+funcLabel(fd), n.Pos(), "the lock opens a fixed time after the start of the test, and the tested code can come later")
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch v := n.(type) {
				case *ast.CallExpr:
					switch lastName(v.Fun) {
					case lockWaitHook:
						return false
					case "AfterFunc":
						if len(v.Args) == 2 && opensLock(v.Args[1], opens, nil) {
							hit(v)
						}
					}
				case *ast.GoStmt:
					if lit, ok := v.Call.Fun.(*ast.FuncLit); ok && sleepsFirst(lit.Body) {
						own, _ := lockOpeners(lit) // it holds these locks itself, so the time is how long it holds them
						if opensLock(lit, opens, own) {
							hit(v)
						}
					}
				}
				return true
			})
		}
	})
}

// lockOpeners returns the names that receive the results of the lock calls in body, and the number of these calls.
func lockOpeners(body ast.Node) (opens map[string]bool, calls int) {
	opens = map[string]bool{}
	ast.Inspect(body, func(n ast.Node) bool {
		as, ok := n.(*ast.AssignStmt)
		if !ok || len(as.Rhs) != 1 || len(as.Lhs) < 2 {
			return true
		}
		if c, ok := as.Rhs[0].(*ast.CallExpr); ok && strings.HasPrefix(strings.ToLower(lastName(c.Fun)), "lock") {
			calls++
			for _, l := range as.Lhs {
				if id, ok := l.(*ast.Ident); ok {
					opens[id.Name] = true
				}
			}
		}
		return true
	})
	return opens, calls
}

// opensLock reports whether n is an opener, or calls one that is not in own.
func opensLock(n ast.Node, opens, own map[string]bool) bool {
	if id, ok := n.(*ast.Ident); ok {
		return opens[id.Name]
	}
	found := false
	ast.Inspect(n, func(n ast.Node) bool {
		if c, ok := n.(*ast.CallExpr); ok && opens[lastName(c.Fun)] && !own[lastName(c.Fun)] {
			found = true
		}
		return !found
	})
	return found
}

// sleepsFirst reports whether a statement of the block itself waits for a fixed time. A wait inside a loop is part of
// a loop that looks for a state.
func sleepsFirst(block *ast.BlockStmt) bool {
	for _, st := range block.List {
		e, ok := st.(*ast.ExprStmt)
		if !ok {
			continue
		}
		x := e.X
		if u, ok := x.(*ast.UnaryExpr); ok {
			x = u.X // <-time.After(d)
		}
		if c, ok := x.(*ast.CallExpr); ok && (lastName(c.Fun) == "Sleep" || lastName(c.Fun) == "After") {
			return true
		}
	}
	return false
}
