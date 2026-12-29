// Defect-class gates. Each check states a property of a whole class of defects that code review found more
// than once, so it must not list the functions, fields, or files of a known bug:
//   - D1: a struct field that production code reads has a production writer
//   - D2: the error of a call that changes stored state reaches a handler, a log, or the caller
//   - D3: a struct that several production entries build gets the same optional inputs from each of them
//
// docs/defect-classes.json records the classes, their occurrences, and the known violations.
package main

import (
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"path/filepath"
	"sort"
	"strings"
)

// classHit is one violation. Key has no line number, so an unrelated edit does not change it.
type classHit struct {
	Check string
	Key   string
	Pos   string
	Text  string
}

type classScan struct {
	rt      *repoTypes
	hits    []classHit
	checked map[string]int
	waived  map[string]bool // "file:line" of the statements that a waiver comment covers
}

// waiverPrefix starts a comment, on the line of the statement or the line above, that accepts one lost error.
// A reason must follow it.
const waiverPrefix = "// best-effort: "

func (s *classScan) collectWaivers() {
	s.eachFile(func(_ *pkgInfo, f *ast.File) {
		for _, g := range f.Comments {
			for _, c := range g.List {
				if reason, ok := strings.CutPrefix(c.Text, waiverPrefix); ok && strings.TrimSpace(reason) != "" {
					at := s.rt.fset.Position(c.Pos())
					s.waived[fmt.Sprintf("%s:%d", at.Filename, at.Line)] = true
					s.waived[fmt.Sprintf("%s:%d", at.Filename, at.Line+1)] = true
				}
			}
		}
	})
}

func (s *classScan) pos(p token.Pos) string {
	at := s.rt.fset.Position(p)
	rel, err := filepath.Rel(s.rt.root, at.Filename)
	if err != nil {
		rel = at.Filename
	}
	return fmt.Sprintf("%s:%d", filepath.ToSlash(rel), at.Line)
}

func (s *classScan) add(check, key string, p token.Pos, text string) {
	if at := s.rt.fset.Position(p); check == "D2" && s.waived[fmt.Sprintf("%s:%d", at.Filename, at.Line)] {
		return
	}
	s.hits = append(s.hits, classHit{Check: check, Key: key, Pos: s.pos(p), Text: text})
}

func runClassScan(rt *repoTypes) *classScan {
	s := &classScan{rt: rt, checked: map[string]int{}, waived: map[string]bool{}}
	s.collectWaivers()
	s.scanUnwiredFields()
	s.scanLostErrors()
	s.scanEntryParity()
	sort.SliceStable(s.hits, func(i, j int) bool {
		a, b := s.hits[i], s.hits[j]
		if a.Check != b.Check {
			return a.Check < b.Check
		}
		return a.Key < b.Key
	})
	// The same call can lose its error more than once in one function. Number the repeats, so that the baseline
	// covers only as many as it lists.
	n := map[string]int{}
	for i := range s.hits {
		id := s.hits[i].Check + s.hits[i].Key
		if n[id]++; n[id] > 1 {
			s.hits[i].Key += fmt.Sprintf(" #%d", n[id])
		}
	}
	return s
}

func (s *classScan) eachFile(visit func(pi *pkgInfo, f *ast.File)) {
	for _, d := range s.rt.dirs {
		pi := s.rt.pkgs[d]
		if pi.info == nil {
			continue
		}
		for _, f := range pi.files {
			visit(pi, f)
		}
	}
}

func (s *classScan) inModule(o types.Object) bool {
	return o != nil && o.Pkg() != nil && (o.Pkg().Path() == s.rt.modPath || strings.HasPrefix(o.Pkg().Path(), s.rt.modPath+"/"))
}

// structOf returns the named struct behind t, through one pointer.
func structOf(t types.Type) (*types.Named, *types.Struct) {
	if t == nil {
		return nil, nil
	}
	if p, ok := t.Underlying().(*types.Pointer); ok {
		t = p.Elem()
	}
	n, ok := types.Unalias(t).(*types.Named)
	if !ok {
		return nil, nil
	}
	st, _ := n.Underlying().(*types.Struct)
	return n, st
}

func typeLabel(n *types.Named) string {
	if n.Obj().Pkg() == nil {
		return n.Obj().Name()
	}
	return n.Obj().Pkg().Name() + "." + n.Obj().Name()
}

// baseSelector strips index, star, slice, and paren wrappers: x.F[k] and (*x.F) both write x.F.
func baseSelector(e ast.Expr) *ast.SelectorExpr {
	for {
		switch v := e.(type) {
		case *ast.ParenExpr:
			e = v.X
		case *ast.IndexExpr:
			e = v.X
		case *ast.SliceExpr:
			e = v.X
		case *ast.StarExpr:
			e = v.X
		case *ast.SelectorExpr:
			return v
		default:
			return nil
		}
	}
}

// scanUnwiredFields is D1. A field with a tag is left out, because a decoder can fill it. A struct-typed
// field is left out, because its zero value is ready to use (sync.Mutex, bytes.Buffer).
func (s *classScan) scanUnwiredFields() {
	reads, writes := map[*types.Var]token.Pos{}, map[*types.Var]bool{}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		written := map[*ast.SelectorExpr]bool{}
		mark := func(e ast.Expr) {
			if sel := baseSelector(e); sel != nil {
				if v, ok := pi.info.Uses[sel.Sel].(*types.Var); ok && v.IsField() {
					writes[v] = true
					written[sel] = true
				}
			}
		}
		ast.Inspect(f, func(n ast.Node) bool {
			switch v := n.(type) {
			case *ast.AssignStmt:
				for _, l := range v.Lhs {
					mark(l)
				}
			case *ast.IncDecStmt:
				mark(v.X)
			case *ast.RangeStmt:
				if v.Key != nil {
					mark(v.Key)
				}
				if v.Value != nil {
					mark(v.Value)
				}
			case *ast.UnaryExpr:
				if v.Op == token.AND {
					mark(v.X)
				}
			case *ast.CompositeLit:
				_, st := structOf(pi.info.Types[v].Type)
				if st == nil {
					return true
				}
				for i, el := range v.Elts {
					if kv, ok := el.(*ast.KeyValueExpr); ok {
						if id, ok := kv.Key.(*ast.Ident); ok {
							if fv, ok := pi.info.Uses[id].(*types.Var); ok {
								writes[fv] = true
							}
						}
					} else if i < st.NumFields() {
						writes[st.Field(i)] = true
					}
				}
			}
			return true
		})
		ast.Inspect(f, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok && !written[sel] {
				if v, ok := pi.info.Uses[sel.Sel].(*types.Var); ok && v.IsField() {
					if _, seen := reads[v]; !seen {
						reads[v] = sel.Pos()
					}
				}
			}
			return true
		})
	})
	for _, d := range s.rt.dirs {
		pi := s.rt.pkgs[d]
		if pi.pkg == nil {
			continue
		}
		for _, name := range pi.pkg.Scope().Names() {
			tn, ok := pi.pkg.Scope().Lookup(name).(*types.TypeName)
			if !ok || tn.IsAlias() {
				continue
			}
			n, st := structOf(tn.Type())
			if st == nil {
				continue
			}
			for i := range st.NumFields() {
				fv := st.Field(i)
				if _, isStruct := fv.Type().Underlying().(*types.Struct); isStruct || fv.Embedded() || st.Tag(i) != "" {
					continue
				}
				at, read := reads[fv]
				if !read {
					continue // C9 owns fields that nothing reads
				}
				s.checked["D1"]++
				if !writes[fv] {
					s.add("D1", typeLabel(n)+"."+fv.Name(), at, "production code reads this field, but only tests or nothing set it")
				}
			}
		}
	}
}

// calleeOf resolves a static call; interface and func-value calls return nil or an interface method.
func calleeOf(info *types.Info, c *ast.CallExpr) *types.Func {
	switch fn := ast.Unparen(c.Fun).(type) {
	case *ast.Ident:
		f, _ := info.Uses[fn].(*types.Func)
		return f
	case *ast.SelectorExpr:
		f, _ := info.Uses[fn.Sel].(*types.Func)
		return f
	}
	return nil
}

var errorType = types.Universe.Lookup("error").Type()

func returnsError(f *types.Func) bool {
	sig, ok := f.Type().(*types.Signature)
	return ok && sig.Results().Len() > 0 && types.Identical(sig.Results().At(sig.Results().Len()-1).Type(), errorType)
}

// changesState says that a standard library call writes a file or a database.
func changesState(f *types.Func) bool {
	if f.Pkg() == nil {
		return false
	}
	switch f.Pkg().Path() {
	case "os":
		switch f.Name() {
		case "WriteFile", "Rename", "Create", "OpenFile", "Link", "Symlink", "Truncate":
			return true
		}
	case "database/sql":
		return strings.HasPrefix(f.Name(), "Exec") || f.Name() == "Commit"
	}
	return false
}

// stateWriters finds every module function that writes a file or a database, directly or through a call.
func (s *classScan) stateWriters() map[*types.Func]bool {
	callers := map[*types.Func][]*types.Func{}
	writers := map[*types.Func]bool{}
	var queue []*types.Func
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			self, ok := pi.info.Defs[fd.Name].(*types.Func)
			if !ok {
				continue
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				c, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				callee := calleeOf(pi.info, c)
				if callee == nil {
					return true
				}
				if s.inModule(callee) {
					callers[callee.Origin()] = append(callers[callee.Origin()], self)
				} else if changesState(callee) && !writers[self] {
					writers[self] = true
					queue = append(queue, self)
				}
				return true
			})
		}
	})
	for len(queue) > 0 {
		f := queue[0]
		queue = queue[1:]
		for _, up := range callers[f] {
			if !writers[up] {
				writers[up] = true
				queue = append(queue, up)
			}
		}
	}
	return writers
}

// scanLostErrors is D2. An error is lost when it is assigned to _, when the call is a bare statement, or when
// the only use of the error variable is "err == nil" on an if without else.
func (s *classScan) scanLostErrors() {
	writers := s.stateWriters()
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			where := pi.pkg.Name() + "." + funcLabel(fd)
			target := func(e ast.Expr) *types.Func {
				c, ok := e.(*ast.CallExpr)
				if !ok {
					return nil
				}
				callee := calleeOf(pi.info, c)
				if callee == nil || !s.inModule(callee) || !returnsError(callee) || !writers[callee.Origin()] {
					return nil
				}
				return callee
			}
			uses, okOnly := errorUses(pi.info, fd.Body)
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch v := n.(type) {
				case *ast.ExprStmt:
					if callee := target(v.X); callee != nil {
						s.checked["D2"]++
						s.add("D2", where+" -> "+callee.Name(), v.Pos(), "the call changes stored state and its error is not read")
					}
				case *ast.AssignStmt:
					if len(v.Rhs) != 1 {
						return true
					}
					callee := target(v.Rhs[0])
					if callee == nil {
						return true
					}
					s.checked["D2"]++
					id, ok := v.Lhs[len(v.Lhs)-1].(*ast.Ident)
					if !ok {
						return true
					}
					if id.Name == "_" {
						s.add("D2", where+" -> "+callee.Name(), v.Pos(), "the call changes stored state and its error goes to _")
						return true
					}
					if obj := pi.info.Defs[id]; obj != nil && uses[obj] > 0 && uses[obj] == okOnly[obj] {
						s.add("D2", where+" -> "+callee.Name(), v.Pos(), "the call changes stored state and nothing happens when it fails")
					}
				}
				return true
			})
		}
	})
}

// errorUses counts all reads of each variable, and the reads that are only "x == nil" on an if without else.
func errorUses(info *types.Info, body ast.Node) (all, okOnly map[types.Object]int) {
	all, okOnly = map[types.Object]int{}, map[types.Object]int{}
	ast.Inspect(body, func(n ast.Node) bool {
		switch v := n.(type) {
		case *ast.Ident:
			if o := info.Uses[v]; o != nil {
				all[o]++
			}
		case *ast.IfStmt:
			if v.Else != nil {
				return true
			}
			for _, id := range nilEqual(v.Cond) {
				if o := info.Uses[id]; o != nil {
					okOnly[o]++
				}
			}
		}
		return true
	})
	return all, okOnly
}

// nilEqual lists the variables that a condition compares with "== nil" under &&.
func nilEqual(e ast.Expr) []*ast.Ident {
	b, ok := ast.Unparen(e).(*ast.BinaryExpr)
	if !ok {
		return nil
	}
	if b.Op == token.LAND {
		return append(nilEqual(b.X), nilEqual(b.Y)...)
	}
	x, okX := b.X.(*ast.Ident)
	y, okY := b.Y.(*ast.Ident)
	if b.Op == token.EQL && okX && okY && y.Name == "nil" {
		return []*ast.Ident{x}
	}
	return nil
}

func funcLabel(fd *ast.FuncDecl) string {
	if fd.Recv == nil || len(fd.Recv.List) == 0 {
		return fd.Name.Name
	}
	t := fd.Recv.List[0].Type
	if st, ok := t.(*ast.StarExpr); ok {
		t = st.X
	}
	if ix, ok := t.(*ast.IndexExpr); ok {
		t = ix.X
	}
	if id, ok := t.(*ast.Ident); ok {
		return id.Name + "." + fd.Name.Name
	}
	return fd.Name.Name
}

// scanEntryParity is D3. An entry is a function that builds the struct with a keyed literal. A field that at
// least two entries set, and that can change the outcome silently when it is absent (a pointer, slice, map, or
// interface), must be set by every entry.
func (s *classScan) scanEntryParity() {
	type entry struct {
		fn  string
		pos token.Pos
		set map[string]bool
	}
	entries := map[*types.Named][]entry{}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			built := map[*types.Named]*entry{}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				lit, ok := n.(*ast.CompositeLit)
				if !ok || len(lit.Elts) == 0 {
					return true
				}
				named, st := structOf(pi.info.Types[lit].Type)
				if st == nil || !s.inModule(named.Obj()) || !isInputStruct(named) {
					return true
				}
				e := built[named]
				if e == nil {
					e = &entry{fn: pi.pkg.Name() + "." + funcLabel(fd), pos: lit.Pos(), set: map[string]bool{}}
					built[named] = e
				}
				for _, el := range lit.Elts {
					if kv, ok := el.(*ast.KeyValueExpr); ok {
						if id, ok := kv.Key.(*ast.Ident); ok {
							e.set[id.Name] = true
						}
					}
				}
				return true
			})
			if len(built) == 0 {
				continue
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				as, ok := n.(*ast.AssignStmt)
				if !ok {
					return true
				}
				for _, l := range as.Lhs {
					if sel := baseSelector(l); sel != nil {
						if named, _ := structOf(pi.info.Types[sel.X].Type); named != nil && built[named] != nil {
							built[named].set[sel.Sel.Name] = true
						}
					}
				}
				return true
			})
			for named, e := range built {
				entries[named] = append(entries[named], *e)
			}
		}
	})
	for named, es := range entries {
		if len(es) < 3 {
			continue
		}
		_, st := structOf(named)
		for i := range st.NumFields() {
			fv := st.Field(i)
			switch fv.Type().Underlying().(type) {
			case *types.Pointer, *types.Slice, *types.Map, *types.Interface:
			default:
				continue
			}
			s.checked["D3"]++
			var missing []entry
			for _, e := range es {
				if !e.set[fv.Name()] {
					missing = append(missing, e)
				}
			}
			if len(es)-len(missing) < 2 || len(missing) == 0 {
				continue
			}
			for _, e := range missing {
				s.add("D3", typeLabel(named)+"."+fv.Name()+" @ "+e.fn, e.pos,
					fmt.Sprintf("%d of %d production entries set this field and this one does not", len(es)-len(missing), len(es)))
			}
		}
	}
}

// isInputStruct keeps D3 to structs that carry settings into a run. Results and records are often partial.
func isInputStruct(n *types.Named) bool {
	for _, suffix := range []string{"Config", "Options", "Opts", "Request", "Params", "Args"} {
		if strings.HasSuffix(n.Obj().Name(), suffix) {
			return true
		}
	}
	return false
}
