// Defect-class gates. Each check states a property of a whole class of defects that code review found more
// than once, so it must not list the functions, fields, or files of a known bug:
//   - D1: a struct field that production code reads has a production writer, or it is a marked test seam that a test sets
//   - D2: the error of a call that changes stored state reaches a handler, a log, or the caller
//   - D3: a struct that several production entries build gets the same optional inputs from each of them
//   - D4: an input struct with an exported New<Type> constructor is built only through that constructor
//   - D5: a decision about an outcome that has several names lists all of them or normalizes the name first
//   - D6: two functions do not list almost the same names, because then one rule has two copies
//   - D7: text that is cut to a size limit is cut between two characters
//   - D8: a loop that reads to the end asks whether an error ended it
//   - D9: a result that this module's code returns with an error is not used after the error goes to _
//   - D10: a decision that names some verdicts of an outcome names all of them, or asks for the outcome
//   - D11: every verdict and error stage that a producer writes is in the vocabulary, and a constant in a field with
//     a closed set of values is in the set
//   - D12: only package proc opens a file for append and writes to it, or encodes a JSON document for a file
//   - D13: two functions run the same long sequence of steps
//   - D14: a parameter that the function ignores, or that every caller sets to one value, is not there
//   - D15: a shell gate reports a tool that could not run
//   - D16: a test opens a lock when the tested code waits for it, and not a fixed time after its own start
//
// docs/defect-classes.json records the classes, their occurrences, and the known violations.
package main

import (
	"cmp"
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"maps"
	"path/filepath"
	"regexp"
	"slices"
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
	waived  map[string]bool // "check file:line" of the statements that a waiver comment covers
}

// waiverPrefix starts a comment, on the line of the statement or the line above, that accepts one lost error.
// A reason must follow it.
const waiverPrefix = "// best-effort: "

func (s *classScan) collectWaivers() {
	s.eachFile(func(_ *pkgInfo, f *ast.File) {
		code := map[int]bool{} // lines on which a statement starts
		ast.Inspect(f, func(n ast.Node) bool {
			if st, ok := n.(ast.Stmt); ok {
				code[s.rt.fset.Position(st.Pos()).Line] = true
			}
			return true
		})
		for _, g := range f.Comments {
			for _, c := range g.List {
				checks := []string{"D2", "D9"}
				reason, ok := strings.CutPrefix(c.Text, waiverPrefix)
				if !ok {
					checks = []string{"D7"}
					reason, ok = strings.CutPrefix(c.Text, byteCutWaiver)
				}
				if ok && strings.TrimSpace(reason) != "" {
					at := s.rt.fset.Position(c.Pos())
					line := at.Line
					if !code[line] {
						line++ // the comment is on its own line
					}
					for _, check := range checks {
						s.waived[fmt.Sprintf("%s %s:%d", check, at.Filename, line)] = true
					}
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
	if at := s.rt.fset.Position(p); s.waived[fmt.Sprintf("%s %s:%d", check, at.Filename, at.Line)] {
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
	s.scanCanonicalBuilders()
	s.scanHalfVocabulary()
	s.scanTwinLists()
	s.scanTextCuts()
	s.scanUnreadErrors()
	s.scanReadEnds()
	s.scanHalfOutcome()
	s.scanUnknownNames()
	s.scanClosedSets()
	s.scanOwnLogWriters()
	s.scanOwnDocumentWriters()
	s.scanTwinCode()
	s.scanPassThrough()
	s.scanIdleParams()
	s.scanDroppedStatus()
	s.scanTimedReleases()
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

var decodeRe = regexp.MustCompile(`^(?:Unmarshal|Decode|Read)`)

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
			case *ast.CallExpr:
				if id, ok := v.Fun.(*ast.Ident); ok && id.Name == "copy" && len(v.Args) == 2 {
					mark(v.Args[0])
				}
				if callee := calleeOf(pi.info, v); callee != nil && callee.Pkg() != nil && strings.HasPrefix(callee.Pkg().Path(), "encoding/") && decodeRe.MatchString(callee.Name()) {
					for _, a := range v.Args { // a decoder fills the fields of its target
						if _, isPtr := pi.info.Types[a].Type.(*types.Pointer); !isPtr {
							continue
						}
						if _, st := structOf(pi.info.Types[a].Type); st != nil {
							for i := range st.NumFields() {
								writes[st.Field(i)] = true
							}
						}
					}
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
	seams := s.testSeams()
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
				if !writes[fv] && !seams[fv] {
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

// commandResult gives the position of the result of f that tells whether an external command succeeded, or -1.
// A command that exits non-zero gives a nil error when the result has an ExitCode field, so the field counts there.
func commandResult(f *types.Func) int {
	sig, ok := f.Type().(*types.Signature)
	if !ok {
		return -1
	}
	if f.Pkg() != nil && f.Pkg().Path() == "os/exec" && returnsError(f) {
		switch f.Name() {
		case "Run", "Output", "CombinedOutput":
			return sig.Results().Len() - 1
		}
	}
	for i := range sig.Results().Len() {
		t := sig.Results().At(i).Type()
		if p, ok := t.(*types.Pointer); ok {
			t = p.Elem()
		}
		if st, ok := t.Underlying().(*types.Struct); ok && returnsError(f) {
			fields := map[string]bool{}
			for j := range st.NumFields() {
				fields[st.Field(j).Name()] = true
			}
			if fields["ExitCode"] && fields["Stderr"] { // a stored job record has an exit code but no output
				return i
			}
		}
	}
	return -1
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

// scanLostErrors is D2. An error is lost when:
//   - it is assigned to _, or the call is a bare, defer, or go statement
//   - the only test of it is "err == nil", on an if that has no else and does not leave the block
//   - "err != nil" returns a nil error and does not read err
//   - the same happens to the error of json.Unmarshal, so damaged stored data looks like no data
//   - an external command runs and the result with its exit code is thrown away
//
// It does not see calls through an interface, and errors that are read but then ignored.
func (s *classScan) scanLostErrors() {
	writers := s.stateWriters()
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			where := pi.pkg.Name() + ".var"
			var body ast.Node = d
			if fd, ok := d.(*ast.FuncDecl); ok {
				if fd.Body == nil {
					continue
				}
				where, body = pi.pkg.Name()+"."+funcLabel(fd), fd.Body
			}
			s.lostErrorsIn(pi, writers, where, body)
		}
	})
}

func (s *classScan) lostErrorsIn(pi *pkgInfo, writers map[*types.Func]bool, where string, body ast.Node) {
	target := func(e ast.Expr) *types.Func {
		c, ok := e.(*ast.CallExpr)
		if !ok {
			return nil
		}
		callee := calleeOf(pi.info, c)
		if callee == nil || !returnsError(callee) || !writers[callee.Origin()] && !changesState(callee) {
			return nil
		}
		return callee
	}
	uses, okOnly := errorUses(pi.info, body)
	bare := func(e ast.Expr, at token.Pos) {
		if callee := target(e); callee != nil {
			s.checked["D2"]++
			s.add("D2", where+" -> "+callee.Name(), at, "the call changes stored state and its error is not read")
		}
	}
	command := func(e ast.Expr, lhs []ast.Expr, at token.Pos) {
		c, ok := e.(*ast.CallExpr)
		if !ok {
			return
		}
		callee := calleeOf(pi.info, c)
		if callee == nil {
			return
		}
		i := commandResult(callee)
		if i < 0 {
			return
		}
		s.checked["D2"]++
		if i < len(lhs) {
			if id, ok := lhs[i].(*ast.Ident); !ok || id.Name != "_" {
				return
			}
		}
		s.add("D2", where+" -> "+callee.Name(), at, "the external command can fail and its exit status is not read")
	}
	ast.Inspect(body, func(n ast.Node) bool {
		switch v := n.(type) {
		case *ast.ExprStmt:
			command(v.X, nil, v.Pos())
		case *ast.DeferStmt:
			command(v.Call, nil, v.Pos())
		case *ast.GoStmt:
			command(v.Call, nil, v.Pos())
		case *ast.AssignStmt:
			if len(v.Rhs) == 1 {
				command(v.Rhs[0], v.Lhs, v.Pos())
			}
		}
		return true
	})
	ast.Inspect(body, func(n ast.Node) bool {
		switch v := n.(type) {
		case *ast.ExprStmt:
			bare(v.X, v.Pos())
		case *ast.DeferStmt:
			bare(v.Call, v.Pos())
		case *ast.GoStmt:
			bare(v.Call, v.Pos())
		case *ast.IfStmt:
			// if err = f(); err == nil {...} reuses a variable, so the counts below do not apply.
			as, ok := v.Init.(*ast.AssignStmt)
			if !ok || len(as.Rhs) != 1 {
				return true
			}
			callee := target(as.Rhs[0])
			if c, ok := as.Rhs[0].(*ast.CallExpr); ok && callee == nil {
				if f := calleeOf(pi.info, c); f != nil && f.FullName() == "encoding/json.Unmarshal" {
					s.checked["D2"]++
					if id, ok := as.Lhs[0].(*ast.Ident); ok && hidesFailure(pi.info, v, cmp.Or(pi.info.Defs[id], pi.info.Uses[id])) {
						s.add("D2", where+" -> "+f.Name(), as.Pos(), "damaged data returns a nil error, so it looks like missing data")
					}
				}
			}
			id, isIdent := as.Lhs[len(as.Lhs)-1].(*ast.Ident)
			if callee == nil || !isIdent {
				return true
			}
			obj := pi.info.Uses[id]
			if obj == nil {
				obj = pi.info.Defs[id]
			} else if okBranchOnly(pi.info, v, obj) && !readAfter(pi.info, body, v.End(), obj) {
				s.add("D2", where+" -> "+callee.Name(), as.Pos(), "the call changes stored state and nothing happens when it fails")
			}
			if hidesFailure(pi.info, v, obj) {
				s.add("D2", where+" -> "+callee.Name(), as.Pos(), "the call changes stored state and its failure returns a nil error")
			}
		case *ast.AssignStmt:
			if len(v.Rhs) != 1 {
				for i, r := range v.Rhs {
					if id, ok := v.Lhs[i].(*ast.Ident); ok && id.Name == "_" {
						bare(r, v.Pos())
					}
				}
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

// scanUnreadErrors is D9. A function of this module returns a value and an error, and the caller keeps the value
// and sends the error to _. A failure then looks like an empty or default value. D2 covers calls that change state.
func (s *classScan) scanUnreadErrors() {
	writers := s.stateWriters()
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			where := pi.pkg.Name() + ".var"
			if fd, ok := d.(*ast.FuncDecl); ok {
				where = pi.pkg.Name() + "." + funcLabel(fd)
			}
			visit := func(lhs []ast.Expr, rhs []ast.Expr, at token.Pos) {
				if len(rhs) != 1 || len(lhs) < 2 {
					return
				}
				c, ok := rhs[0].(*ast.CallExpr)
				if !ok {
					return
				}
				callee := calleeOf(pi.info, c)
				if callee == nil || !s.inModule(callee) || !returnsError(callee) || writers[callee.Origin()] {
					return
				}
				s.checked["D9"]++
				blank := func(e ast.Expr) bool {
					id, ok := e.(*ast.Ident)
					return ok && id.Name == "_"
				}
				if !blank(lhs[len(lhs)-1]) {
					return
				}
				for _, e := range lhs[:len(lhs)-1] {
					if !blank(e) {
						s.add("D9", where+" -> "+callee.Name(), at, "the result is used and its error goes to _")
						return
					}
				}
			}
			ast.Inspect(d, func(n ast.Node) bool {
				switch v := n.(type) {
				case *ast.AssignStmt:
					visit(v.Lhs, v.Rhs, v.Pos())
				case *ast.ValueSpec:
					lhs := make([]ast.Expr, len(v.Names))
					for i, id := range v.Names {
						lhs[i] = id
					}
					visit(lhs, v.Values, v.Pos())
				}
				return true
			})
		}
	})
}

// okBranchOnly says that the if handles only the success of obj, and that the code after it also runs then.
func okBranchOnly(info *types.Info, v *ast.IfStmt, obj types.Object) bool {
	if v.Else != nil || leavesBlock(v.Body) {
		return false
	}
	for _, id := range nilEqual(v.Cond) {
		if info.Uses[id] == obj {
			return true
		}
	}
	return false
}

// leavesBlock says that the code after the if runs only on failure, so it is the failure path.
func leavesBlock(b *ast.BlockStmt) bool {
	if len(b.List) == 0 {
		return false
	}
	switch b.List[len(b.List)-1].(type) {
	case *ast.ReturnStmt, *ast.BranchStmt:
		return true
	}
	return false
}

// readAfter says that obj is read after pos before it is assigned again.
func readAfter(info *types.Info, body ast.Node, pos token.Pos, obj types.Object) bool {
	first, written := token.Pos(0), token.Pos(0)
	ast.Inspect(body, func(n ast.Node) bool {
		switch v := n.(type) {
		case *ast.AssignStmt:
			for _, l := range v.Lhs {
				if id, ok := l.(*ast.Ident); ok && info.Uses[id] == obj && id.Pos() > pos && (written == 0 || id.Pos() < written) {
					written = id.Pos()
				}
			}
		case *ast.Ident:
			if info.Uses[v] == obj && v.Pos() > pos && (first == 0 || v.Pos() < first) {
				first = v.Pos()
			}
		}
		return true
	})
	return first != 0 && first != written
}

// hidesFailure matches "if err != nil { return nil }": the body has one statement, it returns a nil error,
// and it does not read err.
func hidesFailure(info *types.Info, v *ast.IfStmt, obj types.Object) bool {
	b, ok := v.Cond.(*ast.BinaryExpr)
	if !ok || b.Op != token.NEQ || len(v.Body.List) != 1 {
		return false
	}
	if id, ok := b.X.(*ast.Ident); !ok || info.Uses[id] != obj {
		return false
	}
	ret, ok := v.Body.List[0].(*ast.ReturnStmt)
	if !ok || len(ret.Results) == 0 {
		return false
	}
	last, ok := ret.Results[len(ret.Results)-1].(*ast.Ident)
	if !ok || last.Name != "nil" {
		return false
	}
	reads := false
	ast.Inspect(ret, func(n ast.Node) bool {
		if id, ok := n.(*ast.Ident); ok && info.Uses[id] == obj {
			reads = true
		}
		return true
	})
	return !reads
}

// errorUses counts all reads of each variable, and the reads that handle only success (see okBranchOnly).
func errorUses(info *types.Info, body ast.Node) (all, okOnly map[types.Object]int) {
	all, okOnly = map[types.Object]int{}, map[types.Object]int{}
	ast.Inspect(body, func(n ast.Node) bool {
		switch v := n.(type) {
		case *ast.Ident:
			if o := info.Uses[v]; o != nil {
				all[o]++
			}
		case *ast.IfStmt:
			for _, id := range nilEqual(v.Cond) {
				if o := info.Uses[id]; o != nil && okBranchOnly(info, v, o) {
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
	if r := recvTypeName(fd.Recv.List[0].Type); r != "" && r != "recv" {
		return r + "." + fd.Name.Name
	}
	return fd.Name.Name
}

// scanEntryParity is D3. An entry is a struct value that a function builds: a literal, or a variable that
// starts empty or comes from a function of this module and gets fields. A field that at least two entries set, and
// that changes the outcome silently when it is absent (a pointer, slice, map, interface, func, or a string named
// *ID that ties the run to its records), must be set by every entry. An entry that starts from a function has the
// fields that the function sets, and that function is not an entry itself. An entry whose address goes to a call is left out, because the callee can set the
// rest. Structs with fewer than three entries are left out.
func (s *classScan) scanEntryParity() {
	type entry struct {
		fn   string
		self *types.Func
		pos  token.Pos
		set  map[string]bool
		from *types.Func // the function whose result the entry starts from
	}
	entries := map[*types.Named][]*entry{}
	built := map[*types.Func][]*entry{} // every entry of a function, for the callers that start from its result
	builder := map[*types.Func]bool{}   // functions whose result other entries complete
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			byVar, byLit := map[types.Object]*entry{}, map[*ast.CompositeLit]*entry{}
			typeOf, shared := map[*entry]*types.Named{}, map[*entry]bool{}
			self, _ := pi.info.Defs[fd.Name].(*types.Func)
			var order []*entry
			start := func(t types.Type, at token.Pos) *entry {
				if _, isPtr := t.(*types.Pointer); isPtr {
					return nil
				}
				named, st := structOf(t)
				if st == nil || !s.inModule(named.Obj()) || !isInputStruct(named) {
					return nil
				}
				e := &entry{fn: pi.pkg.Name() + "." + funcLabel(fd), self: self, pos: at, set: map[string]bool{}}
				typeOf[e] = named
				order = append(order, e)
				return e
			}
			literal := func(x ast.Expr) *entry {
				if u, ok := x.(*ast.UnaryExpr); ok && u.Op == token.AND {
					x = u.X
				}
				lit, _ := x.(*ast.CompositeLit)
				if lit == nil {
					return nil
				}
				if e := byLit[lit]; e != nil {
					return e
				}
				e := start(pi.info.Types[lit].Type, lit.Pos())
				if e == nil {
					return nil
				}
				byLit[lit] = e
				_, st := structOf(typeOf[e])
				for i, el := range lit.Elts {
					if kv, ok := el.(*ast.KeyValueExpr); ok {
						if id, ok := kv.Key.(*ast.Ident); ok {
							e.set[id.Name] = true
						}
					} else if i < st.NumFields() {
						e.set[st.Field(i).Name()] = true
					}
				}
				return e
			}
			// result starts an entry from "x := f(...)" when f is a function of this module that builds the struct.
			result := func(x ast.Expr) *entry {
				call, ok := x.(*ast.CallExpr)
				if !ok {
					return nil
				}
				var id *ast.Ident
				switch f := ast.Unparen(call.Fun).(type) {
				case *ast.Ident:
					id = f
				case *ast.SelectorExpr:
					id = f.Sel
				default:
					return nil
				}
				fn, _ := pi.info.Uses[id].(*types.Func)
				if fn == nil || !s.inModule(fn) {
					return nil
				}
				e := start(pi.info.Types[x].Type, x.Pos())
				if e != nil {
					e.from = fn
					builder[fn] = true
				}
				return e
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch v := n.(type) {
				case *ast.CompositeLit:
					literal(v)
				case *ast.ValueSpec:
					for i, id := range v.Names {
						if o := pi.info.Defs[id]; o != nil && len(v.Values) == 0 {
							if e := start(o.Type(), id.Pos()); e != nil {
								byVar[o] = e
							}
						} else if o != nil && i < len(v.Values) {
							byVar[o] = literal(v.Values[i])
						}
					}
				case *ast.AssignStmt:
					for i, l := range v.Lhs {
						if id, ok := l.(*ast.Ident); ok && len(v.Lhs) == len(v.Rhs) {
							o := pi.info.Defs[id]
							if o == nil {
								o = pi.info.Uses[id]
							}
							if e := literal(v.Rhs[i]); e != nil && o != nil {
								byVar[o] = e
							} else if o != nil {
								if e := result(v.Rhs[i]); e != nil {
									byVar[o] = e
								}
							}
						}
						if sel := baseSelector(l); sel != nil {
							if id, ok := sel.X.(*ast.Ident); ok {
								if e := byVar[pi.info.Uses[id]]; e != nil {
									e.set[sel.Sel.Name] = true
								}
							}
						}
					}
				case *ast.CallExpr:
					for _, arg := range v.Args {
						a := arg
						if u, ok := a.(*ast.UnaryExpr); ok && u.Op == token.AND {
							a = u.X
						}
						id, ok := a.(*ast.Ident)
						if !ok {
							continue
						}
						if e := byVar[pi.info.Uses[id]]; e != nil {
							_, isPtr := pi.info.Uses[id].Type().(*types.Pointer)
							shared[e] = shared[e] || isPtr || a != arg
						}
					}
				}
				return true
			})
			built[self] = append(built[self], order...)
			for _, e := range order {
				if len(e.set) > 0 && !shared[e] {
					entries[typeOf[e]] = append(entries[typeOf[e]], e)
				}
			}
		}
	})
	// inherit adds what the source function sets. It reports false when no builder is known.
	var inherit func(e *entry, seen map[*types.Func]bool) bool
	inherit = func(e *entry, seen map[*types.Func]bool) bool {
		if e.from == nil {
			return true
		}
		if seen[e.from] || len(built[e.from]) == 0 {
			return false
		}
		seen[e.from] = true
		for _, src := range built[e.from] {
			if !inherit(src, seen) {
				return false
			}
			maps.Copy(e.set, src.set)
		}
		e.from = nil
		return true
	}
	for named, es := range entries {
		es = slices.DeleteFunc(es, func(e *entry) bool {
			return builder[e.self] || !inherit(e, map[*types.Func]bool{})
		})
		if len(es) < 3 {
			continue
		}
		_, st := structOf(named)
		for i := range st.NumFields() {
			fv := st.Field(i)
			switch fv.Type().Underlying().(type) {
			case *types.Pointer, *types.Slice, *types.Map, *types.Interface, *types.Signature:
			case *types.Basic:
				if fv.Type().Underlying().(*types.Basic).Kind() != types.String || !strings.HasSuffix(fv.Name(), "ID") {
					continue
				}
			default:
				continue
			}
			s.checked["D3"]++
			var missing []*entry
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

// scanCanonicalBuilders is D4. When a module exports New<TypeName>(...) returning an input struct T (or *T),
// callers outside T's defining package must construct T via that canonical builder rather than a composite
// literal or zero-value var declaration, preventing shared defaults and filters from being bypassed.
func (s *classScan) scanCanonicalBuilders() {
	ctors := map[*types.Named]*types.Func{}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Recv != nil || fd.Body == nil || !fd.Name.IsExported() || !strings.HasPrefix(fd.Name.Name, "New") {
				continue
			}
			fn, ok := pi.info.Defs[fd.Name].(*types.Func)
			if !ok {
				continue
			}
			sig, ok := fn.Type().(*types.Signature)
			if !ok || sig.Results().Len() == 0 {
				continue
			}
			named, st := structOf(sig.Results().At(0).Type())
			if st == nil || !s.inModule(named.Obj()) || !isInputStruct(named) {
				continue
			}
			if fd.Name.Name == "New"+named.Obj().Name() {
				ctors[named] = fn
			}
		}
	})
	if len(ctors) == 0 {
		return
	}
	checkBuild := func(pi *pkgInfo, self *types.Func, where string, t types.Type, pos token.Pos) {
		if _, isPtr := t.(*types.Pointer); isPtr {
			return
		}
		named, st := structOf(t)
		if st == nil {
			return
		}
		ctor, ok := ctors[named]
		if !ok {
			return
		}
		s.checked["D4"]++
		if self == ctor || pi.pkg == named.Obj().Pkg() {
			return
		}
		ctorRef := ctor.Name()
		if ctor.Pkg() != nil {
			ctorRef = ctor.Pkg().Name() + "." + ctor.Name()
		}
		s.add("D4", typeLabel(named)+" @ "+where, pos,
			fmt.Sprintf("build %s via %s so shared defaults and filters cannot be bypassed", typeLabel(named), ctorRef))
	}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		for _, d := range f.Decls {
			var self *types.Func
			where := pi.pkg.Name()
			if fd, ok := d.(*ast.FuncDecl); ok {
				self, _ = pi.info.Defs[fd.Name].(*types.Func)
				where += "." + funcLabel(fd)
			}
			ast.Inspect(d, func(n ast.Node) bool {
				switch v := n.(type) {
				case *ast.CompositeLit:
					checkBuild(pi, self, where, pi.info.Types[v].Type, v.Pos())
				case *ast.CallExpr:
					if id, ok := v.Fun.(*ast.Ident); ok && id.Name == "new" && len(v.Args) == 1 && pi.info.Types[v.Args[0]].IsType() {
						checkBuild(pi, self, where, pi.info.Types[v.Args[0]].Type, v.Pos())
					}
				case *ast.ValueSpec:
					if len(v.Values) != 0 {
						return true
					}
					for _, id := range v.Names {
						if o := pi.info.Defs[id]; o != nil {
							checkBuild(pi, self, where, o.Type(), id.Pos())
						}
					}
				}
				return true
			})
		}
	})
}
