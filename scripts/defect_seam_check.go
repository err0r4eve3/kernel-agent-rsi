package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"io/fs"
	"path/filepath"
	"strings"
)

// seamPrefix starts a comment on a struct field that only tests set, for example a fake clock. A reason must follow it.
// The field stays a D1 violation when no test sets it, because then nothing does.
const seamPrefix = "test seam: "

// testSeams returns the fields that a seam comment covers and a test sets.
func (s *classScan) testSeams() map[*types.Var]bool {
	set := testWrites(s.rt.root)
	seams := map[*types.Var]bool{}
	s.eachFile(func(pi *pkgInfo, f *ast.File) {
		ast.Inspect(f, func(n ast.Node) bool {
			ts, ok := n.(*ast.TypeSpec)
			if !ok {
				return true
			}
			st, ok := ts.Type.(*ast.StructType)
			if !ok {
				return true
			}
			for _, fd := range st.Fields.List {
				if !hasSeamReason(fd.Doc) && !hasSeamReason(fd.Comment) {
					continue
				}
				for _, id := range fd.Names {
					if v, ok := pi.info.Defs[id].(*types.Var); ok && (set[ts.Name.Name+"."+id.Name] || set["."+id.Name]) {
						seams[v] = true
					}
				}
			}
			return true
		})
	})
	return seams
}

func hasSeamReason(g *ast.CommentGroup) bool {
	if g == nil {
		return false
	}
	for _, c := range g.List {
		text := strings.TrimSpace(strings.TrimPrefix(c.Text, "//"))
		if reason, ok := strings.CutPrefix(text, seamPrefix); ok && strings.TrimSpace(reason) != "" {
			return true
		}
	}
	return false
}

// testWrites reads the test files without types. It returns "Type.Field" for each key of a struct literal and
// ".Field" for each assignment to a field.
func testWrites(root string) map[string]bool {
	set := map[string]bool{}
	eachTestFile(root, token.NewFileSet(), func(f *ast.File) {
		ast.Inspect(f, func(n ast.Node) bool {
			switch v := n.(type) {
			case *ast.CompositeLit:
				name := lastName(v.Type)
				for _, el := range v.Elts {
					if kv, ok := el.(*ast.KeyValueExpr); ok {
						if id, ok := kv.Key.(*ast.Ident); ok && name != "" {
							set[name+"."+id.Name] = true
						}
					}
				}
			case *ast.AssignStmt:
				for _, l := range v.Lhs {
					if sel, ok := l.(*ast.SelectorExpr); ok {
						set["."+sel.Sel.Name] = true
					}
				}
			}
			return true
		})
	})
	return set
}

// eachTestFile parses the test files. It leaves out a file that does not parse, because the compiler reports it.
func eachTestFile(root string, fset *token.FileSet, visit func(f *ast.File)) {
	for _, top := range []string{"internal", "cmd"} {
		_ = filepath.WalkDir(filepath.Join(root, top), func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, "_test.go") {
				return nil
			}
			if f, perr := parser.ParseFile(fset, path, nil, parser.SkipObjectResolution); perr == nil {
				visit(f)
			}
			return nil
		})
	}
}
