// Command ast_boundary_check enforces SQLite table read/write closure (C8),
// zero orphan exported functions/methods across internal/* (C9), and focused
// MCP <hint> tool reachability (C10) using Go's standard go/parser and go/ast
// packages (zero CGO, zero Python).
package main

import (
	"flag"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

var stdInterfaceMethods = map[string]bool{
	"Error":         true,
	"Unwrap":        true,
	"Is":            true,
	"As":            true,
	"String":        true,
	"GoString":      true,
	"Format":        true,
	"Read":          true,
	"Write":         true,
	"Close":         true,
	"Seek":          true,
	"ReadFrom":      true,
	"WriteTo":       true,
	"ServeHTTP":     true,
	"RoundTrip":     true,
	"Len":           true,
	"Less":          true,
	"Swap":          true,
	"MarshalJSON":   true,
	"UnmarshalJSON": true,
	"MarshalText":   true,
	"UnmarshalText": true,
	"Scan":          true,
	"Value":         true,
	"Set":           true,
	"Reset":         true,
}

type exportedFunc struct {
	pkgDir   string
	relFile  string
	line     int
	recvType string
	name     string
	selfRefs int
}

func main() {
	var root string
	var checkTables bool
	var checkExports bool
	var checkHints bool
	flag.StringVar(&root, "root", ".", "repository root directory")
	flag.BoolVar(&checkTables, "tables", true, "run C8 SQLite table read/write closure check")
	flag.BoolVar(&checkExports, "exports", true, "run C9 zero-orphan-exports check")
	flag.BoolVar(&checkHints, "hints", true, "run C10 focused MCP <hint> tool reachability check")
	flag.Parse()

	absRoot, err := filepath.Abs(root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "FAIL [ast-check] resolve root: %v\n", err)
		os.Exit(1)
	}

	fails := 0
	if checkTables {
		fails += runTableClosureCheck(absRoot)
	}
	if checkExports {
		fails += runOrphanExportCheck(absRoot)
	}
	if checkHints {
		fails += runHintToolReachabilityCheck(absRoot)
	}
	if fails > 0 {
		os.Exit(1)
	}
}

var createTableRe = regexp.MustCompile(`(?i)\bCREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\b`)

func runTableClosureCheck(root string) int {
	type tableOrigin struct {
		name string
		file string
	}
	var tables []tableOrigin
	seen := map[string]bool{}

	schemaSQL := filepath.Join(root, "internal", "store", "schema.sql")
	if raw, err := os.ReadFile(schemaSQL); err == nil {
		clean := stripSQLComments(string(raw))
		for _, m := range createTableRe.FindAllStringSubmatch(clean, -1) {
			tbl := m[1]
			if !seen[tbl] {
				seen[tbl] = true
				tables = append(tables, tableOrigin{name: tbl, file: "internal/store/schema.sql"})
			}
		}
	}

	fset := token.NewFileSet()
	datarsiSchema := filepath.Join(root, "internal", "datarsi", "schema.go")
	if f, err := parser.ParseFile(fset, datarsiSchema, nil, 0); err == nil {
		ast.Inspect(f, func(n ast.Node) bool {
			bl, ok := n.(*ast.BasicLit)
			if !ok || bl.Kind != token.STRING {
				return true
			}
			val, uerr := strconv.Unquote(bl.Value)
			if uerr != nil {
				return true
			}
			for _, m := range createTableRe.FindAllStringSubmatch(stripSQLComments(val), -1) {
				tbl := m[1]
				if !seen[tbl] {
					seen[tbl] = true
					tables = append(tables, tableOrigin{name: tbl, file: "internal/datarsi/schema.go"})
				}
			}
			return true
		})
	}

	if len(tables) == 0 {
		fmt.Println("PASS [C8 sqlite-table-rw-closure] (0 tables declared)")
		return 0
	}

	var sqlLiterals []string
	for _, sub := range []string{"internal", "cmd"} {
		base := filepath.Join(root, sub)
		if _, err := os.Stat(base); err != nil {
			continue
		}
		_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return nil
			}
			if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			af, perr := parser.ParseFile(fset, path, nil, 0)
			if perr != nil {
				return nil
			}
			ast.Inspect(af, func(n ast.Node) bool {
				bl, ok := n.(*ast.BasicLit)
				if !ok || bl.Kind != token.STRING {
					return true
				}
				if val, uerr := strconv.Unquote(bl.Value); uerr == nil {
					sqlLiterals = append(sqlLiterals, val)
				}
				return true
			})
			return nil
		})
	}

	bad := 0
	for _, t := range tables {
		qName := regexp.QuoteMeta(t.name)
		writeRe := regexp.MustCompile(`(?is)\b(?:INSERT\s+(?:OR\s+[A-Z]+\s+)?INTO|REPLACE\s+INTO|UPDATE(?:\s+OR\s+[A-Z]+)?|DELETE\s+FROM)\s+` + qName + `\b`)
		readRe := regexp.MustCompile(`(?is)\b(?:FROM|JOIN)\s+` + qName + `\b`)
		deleteStripRe := regexp.MustCompile(`(?is)\bDELETE\s+FROM\s+` + qName + `\b`)

		writers := 0
		readers := 0
		for _, lit := range sqlLiterals {
			clean := stripSQLComments(lit)
			noDDL := stripDDLStatements(clean)
			if writeRe.MatchString(noDDL) {
				writers++
			}
			noDelete := deleteStripRe.ReplaceAllString(noDDL, "")
			if readRe.MatchString(noDelete) {
				readers++
			}
		}
		if writers == 0 || readers == 0 {
			fmt.Printf("FAIL [C8 sqlite-table-rw-closure] table %s (%s) has writers=%d readers=%d; wire both production read+write queries in internal/store or delete dead DDL from %s\n",
				t.name, t.file, writers, readers, t.file)
			bad++
		}
	}
	if bad == 0 {
		fmt.Printf("PASS [C8 sqlite-table-rw-closure] (%d table(s) have non-test writers and readers)\n", len(tables))
	}
	return bad
}

func stripSQLComments(s string) string {
	lines := strings.Split(s, "\n")
	for i, l := range lines {
		if idx := strings.Index(l, "--"); idx >= 0 {
			lines[i] = l[:idx]
		}
	}
	return strings.Join(lines, "\n")
}

var ddlStmtRe = regexp.MustCompile(`(?is)\b(?:CREATE|DROP|ALTER)\s+(?:TEMP\s+|TEMPORARY\s+)?(?:UNIQUE\s+)?(?:VIRTUAL\s+)?(?:TABLE|INDEX|TRIGGER|VIEW)\b[^;]*`)

func stripDDLStatements(s string) string {
	return ddlStmtRe.ReplaceAllString(s, "")
}

func runOrphanExportCheck(root string) int {
	fset := token.NewFileSet()
	var funcs []*exportedFunc
	ifaceMethods := map[string]bool{}
	for k, v := range stdInterfaceMethods {
		ifaceMethods[k] = v
	}

	identRefs := map[string]int{}

	type parsedUnit struct {
		relFile string
		pkgDir  string
		file    *ast.File
	}
	var units []parsedUnit

	for _, sub := range []string{"internal", "cmd"} {
		base := filepath.Join(root, sub)
		if _, err := os.Stat(base); err != nil {
			continue
		}
		_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return nil
			}
			if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			af, perr := parser.ParseFile(fset, path, nil, 0)
			if perr != nil {
				return nil
			}
			rel, _ := filepath.Rel(root, path)
			rel = filepath.ToSlash(rel)
			units = append(units, parsedUnit{
				relFile: rel,
				pkgDir:  filepath.ToSlash(filepath.Dir(rel)),
				file:    af,
			})
			return nil
		})
	}

	declIdents := map[*ast.Ident]bool{}
	for _, u := range units {
		ast.Inspect(u.file, func(n ast.Node) bool {
			it, ok := n.(*ast.InterfaceType)
			if !ok || it.Methods == nil {
				return true
			}
			for _, field := range it.Methods.List {
				for _, name := range field.Names {
					if name != nil && ast.IsExported(name.Name) {
						ifaceMethods[name.Name] = true
						declIdents[name] = true
					}
				}
			}
			return true
		})

		for _, decl := range u.file.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Name == nil {
				continue
			}
			declIdents[fd.Name] = true
			if !strings.HasPrefix(u.pkgDir, "internal/") {
				continue
			}
			if !ast.IsExported(fd.Name.Name) {
				continue
			}
			recv := ""
			if fd.Recv != nil && len(fd.Recv.List) > 0 {
				recv = recvTypeName(fd.Recv.List[0].Type)
			}
			pos := fset.Position(fd.Pos())
			ef := &exportedFunc{
				pkgDir:   u.pkgDir,
				relFile:  u.relFile,
				line:     pos.Line,
				recvType: recv,
				name:     fd.Name.Name,
			}
			if fd.Body != nil {
				ast.Inspect(fd.Body, func(n ast.Node) bool {
					if id, ok := n.(*ast.Ident); ok && id.Name == fd.Name.Name {
						ef.selfRefs++
					}
					return true
				})
			}
			funcs = append(funcs, ef)
		}

		for _, decl := range u.file.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok {
				continue
			}
			for _, spec := range gd.Specs {
				switch s := spec.(type) {
				case *ast.TypeSpec:
					if s.Name != nil {
						declIdents[s.Name] = true
					}
					if st, ok := s.Type.(*ast.StructType); ok && st.Fields != nil {
						for _, f := range st.Fields.List {
							for _, fn := range f.Names {
								declIdents[fn] = true
							}
						}
					}
				case *ast.ValueSpec:
					for _, vn := range s.Names {
						declIdents[vn] = true
					}
				}
			}
		}
	}

	kvKeyIdents := map[*ast.Ident]bool{}
	for _, u := range units {
		ast.Inspect(u.file, func(n ast.Node) bool {
			if kv, ok := n.(*ast.KeyValueExpr); ok {
				if id, ok := kv.Key.(*ast.Ident); ok {
					kvKeyIdents[id] = true
				}
			}
			return true
		})
		if u.file.Name != nil {
			declIdents[u.file.Name] = true
		}
		for _, imp := range u.file.Imports {
			if imp.Name != nil {
				declIdents[imp.Name] = true
			}
		}
	}

	for _, u := range units {
		ast.Inspect(u.file, func(n ast.Node) bool {
			id, ok := n.(*ast.Ident)
			if !ok || !ast.IsExported(id.Name) {
				return true
			}
			if declIdents[id] || kvKeyIdents[id] {
				return true
			}
			identRefs[id.Name]++
			return true
		})
	}

	sort.Slice(funcs, func(i, j int) bool {
		if funcs[i].relFile != funcs[j].relFile {
			return funcs[i].relFile < funcs[j].relFile
		}
		return funcs[i].line < funcs[j].line
	})

	bad := 0
	checked := 0
	for _, fn := range funcs {
		if fn.recvType != "" && ifaceMethods[fn.name] {
			continue
		}
		checked++
		refs := identRefs[fn.name] - fn.selfRefs
		if refs <= 0 {
			qual := fn.name
			if fn.recvType != "" {
				qual = fn.recvType + "." + fn.name
			}
			fmt.Printf("FAIL [C9 zero-orphan-exports] %s:%d %s has 0 non-test production callers; wire it into cmd/ or internal/, unexport to lowercase if package-private, or delete dead code\n",
				fn.relFile, fn.line, qual)
			bad++
		}
	}
	if bad == 0 {
		fmt.Printf("PASS [C9 zero-orphan-exports] (%d exported func/method(s) verified)\n", checked)
	}
	return bad
}

var hintToolCallRe = regexp.MustCompile(`\b([a-z][a-z0-9_]*)\s*\(`)

func runHintToolReachabilityCheck(root string) int {
	mcpServer := filepath.Join(root, "internal", "mcp", "server.go")
	if _, err := os.Stat(mcpServer); err != nil {
		fmt.Println("PASS [C10 mcp-hint-tool-reachability] (no internal/mcp/server.go)")
		return 0
	}
	fset := token.NewFileSet()
	sf, err := parser.ParseFile(fset, mcpServer, nil, 0)
	if err != nil {
		fmt.Printf("FAIL [C10 mcp-hint-tool-reachability] parse internal/mcp/server.go: %v\n", err)
		return 1
	}

	focused := map[string]bool{}
	ast.Inspect(sf, func(n ast.Node) bool {
		vs, ok := n.(*ast.ValueSpec)
		if !ok {
			return true
		}
		isFocusedVar := false
		for _, nm := range vs.Names {
			if nm.Name == "focusedTools" {
				isFocusedVar = true
				break
			}
		}
		if !isFocusedVar {
			return true
		}
		for _, val := range vs.Values {
			ast.Inspect(val, func(vn ast.Node) bool {
				bl, ok := vn.(*ast.BasicLit)
				if ok && bl.Kind == token.STRING {
					if s, uerr := strconv.Unquote(bl.Value); uerr == nil {
						focused[s] = true
					}
				}
				return true
			})
		}
		return false
	})

	// Collect known MCP/builtin tool names from internal/tools/*.go and internal/mcp/*.go.
	knownTools := map[string]bool{
		"recall": true, "screen": true, "autotune": true, "optimize": true,
		"kb_search": true, "kb_get": true, "hw_get": true, "profile_analyze": true,
		"read_hashlines": true, "apply_hashline_edits": true, "lint_and_check_patch": true,
		"quick_eval": true, "queue_enqueue": true, "queue_status": true,
	}
	for _, sub := range []string{"internal/tools", "internal/mcp"} {
		dir := filepath.Join(root, filepath.FromSlash(sub))
		entries, rerr := os.ReadDir(dir)
		if rerr != nil {
			continue
		}
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
				continue
			}
			tf, perr := parser.ParseFile(fset, filepath.Join(dir, ent.Name()), nil, 0)
			if perr != nil {
				continue
			}
			ast.Inspect(tf, func(n ast.Node) bool {
				cl, ok := n.(*ast.CompositeLit)
				if !ok {
					return true
				}
				isToolDef := false
				switch tt := cl.Type.(type) {
				case *ast.Ident:
					isToolDef = tt.Name == "ToolDef"
				case *ast.SelectorExpr:
					isToolDef = tt.Sel.Name == "ToolDef"
				}
				if !isToolDef {
					return true
				}
				for _, elt := range cl.Elts {
					kv, ok := elt.(*ast.KeyValueExpr)
					if !ok {
						continue
					}
					if id, ok := kv.Key.(*ast.Ident); ok && id.Name == "Name" {
						if bl, ok := kv.Value.(*ast.BasicLit); ok && bl.Kind == token.STRING {
							if s, uerr := strconv.Unquote(bl.Value); uerr == nil && s != "" {
								knownTools[s] = true
							}
						}
					}
				}
				return true
			})
		}
	}

	hintFiles, _ := filepath.Glob(filepath.Join(root, "internal", "search", "campaign_hints*.go"))
	bad := 0
	checkedCalls := 0
	for _, hf := range hintFiles {
		if strings.HasSuffix(hf, "_test.go") {
			continue
		}
		af, perr := parser.ParseFile(fset, hf, nil, 0)
		if perr != nil {
			continue
		}
		rel, _ := filepath.Rel(root, hf)
		rel = filepath.ToSlash(rel)
		ast.Inspect(af, func(n ast.Node) bool {
			bl, ok := n.(*ast.BasicLit)
			if !ok || bl.Kind != token.STRING {
				return true
			}
			s, uerr := strconv.Unquote(bl.Value)
			if uerr != nil {
				return true
			}
			for _, m := range hintToolCallRe.FindAllStringSubmatch(s, -1) {
				toolName := m[1]
				if !knownTools[toolName] && !strings.HasPrefix(toolName, "campaign_") {
					continue
				}
				checkedCalls++
				if strings.HasPrefix(toolName, "campaign_") || focused[toolName] {
					continue
				}
				pos := fset.Position(bl.Pos())
				fmt.Printf("FAIL [C10 mcp-hint-tool-reachability] %s:%d campaign <hint> suggests tool %q which is blocked in focused MCP mode; add %q to focusedTools in internal/mcp/server.go or suggest a campaign_* tool\n",
					rel, pos.Line, toolName, toolName)
				bad++
			}
			return true
		})
	}
	if bad == 0 {
		fmt.Printf("PASS [C10 mcp-hint-tool-reachability] (%d focused hint tool call(s) reachable)\n", checkedCalls)
	}
	return bad
}

func recvTypeName(expr ast.Expr) string {
	switch t := expr.(type) {
	case *ast.StarExpr:
		return recvTypeName(t.X)
	case *ast.Ident:
		return t.Name
	case *ast.IndexExpr:
		return recvTypeName(t.X)
	case *ast.IndexListExpr:
		return recvTypeName(t.X)
	default:
		return "recv"
	}
}
