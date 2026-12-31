// Command ast_boundary_check enforces structural integrity gates across the
// kernel-agent-rsi repository using Go's standard go/parser, go/ast, and go/types
// packages (zero CGO, zero Python, zero third-party deps):
//   - C8:  SQLite table (including VIRTUAL TABLE) read/write closure
//   - C9:  Whole-program go/types reachability from cmd main/init (C9a funcs/methods, C9b types/consts/vars/untagged fields)
//   - C10: Focused MCP tool reachability & removed inner-loop tool ban across hints, prompts, skills, and templates
//   - C12: Primary CampaignService & campaign run entrypoint closure with go/types-qualified call graph BFS
//   - C13: Auto-discovered persistent .json/.jsonl state artifact R/W closure
//   - C14: JSON contract fidelity on gate-retest scoring decoders
//   - C15: No silent error drop (`_ =`) on core RSI/ledger calls across internal/search and internal/rsi/gate.go
//   - C16: MCP builtin registry delegation uniqueness & handler <-> inputSchema parameter parity
//   - C17: Go <-> Rust IPC opcode & ArchSpec field bi-directional parity
//
// defect_class_check.go in this directory adds C20, the defect ledger and the defect-class checks (--classes).
package main

import (
	"flag"
	"fmt"
	"go/ast"
	"go/build"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

type pkgInfo struct {
	importPath string
	relDir     string
	files      []*ast.File
	filePaths  []string
	pkg        *types.Package
	info       *types.Info
}

type hybridImporter struct {
	modPath string
	pkgs    map[string]*types.Package
	std     types.Importer
	stubs   map[string]bool // local names of third-party imports, which are stubbed
}

func (h *hybridImporter) Import(path string) (*types.Package, error) {
	if p, ok := h.pkgs[path]; ok {
		return p, nil
	}
	if h.modPath != "" && strings.HasPrefix(path, h.modPath+"/") {
		return nil, fmt.Errorf("internal package %s not checked yet", path)
	}
	// External third-party packages (e.g. modernc.org/sqlite imported only via blank `_`)
	// do not always have precompiled .a caches under CGO_ENABLED=0; stub them cleanly.
	if strings.Contains(path, ".") {
		stub := types.NewPackage(path, filepath.Base(path))
		stub.MarkComplete()
		h.pkgs[path] = stub
		return stub, nil
	}
	return h.std.Import(path)
}

type repoTypes struct {
	root    string
	modPath string
	fset    *token.FileSet
	pkgs    map[string]*pkgInfo
	dirs    []string
	errs    []string // parse and type errors; a file with errors is only partly checked
}

func loadRepoTypes(root string) *repoTypes {
	modPath := readModulePath(root)
	rt := &repoTypes{
		root:    root,
		modPath: modPath,
		fset:    token.NewFileSet(),
		pkgs:    map[string]*pkgInfo{},
	}
	for _, top := range []string{"internal", "cmd"} {
		base := filepath.Join(root, top)
		if !dirExists(base) {
			continue
		}
		_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			if ok, merr := build.Default.MatchFile(filepath.Dir(path), filepath.Base(path)); merr == nil && !ok {
				return nil // for another OS or build tag; its names would collide with this one's
			}
			relDir, _ := filepath.Rel(root, filepath.Dir(path))
			relDir = filepath.ToSlash(relDir)
			af, perr := parser.ParseFile(rt.fset, path, nil, parser.ParseComments)
			if perr != nil {
				rt.errs = append(rt.errs, perr.Error())
				return nil
			}
			pi := rt.pkgs[relDir]
			if pi == nil {
				ip := relDir
				if modPath != "" {
					ip = modPath + "/" + relDir
				}
				pi = &pkgInfo{importPath: ip, relDir: relDir}
				rt.pkgs[relDir] = pi
			}
			pi.files = append(pi.files, af)
			pi.filePaths = append(pi.filePaths, path)
			return nil
		})
	}
	for d := range rt.pkgs {
		rt.dirs = append(rt.dirs, d)
	}
	sort.Strings(rt.dirs)

	imp := &hybridImporter{
		modPath: modPath,
		pkgs:    map[string]*types.Package{},
		std:     importer.Default(),
		stubs:   map[string]bool{},
	}
	done := map[string]bool{}
	var check func(string)
	check = func(relDir string) {
		if done[relDir] {
			return
		}
		pi := rt.pkgs[relDir]
		if pi == nil || len(pi.files) == 0 {
			return
		}
		done[relDir] = true
		if modPath != "" {
			for _, f := range pi.files {
				for _, im := range f.Imports {
					ip := strings.Trim(im.Path.Value, `"`)
					if first, _, _ := strings.Cut(ip, "/"); strings.Contains(first, ".") && !strings.HasPrefix(ip, modPath+"/") {
						for _, seg := range strings.Split(ip, "/") { // the package name can be before a /v2 or .v3
							seg, _, _ = strings.Cut(seg, ".")
							imp.stubs[seg] = true
						}
						if im.Name != nil {
							imp.stubs[im.Name.Name] = true
						}
					}
					if strings.HasPrefix(ip, modPath+"/") {
						check(strings.TrimPrefix(ip, modPath+"/"))
					}
				}
			}
		}
		info := &types.Info{
			Defs:       map[*ast.Ident]types.Object{},
			Uses:       map[*ast.Ident]types.Object{},
			Selections: map[*ast.SelectorExpr]*types.Selection{},
			Types:      map[ast.Expr]types.TypeAndValue{},
		}
		cfg := types.Config{
			Importer:                 imp,
			DisableUnusedImportCheck: true,
			Error: func(err error) {
				// A stub has no members, so "undefined: unix.X" is expected.
				if _, name, ok := strings.Cut(err.Error(), "undefined: "); ok {
					if pkg, _, _ := strings.Cut(name, "."); imp.stubs[pkg] {
						return
					}
				}
				rt.errs = append(rt.errs, err.Error())
			},
		}
		pkgName := pi.files[0].Name.Name
		tp, _ := cfg.Check(pi.importPath, rt.fset, pi.files, info)
		// A use of a generic method or field names its instance; the checks compare it with the declaration.
		for id, obj := range info.Uses {
			switch o := obj.(type) {
			case *types.Func:
				info.Uses[id] = o.Origin()
			case *types.Var:
				info.Uses[id] = o.Origin()
			}
		}
		if tp != nil {
			tp.SetName(pkgName)
			imp.pkgs[pi.importPath] = tp
			pi.pkg = tp
			pi.info = info
		}
	}
	for _, d := range rt.dirs {
		check(d)
	}
	return rt
}

func readModulePath(root string) string {
	b, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		return ""
	}
	for _, ln := range strings.Split(string(b), "\n") {
		ln = strings.TrimSpace(ln)
		if strings.HasPrefix(ln, "module ") {
			return strings.TrimSpace(strings.TrimPrefix(ln, "module "))
		}
	}
	return ""
}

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
}

func main() {
	var root string
	var checkTables, checkExports, checkHints, checkPrimary, checkAuditChains, checkMCP, checkRust, checkBlobRouter, checkTopology, checkClasses, classSelftest, pruneBaseline bool
	flag.StringVar(&root, "root", ".", "repository root directory")
	flag.BoolVar(&checkTables, "tables", true, "run C8 SQLite table read/write closure check")
	flag.BoolVar(&checkExports, "exports", true, "run C9 go/types reachability and dead-symbol check")
	flag.BoolVar(&checkHints, "hints", true, "run C10 focused MCP hint/prompt/skill reachability check")
	flag.BoolVar(&checkPrimary, "primary", true, "run C12 primary campaign entrypoint & surface/partition closure check")
	flag.BoolVar(&checkAuditChains, "audit-chains", true, "run C13-C15 persistent JSON/JSONL R/W, schema fidelity, and no-silent-error checks")
	flag.BoolVar(&checkMCP, "mcp-parity", true, "run C16 MCP builtin uniqueness and schema/handler parity check")
	flag.BoolVar(&checkRust, "rust-parity", true, "run C17 Go <-> Rust IPC opcode and ArchSpec parity check")
	flag.BoolVar(&checkBlobRouter, "blob-router", true, "run C19 memory Blob* constant and bucket router ExpectedGeomean parity check")
	flag.BoolVar(&checkTopology, "topology", true, "run C21 storage & index 5-domain topology and pure-runtime .karsi isolation check")
	flag.BoolVar(&checkClasses, "classes", false, "run only C20: the defect ledger and the defect-class checks D1-D13")
	flag.BoolVar(&classSelftest, "class-selftest", false, "check that C20 rejects past defects and accepts correct code")
	flag.BoolVar(&pruneBaseline, "prune-baseline", false, "with --classes, delete fixed violations from the baseline")
	var clippyLog string
	var updateBaseline, clippySelftest bool
	flag.StringVar(&clippyLog, "clippy-ratchet", "", "run only the Rust lint ratchet on this cargo clippy JSON output (see scripts/lint.sh)")
	flag.BoolVar(&updateBaseline, "update-baseline", false, "with --clippy-ratchet, write the baseline again after a fix")
	flag.BoolVar(&clippySelftest, "clippy-ratchet-selftest", false, "check that the Rust lint ratchet rejects new hits")
	flag.Parse()

	if clippySelftest {
		os.Exit(runClippyRatchetSelftest())
	}
	if clippyLog != "" {
		os.Exit(runClippyRatchet(root, clippyLog, updateBaseline))
	}
	if classSelftest {
		os.Exit(runClassSelftest())
	}
	absRoot, err := filepath.Abs(root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "FAIL [ast-check] resolve root: %v\n", err)
		os.Exit(1)
	}

	rt := loadRepoTypes(absRoot)
	if checkClasses {
		if runDefectClassGate(rt, pruneBaseline) > 0 {
			os.Exit(1)
		}
		return
	}
	fails := 0
	if checkTables {
		fails += runTableClosureCheck(absRoot)
	}
	if checkExports {
		fails += runWholeProgramReachabilityCheck(rt)
	}
	if checkHints {
		fails += runHintToolReachabilityCheck(absRoot)
	}
	if checkPrimary {
		fails += runPrimaryEntrypointClosureCheck(rt)
	}
	if checkAuditChains {
		fails += runAuditChainGates(absRoot)
	}
	if checkMCP {
		fails += runMCPParityCheck(absRoot)
	}
	if checkRust {
		fails += runGoRustParityCheck(absRoot)
	}
	if checkBlobRouter {
		fails += runBlobAndRouterParityCheck(absRoot)
	}
	if checkTopology {
		fails += runStorageTopologyCheck(absRoot)
	}
	if fails > 0 {
		os.Exit(1)
	}
}

var createTableRe = regexp.MustCompile(`(?i)\bCREATE\s+(?:VIRTUAL\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\b`)
var alterTableRe = regexp.MustCompile(`(?i)\bALTER\s+TABLE\s+[a-zA-Z_][a-zA-Z0-9_]*\b`)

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
	bad := 0
	for _, sub := range []string{"internal", "cmd"} {
		base := filepath.Join(root, sub)
		if !dirExists(base) {
			continue
		}
		_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			rel, _ := filepath.Rel(root, path)
			rel = filepath.ToSlash(rel)
			if strings.HasPrefix(rel, "internal/store/") {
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
				val, uerr := strconv.Unquote(bl.Value)
				if uerr != nil {
					return true
				}
				clean := stripSQLComments(val)
				if createTableRe.MatchString(clean) || alterTableRe.MatchString(clean) {
					pos := fset.Position(bl.Pos())
					fmt.Printf("FAIL [C8 sqlite-single-ddl-home] %s:%d executes CREATE/ALTER TABLE outside internal/store/\n", rel, pos.Line)
					bad++
				}
				return true
			})
			return nil
		})
	}

	if len(tables) == 0 {
		if bad == 0 {
			fmt.Println("PASS [C8 sqlite-table-rw-closure] (0 tables declared)")
		}
		return bad
	}

	var sqlLiterals []string
	for _, sub := range []string{"internal", "cmd"} {
		base := filepath.Join(root, sub)
		if !dirExists(base) {
			continue
		}
		_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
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

	for _, t := range tables {
		qName := regexp.QuoteMeta(t.name)
		writeRe := regexp.MustCompile(`(?is)\b(?:INSERT\s+(?:OR\s+[A-Z]+\s+)?INTO|REPLACE\s+INTO|UPDATE(?:\s+OR\s+[A-Z]+)?|DELETE\s+FROM)\s+` + qName + `\b`)
		readRe := regexp.MustCompile(`(?is)\b(?:FROM|JOIN|MATCH)\s+` + qName + `\b|` + qName + `\s+MATCH\b`)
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

// runWholeProgramReachabilityCheck implements C9 using go/types:
//   - C9a: Every func/method in internal/* and cmd/* must be transitively reachable from cmd/*/main(),
//     init(), package-level var initializers, or genuine standard/called interface implementations.
//   - C9b: Zero unused types, consts, package-level vars, or 0-read untagged struct fields.
func runWholeProgramReachabilityCheck(rt *repoTypes) int {
	if len(rt.dirs) == 0 {
		fmt.Println("PASS [C9 zero-orphan-exports] (0 packages)")
		return 0
	}

	var allFuncs []*types.Func
	funcLoc := map[*types.Func]string{}
	adj := map[*types.Func]map[*types.Func]bool{}
	var roots []*types.Func
	ifaceMethodCallNames := map[string]bool{}
	var calledIfaces []*types.Interface

	addEdge := func(from, to *types.Func) {
		if from == nil || to == nil {
			return
		}
		if adj[from] == nil {
			adj[from] = map[*types.Func]bool{}
		}
		adj[from][to] = true
	}

	hasCmdMain := false
	for _, d := range rt.dirs {
		pi := rt.pkgs[d]
		if pi.info == nil {
			continue
		}
		for _, f := range pi.files {
			for _, decl := range f.Decls {
				switch dd := decl.(type) {
				case *ast.FuncDecl:
					if dd.Name == nil {
						continue
					}
					fnObj, ok := pi.info.Defs[dd.Name].(*types.Func)
					if !ok || fnObj == nil {
						continue
					}
					pos := rt.fset.Position(dd.Pos())
					rel, _ := filepath.Rel(rt.root, pos.Filename)
					qual := fnObj.Name()
					if sig, ok := fnObj.Type().(*types.Signature); ok && sig.Recv() != nil {
						qual = types.TypeString(sig.Recv().Type(), func(*types.Package) string { return "" }) + "." + fnObj.Name()
					}
					allFuncs = append(allFuncs, fnObj)
					funcLoc[fnObj] = fmt.Sprintf("%s:%d %s", filepath.ToSlash(rel), pos.Line, qual)
					if dd.Name.Name == "init" || (strings.HasPrefix(d, "cmd/") && dd.Name.Name == "main") {
						roots = append(roots, fnObj)
						if strings.HasPrefix(d, "cmd/") && dd.Name.Name == "main" {
							hasCmdMain = true
						}
					}
					if dd.Body != nil {
						ast.Inspect(dd.Body, func(n ast.Node) bool {
							id, ok := n.(*ast.Ident)
							if !ok {
								return true
							}
							u, ok := pi.info.Uses[id].(*types.Func)
							if !ok || u == nil {
								return true
							}
							addEdge(fnObj, u)
							if sig, ok := u.Type().(*types.Signature); ok && sig.Recv() != nil {
								if iface, isIface := sig.Recv().Type().Underlying().(*types.Interface); isIface {
									ifaceMethodCallNames[u.Name()] = true
									calledIfaces = append(calledIfaces, iface)
								}
							}
							return true
						})
					}
				case *ast.GenDecl:
					for _, sp := range dd.Specs {
						vs, ok := sp.(*ast.ValueSpec)
						if !ok {
							continue
						}
						for _, val := range vs.Values {
							ast.Inspect(val, func(n ast.Node) bool {
								if id, ok := n.(*ast.Ident); ok {
									if u, ok := pi.info.Uses[id].(*types.Func); ok && u != nil {
										roots = append(roots, u)
									}
								}
								return true
							})
						}
					}
				}
			}
		}
	}

	// Only treat methods as roots if they satisfy a stdlib interface OR genuinely implement
	// a repo interface whose method was actually invoked via interface dispatch.
	for _, fn := range allFuncs {
		sig, ok := fn.Type().(*types.Signature)
		if !ok || sig.Recv() == nil {
			continue
		}
		if stdInterfaceMethods[fn.Name()] {
			roots = append(roots, fn)
			continue
		}
		if !ifaceMethodCallNames[fn.Name()] {
			continue
		}
		recvT := sig.Recv().Type()
		ptrT := recvT
		if _, isPtr := recvT.(*types.Pointer); !isPtr {
			ptrT = types.NewPointer(recvT)
		}
		for _, iface := range calledIfaces {
			if types.Implements(recvT, iface) || types.Implements(ptrT, iface) {
				roots = append(roots, fn)
				break
			}
		}
	}

	// Collect object uses and field reads across non-test code (for C9b and fixtures without cmd/main).
	useCount := map[types.Object]int{}
	fieldReads := map[*types.Var]int{}
	selfUse := map[types.Object]int{}

	for _, d := range rt.dirs {
		pi := rt.pkgs[d]
		if pi.info == nil {
			continue
		}
		for _, obj := range pi.info.Uses {
			if obj != nil {
				useCount[obj]++
			}
		}
		writeIdents := map[*ast.Ident]bool{}
		readWriteIdents := map[*ast.Ident]bool{}
		for _, f := range pi.files {
			ast.Inspect(f, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.KeyValueExpr:
					if id, ok := x.Key.(*ast.Ident); ok {
						if _, isField := pi.info.Uses[id].(*types.Var); isField {
							writeIdents[id] = true
						}
					}
				case *ast.AssignStmt:
					for _, lhs := range x.Lhs {
						if sel, ok := lhs.(*ast.SelectorExpr); ok {
							if x.Tok == token.ASSIGN || x.Tok == token.DEFINE {
								writeIdents[sel.Sel] = true
							} else {
								readWriteIdents[sel.Sel] = true
							}
						}
					}
				case *ast.UnaryExpr:
					if x.Op == token.AND {
						if sel, ok := x.X.(*ast.SelectorExpr); ok {
							writeIdents[sel.Sel] = true
						}
					}
				case *ast.IncDecStmt:
					if sel, ok := x.X.(*ast.SelectorExpr); ok {
						readWriteIdents[sel.Sel] = true
					}
				}
				return true
			})
			for _, decl := range f.Decls {
				fd, ok := decl.(*ast.FuncDecl)
				if !ok || fd.Name == nil || fd.Body == nil {
					continue
				}
				fnObj := pi.info.Defs[fd.Name]
				if fnObj == nil {
					continue
				}
				ast.Inspect(fd.Body, func(n ast.Node) bool {
					if id, ok := n.(*ast.Ident); ok && pi.info.Uses[id] == fnObj {
						selfUse[fnObj]++
					}
					return true
				})
			}
		}
		for id, obj := range pi.info.Uses {
			v, ok := obj.(*types.Var)
			if !ok || !v.IsField() {
				continue
			}
			if readWriteIdents[id] || !writeIdents[id] {
				fieldReads[v]++
			}
		}
	}

	var badMsgs []string
	if hasCmdMain {
		visited := map[*types.Func]bool{}
		queue := append([]*types.Func(nil), roots...)
		for len(queue) > 0 {
			cur := queue[0]
			queue = queue[1:]
			if visited[cur] {
				continue
			}
			visited[cur] = true
			for nxt := range adj[cur] {
				if !visited[nxt] {
					queue = append(queue, nxt)
				}
			}
		}
		for _, fn := range allFuncs {
			if !visited[fn] {
				badMsgs = append(badMsgs, fmt.Sprintf("FAIL [C9 zero-orphan-exports] %s is unreachable from cmd main/init; wire it, or delete dead code", funcLoc[fn]))
			}
		}
	} else {
		for _, fn := range allFuncs {
			if fn.Name() == "init" || fn.Name() == "main" {
				continue
			}
			if useCount[fn]-selfUse[fn] <= 0 {
				badMsgs = append(badMsgs, fmt.Sprintf("FAIL [C9 zero-orphan-exports] %s has 0 non-test production callers; wire it, or delete dead code", funcLoc[fn]))
			}
		}
	}

	// C9b: dead types, consts, package-level vars, and 0-read untagged struct fields.
	for _, d := range rt.dirs {
		pi := rt.pkgs[d]
		if pi.info == nil {
			continue
		}
		for _, f := range pi.files {
			for _, decl := range f.Decls {
				gd, ok := decl.(*ast.GenDecl)
				if !ok {
					continue
				}
				for _, sp := range gd.Specs {
					switch s := sp.(type) {
					case *ast.TypeSpec:
						if s.Name == nil {
							continue
						}
						if obj := pi.info.Defs[s.Name]; obj != nil && useCount[obj] == 0 {
							pos := rt.fset.Position(s.Pos())
							rel, _ := filepath.Rel(rt.root, pos.Filename)
							badMsgs = append(badMsgs, fmt.Sprintf("FAIL [C9 dead-symbol] %s:%d type %s has 0 non-test uses", filepath.ToSlash(rel), pos.Line, s.Name.Name))
						}
						if st, ok := s.Type.(*ast.StructType); ok && st.Fields != nil {
							for _, fl := range st.Fields.List {
								if fl.Tag != nil && strings.TrimSpace(fl.Tag.Value) != "" {
									continue
								}
								for _, fn := range fl.Names {
									v, ok := pi.info.Defs[fn].(*types.Var)
									if !ok || v == nil {
										continue
									}
									if fieldReads[v] == 0 {
										pos := rt.fset.Position(fn.Pos())
										rel, _ := filepath.Rel(rt.root, pos.Filename)
										badMsgs = append(badMsgs, fmt.Sprintf("FAIL [C9 dead-symbol] %s:%d %s.%s (untagged field) has 0 non-test reads", filepath.ToSlash(rel), pos.Line, s.Name.Name, fn.Name))
									}
								}
							}
						}
					case *ast.ValueSpec:
						for _, vn := range s.Names {
							if vn.Name == "_" {
								continue
							}
							if obj := pi.info.Defs[vn]; obj != nil && useCount[obj] == 0 {
								pos := rt.fset.Position(vn.Pos())
								rel, _ := filepath.Rel(rt.root, pos.Filename)
								badMsgs = append(badMsgs, fmt.Sprintf("FAIL [C9 dead-symbol] %s:%d %s has 0 non-test uses", filepath.ToSlash(rel), pos.Line, vn.Name))
							}
						}
					}
				}
			}
		}
	}

	sort.Strings(badMsgs)
	for _, m := range badMsgs {
		fmt.Println(m)
	}
	if len(badMsgs) == 0 {
		fmt.Printf("PASS [C9 zero-orphan-exports] (%d func/method(s) verified via go/types reachability)\n", len(allFuncs))
	}
	return len(badMsgs)
}

var hintToolCallRe = regexp.MustCompile(`\b([a-z][a-z0-9_]*)\s*\(`)
var removedToolPhraseRe = regexp.MustCompile(`\b(quick_eval|profile_kernel|submit_candidate|apply_hashline_edits)\b`)

func runHintToolReachabilityCheck(root string) int {
	mcpServer := filepath.Join(root, "internal", "mcp", "server.go")
	if !fileExists(mcpServer) {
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
				if bl, ok := vn.(*ast.BasicLit); ok && bl.Kind == token.STRING {
					if s, uerr := strconv.Unquote(bl.Value); uerr == nil {
						focused[s] = true
					}
				}
				return true
			})
		}
		return false
	})

	knownTools := map[string]bool{
		"recall": true, "screen": true, "autotune": true, "optimize": true,
		"kb_search": true, "kb_get": true, "hw_get": true, "profile_analyze": true,
		"read_hashlines": true, "lint_and_check_patch": true,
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
				for _, elt := range cl.Elts {
					kv, ok := elt.(*ast.KeyValueExpr)
					if !ok {
						continue
					}
					if isToolDef {
						if id, ok := kv.Key.(*ast.Ident); ok && id.Name == "Name" {
							if bl, ok := kv.Value.(*ast.BasicLit); ok && bl.Kind == token.STRING {
								if s, uerr := strconv.Unquote(bl.Value); uerr == nil && s != "" {
									knownTools[s] = true
								}
							}
						}
					} else if ent.Name() == "tool_defs.go" {
						if kl, ok := kv.Key.(*ast.BasicLit); ok && kl.Kind == token.STRING {
							if k, _ := strconv.Unquote(kl.Value); k == "name" {
								if bl, ok := kv.Value.(*ast.BasicLit); ok && bl.Kind == token.STRING {
									if s, uerr := strconv.Unquote(bl.Value); uerr == nil && s != "" {
										knownTools[s] = true
									}
								}
							}
						}
					}
				}
				return true
			})
		}
	}

	hintGlobs := []string{
		filepath.Join(root, "internal", "search", "campaign_hints*.go"), filepath.Join(root, "internal", "search", "campaign_submit*.go"),
		filepath.Join(root, "internal", "search", "campaign_next*.go"), filepath.Join(root, "internal", "search", "campaign_service*.go"),
		filepath.Join(root, "internal", "search", "tool_measure.go"), filepath.Join(root, "internal", "harness", "live_surface.go"),
		filepath.Join(root, "internal", "harness", "claude_prompt.go"), filepath.Join(root, "cmd", "kernel-agent-rsi", "cmd_campaign*.go"),
	}
	bad := 0
	checkedCalls := 0
	for _, pat := range hintGlobs {
		files, _ := filepath.Glob(pat)
		for _, hf := range files {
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
				for _, m := range removedToolPhraseRe.FindAllStringSubmatch(s, -1) {
					toolName := m[1]
					if !strings.Contains(s, " ") {
						continue
					}
					pos := fset.Position(bl.Pos())
					fmt.Printf("FAIL [C10 mcp-hint-tool-reachability] %s:%d suggests removed inner-loop tool %q; use campaign_submit / campaign_next instead\n",
						rel, pos.Line, toolName)
					bad++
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
	}

	// Scan SKILL.md and templates/AGENTS.md for removed inner-loop tool names.
	docPaths := []string{
		filepath.Join(root, "templates", "AGENTS.md"),
	}
	skillDocs, _ := filepath.Glob(filepath.Join(root, "skills", "*", "SKILL.md"))
	docPaths = append(docPaths, skillDocs...)
	for _, dp := range docPaths {
		raw, rerr := os.ReadFile(dp)
		if rerr != nil {
			continue
		}
		rel, _ := filepath.Rel(root, dp)
		rel = filepath.ToSlash(rel)
		for i, ln := range strings.Split(string(raw), "\n") {
			if m := removedToolPhraseRe.FindStringSubmatch(ln); m != nil {
				fmt.Printf("FAIL [C10 mcp-hint-tool-reachability] %s:%d references removed inner-loop tool %q\n", rel, i+1, m[1])
				bad++
			}
		}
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

func runPrimaryEntrypointClosureCheck(rt *repoTypes) int {
	root := rt.root
	fset := rt.fset
	bad := 0
	checksRun := 0

	// C12a: Every AlwaysOn, HooksFile, and PolicyFile declared in DefaultKernelSurfaceSpec()
	// must be consumed by cmd_campaign_run.go / internal/session/*.go or internal/harness/live_surface.go.
	surfaceFile := filepath.Join(root, "internal", "harness", "surface.go")
	launcherFile := filepath.Join(root, "cmd", "kernel-agent-rsi", "cmd_campaign_run.go")
	sessionDir := filepath.Join(root, "internal", "session")
	liveSurfaceFile := filepath.Join(root, "internal", "harness", "live_surface.go")
	if fileExists(surfaceFile) && (fileExists(launcherFile) || dirExists(sessionDir)) {
		checksRun++
		declaredFiles := extractDefaultSurfaceFiles(fset, surfaceFile)
		launcherCalls := map[string]bool{}
		launcherStrings := map[string]bool{}
		if fileExists(launcherFile) {
			c, s := collectFileCallsAndStrings(fset, launcherFile)
			for k := range c {
				launcherCalls[k] = true
			}
			for k := range s {
				launcherStrings[k] = true
			}
		}
		if entries, err := os.ReadDir(sessionDir); err == nil {
			for _, ent := range entries {
				if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
					continue
				}
				c, s := collectFileCallsAndStrings(fset, filepath.Join(sessionDir, ent.Name()))
				for k := range c {
					launcherCalls[k] = true
				}
				for k := range s {
					launcherStrings[k] = true
				}
			}
		}
		if !launcherCalls["RenderCampaignPrompt"] || !launcherCalls["LoadLiveSurface"] {
			fmt.Println("FAIL [C12 primary-entrypoint-closure] cmd/kernel-agent-rsi/cmd_campaign_run.go does not call harness.LoadLiveSurface + harness.RenderCampaignPrompt; wire live SurfaceSpec instead of hardcoding launcher prompt")
			bad++
		}
		consumerStrings := map[string]bool{}
		for s := range launcherStrings {
			consumerStrings[s] = true
		}
		if fileExists(liveSurfaceFile) {
			_, lsStrings := collectFileCallsAndStrings(fset, liveSurfaceFile)
			for s := range lsStrings {
				consumerStrings[s] = true
			}
		}
		for _, df := range declaredFiles {
			if !consumerStrings[df] {
				fmt.Printf("FAIL [C12 primary-entrypoint-closure] surface file %q declared in DefaultKernelSurfaceSpec (internal/harness/surface.go) is never consumed by cmd_campaign_run.go, internal/session, or internal/harness/live_surface.go\n", df)
				bad++
			}
		}
	}

	// C12b: Qualified call-graph BFS rooted strictly at exported (*CampaignService) methods.
	searchDir := filepath.Join(root, "internal", "search")
	campSvcFile := filepath.Join(searchDir, "campaign_service.go")
	if fileExists(campSvcFile) {
		checksRun++
		reachableQualified, reachableBare, searchIdents := computeCampaignServiceReachableCalls(rt, "internal/search")
		requiredOnPrimary := []struct {
			pkgSuffix string
			sym       string
			owner     string
		}{
			{"internal/datarsi", "IngestCampaignLedger", "internal/datarsi (wire post-campaign ingestion from CampaignService)"},
			{"internal/datarsi", "CurateOnline", "internal/datarsi (wire online curation from CampaignService)"},
			{"internal/datarsi", "WarmStartCampaignPlaybook", "internal/datarsi (wire cross-campaign transfer from CampaignService.Start)"},
			{"internal/harness", "LoadVerifierRules", "internal/harness (wire verifier_rules.json loading from CampaignService)"},
			{"internal/rsi", "RatchetEvict", "internal/rsi (wire active capacity & negative-contribution eviction from CampaignService)"},
			{"internal/kb", "LoadRatchetFilter", "internal/kb (consume ratchet_pool.json / ratchet_evicted.json from CampaignService)"},
			{"internal/campaign", "ReviewStop", "internal/campaign (wire close-time stop review from CampaignService)"},
			{"internal/rsi", "RunGate", "internal/rsi (wire Dream -> RunGate -> Apply closure from CampaignService)"},
			{"internal/rsi", "Apply", "internal/rsi (wire Dream -> RunGate -> Apply closure from CampaignService)"},
		}
		for _, req := range requiredOnPrimary {
			found := reachableQualified[req.pkgSuffix+"."+req.sym]
			// In minimal selftest fixtures without full module imports, fall back to bare call only if package itself isn't imported anywhere.
			if !found && rt.pkgs[req.pkgSuffix] == nil && reachableBare[req.sym] {
				found = true
			}
			if !found {
				fmt.Printf("FAIL [C12 primary-entrypoint-closure] %s is unreachable from (*CampaignService) exported methods in internal/search (sidecar CLI or dead helpers do not count); wire %s\n", req.sym, req.owner)
				bad++
			}
		}
		// C12e: Every exported field of harness.HintPolicy in internal/harness/live_surface.go must be consumed in internal/search.
		if fileExists(liveSurfaceFile) {
			for _, fld := range extractStructExportedFields(fset, liveSurfaceFile, "HintPolicy") {
				if !searchIdents[fld] {
					fmt.Printf("FAIL [C12 primary-entrypoint-closure] HintPolicy.%s declared in internal/harness/live_surface.go is never consumed in internal/search; wire it into CampaignService or remove dead policy knob\n", fld)
					bad++
				}
			}
		}
	}

	// C12c: Partition-key closure between CurateOnline writer and RecallForMode reader ("global" scope).
	curateFile := filepath.Join(root, "internal", "datarsi", "online_curate.go")
	lhFile := filepath.Join(root, "internal", "search", "long_horizon.go")
	if fileExists(curateFile) && fileExists(lhFile) {
		checksRun++
		lhGlobal := funcUsesStringLiteral(fset, lhFile, "RecallForMode", "global")
		curGlobal := funcUsesStringLiteral(fset, curateFile, "CurateOnline", "global")
		if lhGlobal && !curGlobal {
			fmt.Println("FAIL [C12 primary-entrypoint-closure] partition skew: internal/search/long_horizon.go RecallForMode reads Scope=\"global\", but internal/datarsi/online_curate.go CurateOnline never promotes arch-qualified deltas to Scope=\"global\"")
			bad++
		}
	}

	// C12d: Forbid tautological markdown-header self-grading inside synthesizeEvalTasksFromDB.
	rsiLoopFile := filepath.Join(root, "internal", "harness", "rsi_loop.go")
	if fileExists(rsiLoopFile) {
		checksRun++
		for _, lit := range extractFuncStringLiterals(fset, rsiLoopFile, "synthesizeEvalTasksFromDB") {
			if strings.HasPrefix(strings.TrimSpace(lit), "# ") {
				fmt.Printf("FAIL [C12 primary-entrypoint-closure] internal/harness/rsi_loop.go synthesizeEvalTasksFromDB uses tautological markdown header %q; evaluate real kernel corpus or verified diff/signature tokens instead\n", lit)
				bad++
			}
		}
	}

	if bad == 0 {
		fmt.Printf("PASS [C12 primary-entrypoint-closure] (%d closure invariant group(s) verified)\n", checksRun)
	}
	return bad
}

func computeCampaignServiceReachableCalls(rt *repoTypes, searchRelDir string) (qualified map[string]bool, bare map[string]bool, allIdents map[string]bool) {
	qualified = map[string]bool{}
	bare = map[string]bool{}
	allIdents = map[string]bool{}
	pi := rt.pkgs[searchRelDir]
	if pi == nil {
		return qualified, bare, allIdents
	}

	localAdj := map[string]map[string]bool{}
	extAdj := map[string]map[string]bool{}
	bareAdj := map[string]map[string]bool{}
	var seeds []string

	for _, af := range pi.files {
		ast.Inspect(af, func(n ast.Node) bool {
			if id, ok := n.(*ast.Ident); ok {
				allIdents[id.Name] = true
			}
			return true
		})
		for _, decl := range af.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Name == nil || fd.Body == nil {
				continue
			}
			fname := fd.Name.Name
			if localAdj[fname] == nil {
				localAdj[fname] = map[string]bool{}
				extAdj[fname] = map[string]bool{}
				bareAdj[fname] = map[string]bool{}
			}
			if fd.Recv != nil && len(fd.Recv.List) > 0 && recvTypeName(fd.Recv.List[0].Type) == "CampaignService" && ast.IsExported(fname) {
				seeds = append(seeds, fname)
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				ce, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				switch fn := ce.Fun.(type) {
				case *ast.Ident:
					localAdj[fname][fn.Name] = true
					bareAdj[fname][fn.Name] = true
				case *ast.SelectorExpr:
					if fn.Sel == nil {
						return true
					}
					bareAdj[fname][fn.Sel.Name] = true
					if pi.info != nil {
						if obj, ok := pi.info.Uses[fn.Sel].(*types.Func); ok && obj != nil && obj.Pkg() != nil {
							pkgPath := obj.Pkg().Path()
							if rt.modPath != "" && strings.HasPrefix(pkgPath, rt.modPath+"/") {
								pkgPath = strings.TrimPrefix(pkgPath, rt.modPath+"/")
							}
							extAdj[fname][pkgPath+"."+obj.Name()] = true
						}
					}
					// Local method call within internal/search (e.g. s.helper or r.helper).
					localAdj[fname][fn.Sel.Name] = true
				}
				return true
			})
		}
	}

	visited := map[string]bool{}
	queue := append([]string(nil), seeds...)
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		if visited[cur] {
			continue
		}
		visited[cur] = true
		for eq := range extAdj[cur] {
			qualified[eq] = true
		}
		for b := range bareAdj[cur] {
			bare[b] = true
		}
		for nxt := range localAdj[cur] {
			if _, isLocal := localAdj[nxt]; isLocal && !visited[nxt] {
				queue = append(queue, nxt)
			}
		}
	}
	// Expand transitive intra-module calls so converging helpers inside L1/L2 packages
	// (e.g. internal/rsi.RunDreamGateApply calling RunGate/Apply) remains truthfully reachable.
	modCalleeAdj := map[string]map[string]bool{}
	for rel, mpi := range rt.pkgs {
		if mpi == nil || mpi.info == nil || rel == searchRelDir {
			continue
		}
		for _, af := range mpi.files {
			for _, decl := range af.Decls {
				fd, ok := decl.(*ast.FuncDecl)
				if !ok || fd.Name == nil || fd.Body == nil || fd.Recv != nil {
					continue
				}
				src := rel + "." + fd.Name.Name
				if modCalleeAdj[src] == nil {
					modCalleeAdj[src] = map[string]bool{}
				}
				ast.Inspect(fd.Body, func(n ast.Node) bool {
					ce, ok := n.(*ast.CallExpr)
					if !ok {
						return true
					}
					var sel *ast.Ident
					switch fn := ce.Fun.(type) {
					case *ast.Ident:
						sel = fn
					case *ast.SelectorExpr:
						sel = fn.Sel
					}
					if sel == nil {
						return true
					}
					if obj, ok := mpi.info.Uses[sel].(*types.Func); ok && obj != nil && obj.Pkg() != nil {
						pkgPath := obj.Pkg().Path()
						if rt.modPath != "" && strings.HasPrefix(pkgPath, rt.modPath+"/") {
							pkgPath = strings.TrimPrefix(pkgPath, rt.modPath+"/")
							modCalleeAdj[src][pkgPath+"."+obj.Name()] = true
						}
					}
					return true
				})
			}
		}
	}
	var qWork []string
	for eq := range qualified {
		qWork = append(qWork, eq)
	}
	for len(qWork) > 0 {
		cur := qWork[0]
		qWork = qWork[1:]
		for nxt := range modCalleeAdj[cur] {
			if !qualified[nxt] {
				qualified[nxt] = true
				qWork = append(qWork, nxt)
			}
		}
	}
	return qualified, bare, allIdents
}

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
}

func dirExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

func collectFileCallsAndStrings(fset *token.FileSet, path string) (calls map[string]bool, strs map[string]bool) {
	calls = map[string]bool{}
	strs = map[string]bool{}
	af, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		return calls, strs
	}
	ast.Inspect(af, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.CallExpr:
			switch fn := x.Fun.(type) {
			case *ast.Ident:
				calls[fn.Name] = true
			case *ast.SelectorExpr:
				if fn.Sel != nil {
					calls[fn.Sel.Name] = true
				}
			}
		case *ast.BasicLit:
			if x.Kind == token.STRING {
				if s, uerr := strconv.Unquote(x.Value); uerr == nil {
					strs[s] = true
				}
			}
		}
		return true
	})
	return calls, strs
}

func extractDefaultSurfaceFiles(fset *token.FileSet, surfacePath string) []string {
	af, err := parser.ParseFile(fset, surfacePath, nil, 0)
	if err != nil {
		return nil
	}
	var out []string
	seen := map[string]bool{}
	add := func(s string) {
		s = strings.TrimSpace(s)
		if s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	for _, decl := range af.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Name == nil || fd.Name.Name != "DefaultKernelSurfaceSpec" || fd.Body == nil {
			continue
		}
		ast.Inspect(fd.Body, func(n ast.Node) bool {
			kv, ok := n.(*ast.KeyValueExpr)
			if !ok {
				return true
			}
			key, ok := kv.Key.(*ast.Ident)
			if !ok {
				return true
			}
			switch key.Name {
			case "AlwaysOn", "HooksFile", "PolicyFile":
				ast.Inspect(kv.Value, func(vn ast.Node) bool {
					if bl, ok := vn.(*ast.BasicLit); ok && bl.Kind == token.STRING {
						if s, uerr := strconv.Unquote(bl.Value); uerr == nil {
							add(s)
						}
					}
					return true
				})
			}
			return true
		})
	}
	sort.Strings(out)
	return out
}

func extractFuncStringLiterals(fset *token.FileSet, path, funcName string) []string {
	af, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		return nil
	}
	var out []string
	for _, decl := range af.Decls {
		fd, ok := decl.(*ast.FuncDecl)
		if !ok || fd.Name == nil || fd.Name.Name != funcName || fd.Body == nil {
			continue
		}
		ast.Inspect(fd.Body, func(n ast.Node) bool {
			if bl, ok := n.(*ast.BasicLit); ok && bl.Kind == token.STRING {
				if s, uerr := strconv.Unquote(bl.Value); uerr == nil {
					out = append(out, s)
				}
			}
			return true
		})
	}
	return out
}

func funcUsesStringLiteral(fset *token.FileSet, path, funcName, target string) bool {
	for _, s := range extractFuncStringLiterals(fset, path, funcName) {
		if s == target {
			return true
		}
	}
	return false
}

func extractStructExportedFields(fset *token.FileSet, path, structName string) []string {
	af, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		return nil
	}
	var out []string
	for _, decl := range af.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok {
			continue
		}
		for _, spec := range gd.Specs {
			ts, ok := spec.(*ast.TypeSpec)
			if !ok || ts.Name == nil || ts.Name.Name != structName {
				continue
			}
			st, ok := ts.Type.(*ast.StructType)
			if !ok || st.Fields == nil {
				continue
			}
			for _, fld := range st.Fields.List {
				for _, nm := range fld.Names {
					if nm != nil && ast.IsExported(nm.Name) {
						out = append(out, nm.Name)
					}
				}
			}
		}
	}
	sort.Strings(out)
	return out
}

// runAuditChainGates enforces C13-C15:
//   - C13: Persistent state .json/.jsonl files written in production must have >=1 external production reader.
//   - C14: Gate retest decoders must consume real ScoreOutcome instead of dead gain_pct anonymous structs.
//   - C15: Core RSI/ledger calls in internal/search/ and internal/rsi/gate.go must not discard errors into `_`.
func runAuditChainGates(root string) int {
	fset := token.NewFileSet()
	fails := 0

	// C13: Auto-discover fixed .json/.jsonl filenames passed to write calls + explicit critical state files.
	trackedFiles := map[string]bool{
		"ratchet_pool.json":    true,
		"ratchet_evicted.json": true,
		"diag_ir_events.jsonl": true,
	}
	type fileRef struct {
		pkgFile string
		fnName  string
		hasRead bool
		hasWrit bool
	}
	refsByArtifact := map[string][]fileRef{}
	ignoredArtifacts := map[string]bool{
		"report.json": true, "summary.json": true, "manifest.json": true,
		"results.json": true, "campaign-config.json": true, "workloads.json": true,
		"settings.json": true, "mcp.json": true, "mcp_config.json": true,
		"enforcers.json": true, "policy.json": true, "arch-spec.json": true,
		"adapter-spec.json": true, "rsi-ledger.jsonl": true, "sessions.jsonl": true,
		"attribution.jsonl": true, "events.jsonl": true, "receipts.jsonl": true,
	}
	stateJSONRe := regexp.MustCompile(`^[a-z][a-z0-9_.-]*\.jsonl?$`)

	type parsedFn struct {
		rel   string
		name  string
		lits  []string
		calls map[string]bool
	}
	var allFns []parsedFn

	for _, sub := range []string{"internal", "cmd"} {
		base := filepath.Join(root, sub)
		if !dirExists(base) {
			continue
		}
		_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			af, perr := parser.ParseFile(fset, path, nil, 0)
			if perr != nil {
				return nil
			}
			rel, _ := filepath.Rel(root, path)
			rel = filepath.ToSlash(rel)
			for _, decl := range af.Decls {
				fd, ok := decl.(*ast.FuncDecl)
				if !ok || fd.Name == nil || fd.Body == nil {
					continue
				}
				var lits []string
				calls := map[string]bool{}
				ast.Inspect(fd.Body, func(n ast.Node) bool {
					switch x := n.(type) {
					case *ast.Ident:
						switch x.Name {
						case "RatchetPoolPath", "RatchetPoolFile":
							lits = append(lits, "ratchet_pool.json")
						case "RatchetEvictedPath", "RatchetEvictedFile":
							lits = append(lits, "ratchet_evicted.json")
						}
					case *ast.BasicLit:
						if x.Kind == token.STRING {
							if s, uerr := strconv.Unquote(x.Value); uerr == nil {
								lits = append(lits, s)
							}
						}
					case *ast.CallExpr:
						switch fn := x.Fun.(type) {
						case *ast.Ident:
							calls[fn.Name] = true
						case *ast.SelectorExpr:
							if fn.Sel != nil {
								calls[fn.Sel.Name] = true
							}
						}
						if sel, ok := x.Fun.(*ast.SelectorExpr); ok && sel.Sel != nil && sel.Sel.Name == "Join" {
							if len(x.Args) >= 2 {
								if bl, ok := x.Args[len(x.Args)-1].(*ast.BasicLit); ok && bl.Kind == token.STRING {
									if s, uerr := strconv.Unquote(bl.Value); uerr == nil && stateJSONRe.MatchString(s) && !ignoredArtifacts[s] {
										// Only auto-track persistent state artifacts ending in _events.jsonl or _state.json or _pool.json.
										if strings.HasSuffix(s, "_events.jsonl") || strings.HasSuffix(s, "_pool.json") || strings.HasSuffix(s, "_evicted.json") || strings.HasSuffix(s, "_watermarks.json") {
											trackedFiles[s] = true
										}
									}
								}
							}
						}
					}
					return true
				})
				allFns = append(allFns, parsedFn{rel: rel, name: fd.Name.Name, lits: lits, calls: calls})
			}
			return nil
		})
	}

	for _, pf := range allFns {
		isRead := pf.calls["ReadFile"] || pf.calls["Open"]
		isWrit := pf.calls["WriteFile"] || pf.calls["WriteFileAtomic"] || pf.calls["WriteFileDurable"] || pf.calls["WriteJSON"] || pf.calls["WriteJSONDurable"] || pf.calls["WriteCompactJSON"] || pf.calls["WriteJSONL"] || pf.calls["Rename"] || pf.calls["OpenFile"] || pf.calls["replaceFile"]
		for art := range trackedFiles {
			mentioned := false
			for _, l := range pf.lits {
				if l == art || strings.HasSuffix(l, "/"+art) {
					mentioned = true
					break
				}
			}
			if !mentioned {
				continue
			}
			refsByArtifact[art] = append(refsByArtifact[art], fileRef{
				pkgFile: pf.rel,
				fnName:  pf.name,
				hasRead: isRead,
				hasWrit: isWrit,
			})
		}
	}

	c13Bad := 0
	c13Checked := 0
	var sortedArts []string
	for art := range trackedFiles {
		sortedArts = append(sortedArts, art)
	}
	sort.Strings(sortedArts)
	for _, art := range sortedArts {
		refs := refsByArtifact[art]
		if len(refs) == 0 {
			continue
		}
		c13Checked++
		writers := map[string]bool{}
		externalReaders := 0
		for _, r := range refs {
			key := r.pkgFile + ":" + r.fnName
			if r.hasWrit {
				writers[key] = true
			}
		}
		for _, r := range refs {
			key := r.pkgFile + ":" + r.fnName
			if r.hasRead && !writers[key] {
				externalReaders++
			}
		}
		if len(writers) > 0 && externalReaders == 0 {
			allowSelfRW := strings.HasSuffix(art, "_watermarks.json")
			hasAnyRead := false
			for _, r := range refs {
				if r.hasRead {
					hasAnyRead = true
					break
				}
			}
			if allowSelfRW && hasAnyRead {
				continue
			}
			fmt.Printf("FAIL [C13 persistent-json-rw-closure] %q is written in production (%v) but has 0 external non-test production readers; wire downstream consumption or remove dead state file\n",
				art, keysOfMap(writers))
			c13Bad++
		}
	}
	if c13Bad == 0 {
		fmt.Printf("PASS [C13 persistent-json-rw-closure] (%d state artifact(s) verified)\n", c13Checked)
	}
	fails += c13Bad

	// C14: JSON schema fidelity on eligibleForGateRetest.
	c14Bad := 0
	bridgePath := filepath.Join(root, "internal", "search", "campaign_rsi_bridge.go")
	if fileExists(bridgePath) {
		af, perr := parser.ParseFile(fset, bridgePath, nil, 0)
		if perr == nil {
			for _, decl := range af.Decls {
				fd, ok := decl.(*ast.FuncDecl)
				if !ok || fd.Name == nil || fd.Name.Name != "eligibleForGateRetest" || fd.Body == nil {
					continue
				}
				usesScoreOutcome := false
				hasDeadGainTag := false
				ast.Inspect(fd.Body, func(n ast.Node) bool {
					switch x := n.(type) {
					case *ast.Ident:
						if x.Name == "ScoreOutcome" {
							usesScoreOutcome = true
						}
					case *ast.BasicLit:
						if x.Kind == token.STRING && strings.Contains(x.Value, `json:"gain_pct"`) {
							hasDeadGainTag = true
						}
					}
					return true
				})
				if hasDeadGainTag && !usesScoreOutcome {
					fmt.Println("FAIL [C14 json-contract-fidelity] internal/search/campaign_rsi_bridge.go eligibleForGateRetest unmarshals dead json:\"gain_pct\" without real ScoreOutcome (gain_vs_baseline_pct)")
					c14Bad++
				}
			}
		}
	}
	if c14Bad == 0 {
		fmt.Println("PASS [C14 json-contract-fidelity]")
	}
	fails += c14Bad

	// C15: Prohibit discarding errors (`_ = ...` or `_, _ = ...`) on core RSI/ledger calls across
	// internal/search/, internal/datarsi/, internal/harness/, and internal/rsi/gate.go.
	c15Bad := 0
	guardedCalls := map[string]bool{
		"IngestCampaignLedger":      true,
		"CurateOnline":              true,
		"EvolveVerifierRules":       true,
		"WarmStartCampaignPlaybook": true,
		"ApplyPlaybookDeltas":       true,
		"PrunePlaybook":             true,
		"PromoteGain":               true,
		"RevokeGains":               true,
		"WriteFileAtomic":           true,
		"WriteJSON":                 true,
		"WriteJSONDurable":          true,
		"WriteCompactJSON":          true,
		"RatchetEvict":              true,
		"RunGate":                   true,
		"Apply":                     true,
		"Dream":                     true,
		"Reindex":                   true,
		"RebuildL0Index":            true,
		"SaveHarnessVersion":        true,
		"WriteRouteState":           true,
		"WriteRetroState":           true,
		"RunRetroPipeline":          true,
	}
	var c15Files []string
	for _, pkgDir := range []string{"search", "datarsi", "harness"} {
		if matches, _ := filepath.Glob(filepath.Join(root, "internal", pkgDir, "*.go")); len(matches) > 0 {
			for _, sf := range matches {
				if !strings.HasSuffix(sf, "_test.go") {
					c15Files = append(c15Files, sf)
				}
			}
		}
	}
	gateFile := filepath.Join(root, "internal", "rsi", "gate.go")
	if fileExists(gateFile) {
		c15Files = append(c15Files, gateFile)
	}
	sort.Strings(c15Files)
	for _, fp := range c15Files {
		af, perr := parser.ParseFile(fset, fp, nil, 0)
		if perr != nil {
			continue
		}
		rel, _ := filepath.Rel(root, fp)
		rel = filepath.ToSlash(rel)
		ast.Inspect(af, func(n ast.Node) bool {
			as, ok := n.(*ast.AssignStmt)
			if !ok || len(as.Rhs) != 1 || len(as.Lhs) == 0 {
				return true
			}
			lastLHS, isIdent := as.Lhs[len(as.Lhs)-1].(*ast.Ident)
			if !isIdent || lastLHS.Name != "_" {
				return true
			}
			ce, isCall := as.Rhs[0].(*ast.CallExpr)
			if !isCall {
				return true
			}
			callName := ""
			switch fn := ce.Fun.(type) {
			case *ast.Ident:
				callName = fn.Name
			case *ast.SelectorExpr:
				if fn.Sel != nil {
					callName = fn.Sel.Name
				}
			}
			if guardedCalls[callName] {
				pos := fset.Position(as.Pos())
				fmt.Printf("FAIL [C15 no-silent-rsi-error-drop] %s:%d discards error return of %s into '_'; handle error or record engine friction\n",
					rel, pos.Line, callName)
				c15Bad++
			}
			return true
		})
	}
	if c15Bad == 0 {
		fmt.Println("PASS [C15 no-silent-rsi-error-drop]")
	}
	fails += c15Bad

	return fails
}

// runMCPParityCheck enforces C16:
//   - C16a: Every tool registered in internal/tools/builtin.go NewBuiltinRegistry must be delegated by internal/mcp
//     (zero dead or shadowed duplicate registrations).
//   - C16b: Every json:"<arg>" field decoded in an internal/mcp handler must appear in that tool's inputSchema.properties
//     so validateToolArgs never rejects valid handler parameters.
//   - C16c: A registered tool that a CLI command reports as used must reach the registry from the CLI as well
//     (see cliToolBypasses).
func runMCPParityCheck(root string) int {
	builtinPath := filepath.Join(root, "internal", "tools", "builtin.go")
	toolDefsPath := filepath.Join(root, "internal", "mcp", "tool_defs.go")
	mcpDir := filepath.Join(root, "internal", "mcp")
	if !fileExists(builtinPath) || !fileExists(toolDefsPath) {
		fmt.Println("PASS [C16 mcp-builtin-schema-parity] (skipped: files absent)")
		return 0
	}
	fset := token.NewFileSet()
	bad := 0

	// C16a: Tools registered in internal/tools/builtin.go must be dispatched via sharedToolRegistry/toolShared in internal/mcp.
	mcpCombined := ""
	if entries, err := os.ReadDir(mcpDir); err == nil {
		var sb strings.Builder
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
				continue
			}
			if b, rerr := os.ReadFile(filepath.Join(mcpDir, ent.Name())); rerr == nil {
				sb.Write(b)
				sb.WriteByte('\n')
			}
		}
		mcpCombined = sb.String()
	}
	// C16a: Tools registered across internal/tools/*.go must be delegated in internal/mcp.
	toolsDir := filepath.Join(root, "internal", "tools")
	toolsSchemaCount := 0
	if entries, err := os.ReadDir(toolsDir); err == nil {
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
				continue
			}
			tf, perr := parser.ParseFile(fset, filepath.Join(toolsDir, ent.Name()), nil, 0)
			if perr != nil {
				continue
			}
			// Collect local property maps (e.g. lintProps := map[string]any{...} and lintProps["path"] = ...)
			localPropVars := map[string]map[string]bool{}
			ast.Inspect(tf, func(n ast.Node) bool {
				switch x := n.(type) {
				case *ast.AssignStmt:
					if len(x.Lhs) == 1 && len(x.Rhs) == 1 {
						switch lhs := x.Lhs[0].(type) {
						case *ast.Ident:
							if cl, ok := x.Rhs[0].(*ast.CompositeLit); ok {
								pm := localPropVars[lhs.Name]
								if pm == nil {
									pm = map[string]bool{}
								}
								for _, elt := range cl.Elts {
									if kv, ok := elt.(*ast.KeyValueExpr); ok {
										if kl, ok := kv.Key.(*ast.BasicLit); ok && kl.Kind == token.STRING {
											if k, uerr := strconv.Unquote(kl.Value); uerr == nil && k != "" {
												pm[k] = true
											}
										}
									}
								}
								if len(pm) > 0 {
									localPropVars[lhs.Name] = pm
								}
							}
						case *ast.IndexExpr:
							if id, ok := lhs.X.(*ast.Ident); ok {
								if kl, ok := lhs.Index.(*ast.BasicLit); ok && kl.Kind == token.STRING {
									if k, uerr := strconv.Unquote(kl.Value); uerr == nil && k != "" {
										if localPropVars[id.Name] == nil {
											localPropVars[id.Name] = map[string]bool{}
										}
										localPropVars[id.Name][k] = true
									}
								}
							}
						}
					}
				}
				return true
			})

			ast.Inspect(tf, func(n ast.Node) bool {
				// Check ToolDef{Name: "..."} MCP delegation parity (skip campaign_* which are dispatched via campaignRegistry).
				if cl, ok := n.(*ast.CompositeLit); ok {
					if id, ok := cl.Type.(*ast.Ident); ok && id.Name == "ToolDef" {
						for _, elt := range cl.Elts {
							kv, ok := elt.(*ast.KeyValueExpr)
							if !ok {
								continue
							}
							if kid, ok := kv.Key.(*ast.Ident); ok && kid.Name == "Name" {
								if bl, ok := kv.Value.(*ast.BasicLit); ok && bl.Kind == token.STRING {
									tname, _ := strconv.Unquote(bl.Value)
									if tname != "" && !strings.HasPrefix(tname, "campaign_") && !strings.Contains(mcpCombined, `"`+tname+`"`) {
										fmt.Printf("FAIL [C16 mcp-builtin-schema-parity] tool %q registered in internal/tools/%s is never delegated in internal/mcp/\n", tname, ent.Name())
										bad++
									}
								}
							}
						}
					}
				}
				// Check reg.Register(ToolDef{...}, func(...) { var args struct { ... } }) schema parity.
				ce, ok := n.(*ast.CallExpr)
				if !ok || len(ce.Args) != 2 {
					return true
				}
				sel, ok := ce.Fun.(*ast.SelectorExpr)
				if !ok || sel.Sel == nil || sel.Sel.Name != "Register" {
					return true
				}
				defLit, ok := ce.Args[0].(*ast.CompositeLit)
				if !ok {
					return true
				}
				handlerLit, ok := ce.Args[1].(*ast.FuncLit)
				if !ok || handlerLit.Body == nil {
					return true
				}
				tname := ""
				var declaredProps map[string]bool
				for _, elt := range defLit.Elts {
					kv, ok := elt.(*ast.KeyValueExpr)
					if !ok {
						continue
					}
					kid, ok := kv.Key.(*ast.Ident)
					if !ok {
						continue
					}
					switch kid.Name {
					case "Name":
						if bl, ok := kv.Value.(*ast.BasicLit); ok && bl.Kind == token.STRING {
							tname, _ = strconv.Unquote(bl.Value)
						}
					case "Parameters":
						if pl, ok := kv.Value.(*ast.CompositeLit); ok {
							for _, pelt := range pl.Elts {
								pkv, ok := pelt.(*ast.KeyValueExpr)
								if !ok {
									continue
								}
								pkl, ok := pkv.Key.(*ast.BasicLit)
								if !ok || pkl.Kind != token.STRING {
									continue
								}
								if pk, _ := strconv.Unquote(pkl.Value); pk == "properties" {
									switch pv := pkv.Value.(type) {
									case *ast.CompositeLit:
										declaredProps = map[string]bool{}
										for _, felt := range pv.Elts {
											if fkv, ok := felt.(*ast.KeyValueExpr); ok {
												if fkl, ok := fkv.Key.(*ast.BasicLit); ok && fkl.Kind == token.STRING {
													if fk, _ := strconv.Unquote(fkl.Value); fk != "" {
														declaredProps[fk] = true
													}
												}
											}
										}
									case *ast.Ident:
										declaredProps = localPropVars[pv.Name]
									}
								}
							}
						}
					}
				}
				if tname == "" || declaredProps == nil {
					return true
				}
				toolsSchemaCount++
				ast.Inspect(handlerLit.Body, func(hn ast.Node) bool {
					vs, ok := hn.(*ast.ValueSpec)
					if !ok {
						return true
					}
					isArgs := false
					for _, nm := range vs.Names {
						if nm.Name == "args" {
							isArgs = true
							break
						}
					}
					if !isArgs {
						return true
					}
					st, ok := vs.Type.(*ast.StructType)
					if !ok || st.Fields == nil {
						return true
					}
					for _, fl := range st.Fields.List {
						if fl.Tag == nil {
							continue
						}
						tagVal, _ := strconv.Unquote(fl.Tag.Value)
						jm := jsonTagRe.FindStringSubmatch(tagVal)
						if jm == nil || jm[1] == "" || jm[1] == "-" {
							continue
						}
						if !declaredProps[jm[1]] {
							fmt.Printf("FAIL [C16 mcp-builtin-schema-parity] internal/tools/%s decodes arg %q missing from ToolDef.Parameters.properties of tool %q\n",
								ent.Name(), jm[1], tname)
							bad++
						}
					}
					return true
				})
				return true
			})
		}
	}

	// C16b: Parse inputSchema.properties from tool_defs.go and compare against handler args struct json tags.
	schemaProps := map[string]map[string]bool{}
	if df, perr := parser.ParseFile(fset, toolDefsPath, nil, 0); perr == nil {
		ast.Inspect(df, func(n ast.Node) bool {
			cl, ok := n.(*ast.CompositeLit)
			if !ok {
				return true
			}
			tname := ""
			var propsLit *ast.CompositeLit
			for _, elt := range cl.Elts {
				kv, ok := elt.(*ast.KeyValueExpr)
				if !ok {
					continue
				}
				kl, ok := kv.Key.(*ast.BasicLit)
				if !ok || kl.Kind != token.STRING {
					continue
				}
				k, _ := strconv.Unquote(kl.Value)
				switch k {
				case "name":
					if vl, ok := kv.Value.(*ast.BasicLit); ok && vl.Kind == token.STRING {
						tname, _ = strconv.Unquote(vl.Value)
					}
				case "inputSchema":
					if isl, ok := kv.Value.(*ast.CompositeLit); ok {
						for _, ielt := range isl.Elts {
							ikv, ok := ielt.(*ast.KeyValueExpr)
							if !ok {
								continue
							}
							if ikl, ok := ikv.Key.(*ast.BasicLit); ok && ikl.Kind == token.STRING {
								if ik, _ := strconv.Unquote(ikl.Value); ik == "properties" {
									if pl, ok := ikv.Value.(*ast.CompositeLit); ok {
										propsLit = pl
									}
								}
							}
						}
					}
				}
			}
			if tname != "" && propsLit != nil {
				pm := map[string]bool{}
				for _, pelt := range propsLit.Elts {
					pkv, ok := pelt.(*ast.KeyValueExpr)
					if !ok {
						continue
					}
					if pkl, ok := pkv.Key.(*ast.BasicLit); ok && pkl.Kind == token.STRING {
						if pk, _ := strconv.Unquote(pkl.Value); pk != "" {
							pm[pk] = true
						}
					}
				}
				schemaProps[tname] = pm
			}
			return true
		})
	}

	// Map handler function name -> MCP tool name from server.go callTool switch.
	fnToTool := map[string]string{}
	if sf, perr := parser.ParseFile(fset, filepath.Join(mcpDir, "server.go"), nil, 0); perr == nil {
		for _, decl := range sf.Decls {
			fd, ok := decl.(*ast.FuncDecl)
			if !ok || fd.Name == nil || fd.Name.Name != "callTool" || fd.Body == nil {
				continue
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				cc, ok := n.(*ast.CaseClause)
				if !ok || len(cc.List) == 0 {
					return true
				}
				var caseNames []string
				for _, expr := range cc.List {
					if bl, ok := expr.(*ast.BasicLit); ok && bl.Kind == token.STRING {
						if nm, uerr := strconv.Unquote(bl.Value); uerr == nil && nm != "" {
							caseNames = append(caseNames, nm)
						}
					}
				}
				if len(caseNames) == 0 {
					return true
				}
				for _, st := range cc.Body {
					rs, ok := st.(*ast.ReturnStmt)
					if !ok || len(rs.Results) != 1 {
						continue
					}
					if ce, ok := rs.Results[0].(*ast.CallExpr); ok {
						if sel, ok := ce.Fun.(*ast.SelectorExpr); ok && sel.Sel != nil {
							if len(caseNames) == 1 {
								fnToTool[sel.Sel.Name] = caseNames[0]
							}
							if sel.Sel.Name != "toolShared" {
								fmt.Printf("FAIL [C16 mcp-builtin-schema-parity] internal/mcp/server.go callTool case %v calls %s instead of delegating via toolShared to internal/tools\n",
									caseNames, sel.Sel.Name)
								bad++
							}
						}
					}
				}
				return true
			})
		}
	}

	if entries, err := os.ReadDir(mcpDir); err == nil {
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasPrefix(ent.Name(), "handlers_") || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
				continue
			}
			fmt.Printf("FAIL [C16 mcp-builtin-schema-parity] internal/mcp/%s defines private MCP handler business logic; register all tools in internal/tools/\n", ent.Name())
			bad++
			hf, perr := parser.ParseFile(fset, filepath.Join(mcpDir, ent.Name()), nil, 0)
			if perr != nil {
				continue
			}
			for _, decl := range hf.Decls {
				fd, ok := decl.(*ast.FuncDecl)
				if !ok || fd.Name == nil || fd.Body == nil {
					continue
				}
				tname := fnToTool[fd.Name.Name]
				props := schemaProps[tname]
				if tname == "" || props == nil {
					continue
				}
				checkStruct := func(st *ast.StructType) {
					if st == nil || st.Fields == nil {
						return
					}
					for _, fl := range st.Fields.List {
						if fl.Tag == nil {
							continue
						}
						tagVal, _ := strconv.Unquote(fl.Tag.Value)
						jm := jsonTagRe.FindStringSubmatch(tagVal)
						if jm == nil || jm[1] == "" || jm[1] == "-" {
							continue
						}
						argName := jm[1]
						if !props[argName] {
							fmt.Printf("FAIL [C16 mcp-builtin-schema-parity] %s.%s decodes arg %q missing from inputSchema.properties of tool %q\n",
								ent.Name(), fd.Name.Name, argName, tname)
							bad++
						}
					}
				}
				ast.Inspect(fd.Body, func(n ast.Node) bool {
					switch x := n.(type) {
					case *ast.TypeSpec:
						if x.Name != nil && x.Name.Name == "args" {
							if st, ok := x.Type.(*ast.StructType); ok {
								checkStruct(st)
							}
						}
					case *ast.ValueSpec:
						hasArgs := false
						for _, nm := range x.Names {
							if nm.Name == "args" {
								hasArgs = true
								break
							}
						}
						if hasArgs {
							if st, ok := x.Type.(*ast.StructType); ok {
								checkStruct(st)
							}
						}
					}
					return true
				})
			}
		}
	}

	for _, name := range cliToolBypasses(root) {
		fmt.Printf("FAIL [C16 mcp-builtin-schema-parity] cmd/ reports use of tool %q but never passes it to Registry.Dispatch; the CLI has a second implementation\n", name)
		bad++
	}

	if bad == 0 {
		fmt.Printf("PASS [C16 mcp-builtin-schema-parity] (%d unified tool schema(s) verified)\n", len(schemaProps)+toolsSchemaCount)
	}
	return bad
}

var (
	jsonTagRe     = regexp.MustCompile(`json:"([^",]+)`)
	rustIpcArmRe  = regexp.MustCompile(`(?m)^\s*"([a-z][a-z0-9_-]*)"\s*=>`)
	rustArchFldRe = regexp.MustCompile(`(?m)^\s*pub\s+([a-z][a-z0-9_]*)\s*:`)
)

// runGoRustParityCheck enforces C17:
//   - C17a: Go internal/verify Call("<op>", ...) opcodes and Rust crates/karsi-core/src/ipc.rs match arms must match bi-directionally.
//   - C17b: Go internal/verify ArchSpec JSON fields and Rust crates/karsi-core/src/profiler.rs ArchSpec fields must match bi-directionally.
func runGoRustParityCheck(root string) int {
	ipcPath := filepath.Join(root, "crates", "karsi-core", "src", "ipc.rs")
	verifyDir := filepath.Join(root, "internal", "verify")
	if !fileExists(ipcPath) || !dirExists(verifyDir) {
		fmt.Println("PASS [C17 go-rust-ipc-archspec-parity] (skipped: Rust/verify absent)")
		return 0
	}
	bad := 0
	fset := token.NewFileSet()

	// C17a: IPC opcodes.
	rustOps := map[string]bool{}
	if raw, err := os.ReadFile(ipcPath); err == nil {
		for _, m := range rustIpcArmRe.FindAllStringSubmatch(string(raw), -1) {
			rustOps[m[1]] = true
		}
	}
	goOps := map[string]bool{}
	if entries, err := os.ReadDir(verifyDir); err == nil {
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
				continue
			}
			af, perr := parser.ParseFile(fset, filepath.Join(verifyDir, ent.Name()), nil, 0)
			if perr != nil {
				continue
			}
			ast.Inspect(af, func(n ast.Node) bool {
				ce, ok := n.(*ast.CallExpr)
				if !ok || len(ce.Args) < 1 {
					return true
				}
				sel, ok := ce.Fun.(*ast.SelectorExpr)
				if !ok || sel.Sel == nil || sel.Sel.Name != "Call" {
					return true
				}
				if bl, ok := ce.Args[0].(*ast.BasicLit); ok && bl.Kind == token.STRING {
					if op, uerr := strconv.Unquote(bl.Value); uerr == nil && op != "" {
						goOps[op] = true
					}
				}
				return true
			})
		}
	}
	for op := range goOps {
		if !rustOps[op] {
			fmt.Printf("FAIL [C17 go-rust-ipc-archspec-parity] Go internal/verify calls IPC op %q missing from crates/karsi-core/src/ipc.rs\n", op)
			bad++
		}
	}
	for op := range rustOps {
		if !goOps[op] {
			fmt.Printf("FAIL [C17 go-rust-ipc-archspec-parity] Rust ipc.rs exposes IPC op %q with 0 Go callers in internal/verify/\n", op)
			bad++
		}
	}

	// C17b: Shared Go <-> Rust IPC struct fields (all matching struct names).
	goStructs := map[string]map[string]bool{}
	if entries, err := os.ReadDir(verifyDir); err == nil {
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
				continue
			}
			af, perr := parser.ParseFile(fset, filepath.Join(verifyDir, ent.Name()), nil, 0)
			if perr != nil {
				continue
			}
			ast.Inspect(af, func(n ast.Node) bool {
				ts, ok := n.(*ast.TypeSpec)
				if !ok || ts.Name == nil {
					return true
				}
				st, ok := ts.Type.(*ast.StructType)
				if !ok || st.Fields == nil {
					return true
				}
				flds := map[string]bool{}
				for _, fl := range st.Fields.List {
					if fl.Tag == nil {
						continue
					}
					tagVal, _ := strconv.Unquote(fl.Tag.Value)
					if jm := jsonTagRe.FindStringSubmatch(tagVal); jm != nil && jm[1] != "-" {
						flds[jm[1]] = true
					}
				}
				if len(flds) > 0 {
					goStructs[ts.Name.Name] = flds
				}
				return false
			})
		}
	}
	rsSrcDir := filepath.Join(root, "crates", "karsi-core", "src")
	rsStructHeaderRe := regexp.MustCompile(`pub\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{`)
	rsSerdeRenameRe := regexp.MustCompile(`#\[serde\([^)]*rename\s*=\s*"([^"]+)"`)
	rsStructs := map[string]map[string]bool{}
	_ = filepath.WalkDir(rsSrcDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(d.Name(), ".rs") || d.Name() == "tests.rs" || d.Name() == "selftest.rs" {
			return nil
		}
		raw, rerr := os.ReadFile(path)
		if rerr != nil {
			return nil
		}
		txt := string(raw)
		for _, loc := range rsStructHeaderRe.FindAllStringSubmatchIndex(txt, -1) {
			name := txt[loc[2]:loc[3]]
			block := txt[loc[1]:]
			if end := strings.Index(block, "\n}"); end >= 0 {
				block = block[:end]
			}
			flds := map[string]bool{}
			pendingRename := ""
			for _, line := range strings.Split(block, "\n") {
				tr := strings.TrimSpace(line)
				if rm := rsSerdeRenameRe.FindStringSubmatch(tr); rm != nil {
					pendingRename = rm[1]
					continue
				}
				if strings.HasPrefix(tr, "#[") || tr == "" || strings.HasPrefix(tr, "//") {
					continue
				}
				if fm := rustArchFldRe.FindStringSubmatch(line); fm != nil {
					fname := fm[1]
					if pendingRename != "" {
						fname = pendingRename
						pendingRename = ""
					}
					flds[fname] = true
				} else {
					pendingRename = ""
				}
			}
			if len(flds) > 0 {
				rsStructs[name] = flds
			}
		}
		return nil
	})
	// Outer Go-only fields attached after Rust returns the report.
	goOuterAllow := map[string]map[string]bool{
		"ProfileAnalysisReport": {
			"stage_trace": true,
			"episode_id":  true,
		},
	}
	sharedNames := make([]string, 0)
	for name := range goStructs {
		if _, ok := rsStructs[name]; ok {
			sharedNames = append(sharedNames, name)
		}
	}
	sort.Strings(sharedNames)
	for _, name := range sharedNames {
		gf, rf := goStructs[name], rsStructs[name]
		allow := goOuterAllow[name]
		for _, f := range keysOfMap(gf) {
			if !rf[f] && !allow[f] {
				fmt.Printf("FAIL [C17 go-rust-ipc-archspec-parity] Go %s field %q missing in Rust crates/karsi-core/src/\n", name, f)
				bad++
			}
		}
		for _, f := range keysOfMap(rf) {
			if !gf[f] {
				fmt.Printf("FAIL [C17 go-rust-ipc-archspec-parity] Rust %s field %q missing in Go internal/verify/\n", name, f)
				bad++
			}
		}
	}

	if bad == 0 {
		fmt.Printf("PASS [C17 go-rust-ipc-archspec-parity] (%d IPC op(s), %d shared struct(s) aligned)\n", len(goOps), len(sharedNames))
	}
	return bad
}

func keysOfMap(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// runBlobAndRouterParityCheck enforces C19:
//   - C19a: Prohibit raw episode blob filename literals ("control.src", "control_src", etc.) outside
//     internal/memory/store.go const declarations; callers must use memory.Blob* constants.
//   - C19b: Every PythonRouterResult{...} composite literal in internal/search/ setting Source must
//     also set ExpectedGeomean (or route through newBucketRouterResult).
func runBlobAndRouterParityCheck(root string) int {
	bad := 0
	fset := token.NewFileSet()
	bannedBlobs := map[string]bool{
		"control.src":   true,
		"control_src":   true,
		"candidate.src": true,
		"candidate_src": true,
		"change.diff":   true,
		"trace.log":     true,
		"profile.raw":   true,
	}

	// C19a: Scan all non-test Go files under internal/ and cmd/.
	for _, top := range []string{"internal", "cmd"} {
		base := filepath.Join(root, top)
		if !dirExists(base) {
			continue
		}
		_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			rel, _ := filepath.Rel(root, path)
			rel = filepath.ToSlash(rel)
			af, perr := parser.ParseFile(fset, path, nil, 0)
			if perr != nil {
				return nil
			}
			constSpecs := map[*ast.BasicLit]bool{}
			if rel == "internal/memory/store.go" {
				for _, decl := range af.Decls {
					gd, ok := decl.(*ast.GenDecl)
					if !ok || gd.Tok != token.CONST {
						continue
					}
					for _, sp := range gd.Specs {
						vs, ok := sp.(*ast.ValueSpec)
						if !ok {
							continue
						}
						for _, val := range vs.Values {
							if bl, ok := val.(*ast.BasicLit); ok && bl.Kind == token.STRING {
								constSpecs[bl] = true
							}
						}
					}
				}
			}
			ast.Inspect(af, func(n ast.Node) bool {
				bl, ok := n.(*ast.BasicLit)
				if !ok || bl.Kind != token.STRING || constSpecs[bl] {
					return true
				}
				val, uerr := strconv.Unquote(bl.Value)
				if uerr == nil && bannedBlobs[val] {
					pos := fset.Position(bl.Pos())
					fmt.Printf("FAIL [C19 memory-blob-and-router-closure] %s:%d uses raw blob filename %q; reuse memory.Blob* constants\n",
						rel, pos.Line, val)
					bad++
				}
				return true
			})
			return nil
		})
	}

	// C19b: Every PythonRouterResult{Source: ...} literal in internal/synth or internal/search must also set ExpectedGeomean.
	for _, routerDir := range []string{
		filepath.Join(root, "internal", "synth"),
		filepath.Join(root, "internal", "search"),
	} {
		entries, err := os.ReadDir(routerDir)
		if err != nil {
			continue
		}
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
				continue
			}
			fp := filepath.Join(routerDir, ent.Name())
			af, perr := parser.ParseFile(fset, fp, nil, 0)
			if perr != nil {
				continue
			}
			rel, _ := filepath.Rel(root, fp)
			rel = filepath.ToSlash(rel)
			ast.Inspect(af, func(n ast.Node) bool {
				cl, ok := n.(*ast.CompositeLit)
				if !ok {
					return true
				}
				id, ok := cl.Type.(*ast.Ident)
				if !ok || id.Name != "PythonRouterResult" {
					return true
				}
				hasSource, hasExpected := false, false
				for _, elt := range cl.Elts {
					kv, ok := elt.(*ast.KeyValueExpr)
					if !ok {
						continue
					}
					if kid, ok := kv.Key.(*ast.Ident); ok {
						switch kid.Name {
						case "Source":
							hasSource = true
						case "ExpectedGeomean":
							hasExpected = true
						}
					}
				}
				if hasSource && !hasExpected {
					pos := fset.Position(cl.Pos())
					fmt.Printf("FAIL [C19 memory-blob-and-router-closure] %s:%d constructs PythonRouterResult{Source: ...} without ExpectedGeomean; use newBucketRouterResult\n",
						rel, pos.Line)
					bad++
				}
				return true
			})
		}
	}

	if bad == 0 {
		fmt.Println("PASS [C19 memory-blob-and-router-closure]")
	}
	return bad
}

// runStorageTopologyCheck enforces C21:
//   - .gitignore must never contain `!.karsi` exceptions (keeping .karsi/ 100% untracked runtime state),
//     and legacy docs/kb-evidence.jsonl must not reappear outside kb/evidence.jsonl.
//   - Non-test Go files outside internal/store/paths.go must never build canonical storage filenames
//     ("enforcers.json", "verifier_rules.json", "ratchet_pool.json", "ratchet_evicted.json",
//     "campaigns.db", "kb-evidence.jsonl") via ad-hoc filepath.Join literals.
//   - Outside internal/store, no value may be the literal ".karsi": it ignores --root and KARSI_ROOT. A map key
//     is allowed, because lists of directories to skip use the name and not the location.
func runStorageTopologyCheck(root string) int {
	bad := 0
	if rawGI, err := os.ReadFile(filepath.Join(root, ".gitignore")); err == nil {
		for idx, ln := range strings.Split(string(rawGI), "\n") {
			trimmed := strings.TrimSpace(ln)
			if strings.HasPrefix(trimmed, "!.karsi") {
				fmt.Printf("FAIL [C21 storage-topology-closure] .gitignore:%d re-introduces tracked runtime exception %q; keep .karsi/ strictly untracked\n", idx+1, trimmed)
				bad++
			}
		}
	}
	if _, err := os.Stat(filepath.Join(root, "docs", "kb-evidence.jsonl")); err == nil {
		fmt.Println("FAIL [C21 storage-topology-closure] docs/kb-evidence.jsonl exists outside kb/; store KB evidence solely in kb/evidence.jsonl via store.KBEvidencePath")
		bad++
	}

	protectedFiles := map[string]string{
		"enforcers.json":        "store.EnforcersPath / store.ResolveEnforcersPath",
		"verifier_rules.json":   "store.VerifierRulesPath / store.VerifierRulesPathInDir",
		"ratchet_pool.json":     "store.RatchetPoolPath",
		"ratchet_evicted.json":  "store.RatchetEvictedPath",
		"campaigns.db":          "store.CampaignsDBPath",
		"kb-evidence.jsonl":     "store.KBEvidencePath",
		"usage_stats.json":      "store.MemoryUsageStatsPath",
		"dream_watermarks.json": "store.DreamWatermarksPath",
		"consolidate.lock":      "store.DreamConsolidateLockPath",
		"rsi-state":             "store.RSIDir",
	}

	fset := token.NewFileSet()
	for _, sub := range []string{"internal", "cmd"} {
		base := filepath.Join(root, sub)
		if !dirExists(base) {
			continue
		}
		_ = filepath.WalkDir(base, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			rel, _ := filepath.Rel(root, path)
			rel = filepath.ToSlash(rel)
			if rel == "internal/store/paths.go" {
				return nil
			}
			af, perr := parser.ParseFile(fset, path, nil, 0)
			if perr != nil {
				return nil
			}
			mapKeys := make(map[ast.Expr]bool)
			ast.Inspect(af, func(n ast.Node) bool {
				if kv, ok := n.(*ast.KeyValueExpr); ok {
					mapKeys[kv.Key] = true
				}
				if bl, ok := n.(*ast.BasicLit); ok && bl.Value == `".karsi"` && !mapKeys[bl] && !strings.HasPrefix(rel, "internal/store/") {
					fmt.Printf("FAIL [C21 storage-topology-closure] %s:%d literal \".karsi\" ignores --root and KARSI_ROOT; use store.ResolveRoot\n",
						rel, fset.Position(bl.Pos()).Line)
					bad++
				}
				ce, ok := n.(*ast.CallExpr)
				if !ok {
					return true
				}
				sel, ok := ce.Fun.(*ast.SelectorExpr)
				if !ok || sel.Sel == nil || sel.Sel.Name != "Join" || len(ce.Args) < 2 {
					return true
				}
				last, ok := ce.Args[len(ce.Args)-1].(*ast.BasicLit)
				if !ok || last.Kind != token.STRING {
					return true
				}
				lit, uerr := strconv.Unquote(last.Value)
				if uerr != nil {
					return true
				}
				if helper, banned := protectedFiles[lit]; banned {
					pos := fset.Position(ce.Pos())
					fmt.Printf("FAIL [C21 storage-topology-closure] %s:%d ad-hoc filepath.Join(..., %q) bypasses canonical registry; use %s\n",
						rel, pos.Line, lit, helper)
					bad++
				}
				return true
			})
			return nil
		})
	}

	if bad == 0 {
		fmt.Println("PASS [C21 storage-topology-closure]")
	}
	return bad
}

// cliToolBypasses lists the tools of internal/tools that code in cmd/ records as used (a call to a function named
// observe...) but never hands to Registry.Dispatch, directly or through a function of cmd/ that calls it.
func cliToolBypasses(root string) []string {
	fset := token.NewFileSet()
	parseDir := func(dir string) (files []*ast.File) {
		_ = filepath.WalkDir(filepath.Join(root, dir), func(p string, d os.DirEntry, err error) error {
			if err == nil && !d.IsDir() && strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") {
				if f, perr := parser.ParseFile(fset, p, nil, 0); perr == nil {
					files = append(files, f)
				}
			}
			return nil
		})
		return files
	}
	literal := func(e ast.Expr) string {
		if bl, ok := e.(*ast.BasicLit); ok && bl.Kind == token.STRING {
			v, _ := strconv.Unquote(bl.Value)
			return v
		}
		return ""
	}
	callee := func(c *ast.CallExpr) string {
		switch f := c.Fun.(type) {
		case *ast.Ident:
			return f.Name
		case *ast.SelectorExpr:
			return f.Sel.Name
		}
		return ""
	}

	registered := map[string]bool{}
	for _, f := range parseDir(filepath.Join("internal", "tools")) {
		ast.Inspect(f, func(n ast.Node) bool {
			cl, ok := n.(*ast.CompositeLit)
			if !ok {
				return true
			}
			if id, ok := cl.Type.(*ast.Ident); !ok || id.Name != "ToolDef" {
				return true
			}
			for _, el := range cl.Elts {
				if kv, ok := el.(*ast.KeyValueExpr); ok {
					if id, ok := kv.Key.(*ast.Ident); ok && id.Name == "Name" {
						registered[literal(kv.Value)] = true
					}
				}
			}
			return true
		})
	}

	cmdFiles := parseDir("cmd")
	dispatchers := map[string]bool{"Dispatch": true}
	for grew := true; grew; {
		grew = false
		for _, f := range cmdFiles {
			for _, d := range f.Decls {
				fd, ok := d.(*ast.FuncDecl)
				if !ok || fd.Body == nil || dispatchers[fd.Name.Name] {
					continue
				}
				ast.Inspect(fd.Body, func(n ast.Node) bool {
					// Only a function that forwards its own parameter as the tool name is a dispatcher. A command
					// that dispatches one fixed tool is not.
					if c, ok := n.(*ast.CallExpr); ok && dispatchers[callee(c)] && !dispatchers[fd.Name.Name] {
						for _, a := range c.Args {
							if id, ok := a.(*ast.Ident); ok && isStringParam(fd, id.Name) {
								dispatchers[fd.Name.Name] = true
								grew = true
							}
						}
					}
					return true
				})
			}
		}
	}
	observed, dispatched := map[string]bool{}, map[string]bool{}
	for _, f := range cmdFiles {
		ast.Inspect(f, func(n ast.Node) bool {
			c, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			name := callee(c)
			for _, a := range c.Args {
				tool := literal(a)
				if !registered[tool] {
					continue
				}
				if dispatchers[name] {
					dispatched[tool] = true
				} else if strings.HasPrefix(strings.ToLower(name), "observe") {
					observed[tool] = true
				}
			}
			return true
		})
	}
	var out []string
	for tool := range observed {
		if !dispatched[tool] {
			out = append(out, tool)
		}
	}
	sort.Strings(out)
	return out
}

func isStringParam(fd *ast.FuncDecl, name string) bool {
	for _, p := range fd.Type.Params.List {
		if id, ok := p.Type.(*ast.Ident); ok && id.Name == "string" {
			for _, n := range p.Names {
				if n.Name == name {
					return true
				}
			}
		}
	}
	return false
}
