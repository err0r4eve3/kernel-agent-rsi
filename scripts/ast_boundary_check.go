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
	var checkPrimary bool
	var checkAuditChains bool
	flag.StringVar(&root, "root", ".", "repository root directory")
	flag.BoolVar(&checkTables, "tables", true, "run C8 SQLite table read/write closure check")
	flag.BoolVar(&checkExports, "exports", true, "run C9 zero-orphan-exports check")
	flag.BoolVar(&checkHints, "hints", true, "run C10 focused MCP <hint> tool reachability check")
	flag.BoolVar(&checkPrimary, "primary", true, "run C12 primary campaign entrypoint & surface/partition closure check")
	flag.BoolVar(&checkAuditChains, "audit-chains", true, "run C13-C15 persistent JSON R/W closure, JSON schema fidelity, and no-silent-RSI-error-drop checks")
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
	if checkPrimary {
		fails += runPrimaryEntrypointClosureCheck(absRoot)
	}
	if checkAuditChains {
		fails += runAuditChainGates(absRoot)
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

// runPrimaryEntrypointClosureCheck enforces C12: primary campaign execution path reachability,
// SurfaceSpec-to-launcher consumption, cross-campaign global scope partition closure, and
// prohibition of tautological markdown-header self-grading in synthesizeEvalTasksFromDB.
func runPrimaryEntrypointClosureCheck(root string) int {
	fset := token.NewFileSet()
	bad := 0
	checksRun := 0

	// C12a: Every AlwaysOn, HooksFile, and PolicyFile declared in DefaultKernelSurfaceSpec()
	// must be consumed by the live launcher/surface path (cmd_campaign_run.go + live_surface.go),
	// and cmd_campaign_run.go must invoke RenderCampaignPrompt rather than a disconnected string literal.
	surfaceFile := filepath.Join(root, "internal", "harness", "surface.go")
	launcherFile := filepath.Join(root, "cmd", "kernel-agent-rsi", "cmd_campaign_run.go")
	liveSurfaceFile := filepath.Join(root, "internal", "harness", "live_surface.go")
	if fileExists(surfaceFile) && fileExists(launcherFile) {
		checksRun++
		declaredFiles := extractDefaultSurfaceFiles(fset, surfaceFile)
		launcherCalls, launcherStrings := collectFileCallsAndStrings(fset, launcherFile)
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
				fmt.Printf("FAIL [C12 primary-entrypoint-closure] surface file %q declared in DefaultKernelSurfaceSpec (internal/harness/surface.go) is never consumed by cmd_campaign_run.go or internal/harness/live_surface.go\n", df)
				bad++
			}
		}
	}

	// C12b: True AST call-graph BFS rooted strictly at exported (*CampaignService) methods in internal/search
	// (excluding sidecar cmd_rsi.go / flywheel.go AND uncalled dead functions inside internal/search).
	searchDir := filepath.Join(root, "internal", "search")
	campSvcFile := filepath.Join(searchDir, "campaign_service.go")
	if fileExists(campSvcFile) {
		checksRun++
		reachableCalls, searchIdents := computeCampaignServiceReachableCalls(fset, searchDir)
		requiredOnPrimary := []struct {
			sym   string
			owner string
		}{
			{"IngestCampaignLedger", "internal/datarsi (wire post-campaign ingestion from CampaignService)"},
			{"CurateOnline", "internal/datarsi (wire online curation from CampaignService)"},
			{"WarmStartCampaignPlaybook", "internal/datarsi (wire cross-campaign transfer from CampaignService.Start)"},
			{"LoadVerifierRules", "internal/harness (wire verifier_rules.json loading from CampaignService)"},
			{"RatchetEvict", "internal/rsi (wire active capacity & negative-contribution eviction from CampaignService)"},
			{"LoadRatchetFilter", "internal/kb (consume ratchet_pool.json / ratchet_evicted.json from CampaignService)"},
			{"ReviewStop", "internal/campaign (wire close-time stop review from CampaignService)"},
			{"RunGate", "internal/rsi (wire Dream -> RunGate -> Apply closure from CampaignService)"},
			{"Apply", "internal/rsi (wire Dream -> RunGate -> Apply closure from CampaignService)"},
		}
		for _, req := range requiredOnPrimary {
			if !reachableCalls[req.sym] {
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

func fileExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && !st.IsDir()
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

func computeCampaignServiceReachableCalls(fset *token.FileSet, searchDir string) (reachable map[string]bool, allIdents map[string]bool) {
	reachable = map[string]bool{}
	allIdents = map[string]bool{}
	adj := map[string]map[string]bool{}
	var seeds []string

	entries, _ := os.ReadDir(searchDir)
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".go") || strings.HasSuffix(ent.Name(), "_test.go") {
			continue
		}
		af, err := parser.ParseFile(fset, filepath.Join(searchDir, ent.Name()), nil, 0)
		if err != nil {
			continue
		}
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
			if adj[fname] == nil {
				adj[fname] = map[string]bool{}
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
					adj[fname][fn.Name] = true
				case *ast.SelectorExpr:
					if fn.Sel != nil {
						adj[fname][fn.Sel.Name] = true
					}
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
		for callee := range adj[cur] {
			reachable[callee] = true
			if _, isLocalFunc := adj[callee]; isLocalFunc && !visited[callee] {
				queue = append(queue, callee)
			}
		}
	}
	return reachable, allIdents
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

// runAuditChainGates enforces:
//   - C13: Persistent state JSON files written by RSI/campaign bridges (e.g. ratchet_pool.json, ratchet_evicted.json)
//     must have >=1 non-test production reader outside their writer function.
//   - C14: Gate retest & workload inspection parsers must consume real ScoreOutcome / WorkloadReport schemas
//     instead of dead anonymous structs reading non-existent fields (e.g. only `json:"gain_pct"` without ScoreOutcome).
//   - C15: Critical RSI/ledger bridge calls inside internal/search/campaign_rsi_bridge.go must not discard
//     error returns into blank `_` identifiers without recording engine friction.
func runAuditChainGates(root string) int {
	fset := token.NewFileSet()
	fails := 0

	// C13: Persistent state JSON R/W closure across non-test Go code.
	trackedFiles := []string{"ratchet_pool.json", "ratchet_evicted.json"}
	type fileRef struct {
		pkgFile string
		fnName  string
		hasRead bool
		hasWrit bool
	}
	refsByArtifact := map[string][]fileRef{}
	for _, sub := range []string{"internal", "cmd"} {
		base := filepath.Join(root, sub)
		if !fileExists(base) && !dirExists(base) {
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
					}
					return true
				})
				for _, art := range trackedFiles {
					mentioned := false
					for _, l := range lits {
						if l == art || strings.HasSuffix(l, "/"+art) {
							mentioned = true
							break
						}
					}
					if !mentioned {
						continue
					}
					isRead := calls["ReadFile"] || calls["Open"]
					isWrit := calls["WriteFile"] || calls["Rename"] || calls["OpenFile"] || calls["replaceFile"]
					refsByArtifact[art] = append(refsByArtifact[art], fileRef{
						pkgFile: rel,
						fnName:  fd.Name.Name,
						hasRead: isRead,
						hasWrit: isWrit,
					})
				}
			}
			return nil
		})
	}
	c13Bad := 0
	c13Checked := 0
	for _, art := range trackedFiles {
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
			fmt.Printf("FAIL [C13 persistent-json-rw-closure] %q is written in production (%v) but has 0 external non-test production readers; wire downstream consumption or remove dead state file\n",
				art, keysOfMap(writers))
			c13Bad++
		}
	}
	if c13Bad == 0 {
		fmt.Printf("PASS [C13 persistent-json-rw-closure] (%d state artifact(s) verified)\n", c13Checked)
	}
	fails += c13Bad

	// C14: JSON schema fidelity on eligibleForGateRetest (must decode real ScoreOutcome, not only dead gain_pct).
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

	// C15: Prohibit discarding errors (`_ = ...` or `_, _ = ...`) on core RSI/ledger calls in campaign_rsi_bridge.go.
	c15Bad := 0
	guardedCalls := map[string]bool{
		"IngestCampaignLedger":      true,
		"CurateOnline":              true,
		"EvolveVerifierRules":       true,
		"WarmStartCampaignPlaybook": true,
		"ApplyPlaybookDeltas":       true,
		"RatchetEvict":              true,
	}
	if fileExists(bridgePath) {
		af, perr := parser.ParseFile(fset, bridgePath, nil, 0)
		if perr == nil {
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
					fmt.Printf("FAIL [C15 no-silent-rsi-error-drop] internal/search/campaign_rsi_bridge.go:%d discards error return of %s into '_'; record engine friction instead\n",
						pos.Line, callName)
					c15Bad++
				}
				return true
			})
		}
	}
	if c15Bad == 0 {
		fmt.Println("PASS [C15 no-silent-rsi-error-drop]")
	}
	fails += c15Bad

	return fails
}

func dirExists(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

func keysOfMap(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
