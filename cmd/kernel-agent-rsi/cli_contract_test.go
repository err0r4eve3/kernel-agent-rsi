package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

type cliUsageIssue struct {
	Where   string
	Missing string
}

func (i cliUsageIssue) String() string {
	return fmt.Sprintf("%s omits %q", i.Where, i.Missing)
}

type subcmdSpec struct {
	TopCmd string
	File   string
	Funcs  []string
}

var cliSubcmdSpecs = []subcmdSpec{
	{TopCmd: "lint", File: "cmd_check.go", Funcs: []string{"cmdLint"}},
	{TopCmd: "diag", File: "cmd_check.go", Funcs: []string{"cmdDiag"}},
	{TopCmd: "memory", File: "cmd_memory.go", Funcs: []string{"cmdMemory", "memoryEpisodeCmd", "memoryAnalysisCmd"}},
	{TopCmd: "hw", File: "cmd_hw.go", Funcs: []string{"cmdHW"}},
	{TopCmd: "bench", File: "cmd_bench.go", Funcs: []string{"cmdBench"}},
	{TopCmd: "queue", File: "cmd_queue_rsi.go", Funcs: []string{"cmdQueue"}},
	{TopCmd: "rsi", File: "cmd_rsi.go", Funcs: []string{"cmdRSI"}},
	{TopCmd: "review", File: "cmd_ctl.go", Funcs: []string{"cmdReview"}},
	{TopCmd: "harness", File: "cmd_ctl.go", Funcs: []string{"cmdHarness"}},
	{TopCmd: "gateway", File: "cmd_ctl.go", Funcs: []string{"cmdGateway"}},
	{TopCmd: "campaign", File: "cmd_campaign.go", Funcs: []string{"cmdCampaign"}},
	{TopCmd: "kb", File: "cmd_tools.go", Funcs: []string{"cmdKB"}},
}

func parseDirFiles(t *testing.T, dir string) (*token.FileSet, map[string]*ast.File) {
	t.Helper()
	fset := token.NewFileSet()
	files := map[string]*ast.File{}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		files[name] = f
	}
	return fset, files
}

func findFunc(f *ast.File, name string) *ast.FuncDecl {
	if f == nil {
		return nil
	}
	for _, d := range f.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Name.Name == name {
			return fn
		}
	}
	return nil
}

func stringLitValue(expr ast.Expr) (string, bool) {
	lit, ok := expr.(*ast.BasicLit)
	if !ok || lit.Kind != token.STRING {
		return "", false
	}
	v, err := strconv.Unquote(lit.Value)
	return v, err == nil
}

func extractDispatchNames(fn *ast.FuncDecl, identName string) []string {
	if fn == nil || fn.Body == nil {
		return nil
	}
	seen := map[string]bool{}
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.SwitchStmt:
			id, ok := x.Tag.(*ast.Ident)
			if !ok || id.Name != identName {
				return true
			}
			for _, st := range x.Body.List {
				cc, ok := st.(*ast.CaseClause)
				if !ok {
					continue
				}
				for _, e := range cc.List {
					if v, ok := stringLitValue(e); ok {
						seen[v] = true
					}
				}
			}
		case *ast.IfStmt:
			bin, ok := x.Cond.(*ast.BinaryExpr)
			if !ok || bin.Op != token.EQL {
				return true
			}
			if id, ok := bin.X.(*ast.Ident); ok && id.Name == identName {
				if v, ok := stringLitValue(bin.Y); ok {
					seen[v] = true
				}
			} else if id, ok := bin.Y.(*ast.Ident); ok && id.Name == identName {
				if v, ok := stringLitValue(bin.X); ok {
					seen[v] = true
				}
			}
		}
		return true
	})
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func extractFuncUsageStrings(fn *ast.FuncDecl) string {
	if fn == nil || fn.Body == nil {
		return ""
	}
	var sb strings.Builder
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		if expr, ok := n.(ast.Expr); ok {
			if v, ok := stringLitValue(expr); ok {
				sb.WriteString(v)
				sb.WriteByte('\n')
			}
		}
		return true
	})
	return sb.String()
}

func usageLineForCmd(usageText, cmd string) string {
	prefix := "  " + cmd + " "
	for _, line := range strings.Split(usageText, "\n") {
		if strings.HasPrefix(line, prefix) {
			return line
		}
	}
	return ""
}

func tokenPresent(text, tok string) bool {
	// Match whole token bounded by non-identifier/non-hyphen chars.
	isWord := func(b byte) bool {
		return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '-' || b == '_'
	}
	start := 0
	for {
		idx := strings.Index(text[start:], tok)
		if idx < 0 {
			return false
		}
		pos := start + idx
		end := pos + len(tok)
		leftOK := pos == 0 || !isWord(text[pos-1])
		rightOK := end == len(text) || !isWord(text[end])
		if leftOK && rightOK {
			return true
		}
		start = pos + 1
	}
}

func auditCLIUsage(files map[string]*ast.File) []cliUsageIssue {
	var issues []cliUsageIssue
	mainFile := files["main.go"]
	if mainFile == nil {
		return []cliUsageIssue{{Where: "main.go", Missing: "file"}}
	}
	usageText := extractFuncUsageStrings(findFunc(mainFile, "usage"))
	entryFn := findFunc(mainFile, "dispatch")
	if entryFn == nil {
		entryFn = findFunc(mainFile, "main")
	}
	for _, cmd := range extractDispatchNames(entryFn, "cmd") {
		if cmd == "-h" || cmd == "--help" || cmd == "help" {
			continue
		}
		if usageLineForCmd(usageText, cmd) == "" {
			issues = append(issues, cliUsageIssue{Where: "usage()", Missing: cmd})
		}
	}
	for _, sp := range cliSubcmdSpecs {
		f := files[sp.File]
		if f == nil {
			continue
		}
		line := usageLineForCmd(usageText, sp.TopCmd)
		var localUsage strings.Builder
		subSet := map[string]bool{}
		for _, fnName := range sp.Funcs {
			fn := findFunc(f, fnName)
			if fn == nil {
				continue
			}
			for _, sub := range extractDispatchNames(fn, "sub") {
				subSet[sub] = true
			}
			// Collect local usage strings from the entry function (first in Funcs).
			if fnName == sp.Funcs[0] {
				ast.Inspect(fn.Body, func(n ast.Node) bool {
					if lit, ok := n.(*ast.BasicLit); ok && lit.Kind == token.STRING {
						if v, err := strconv.Unquote(lit.Value); err == nil && strings.Contains(v, "usage: "+sp.TopCmd+" ") {
							localUsage.WriteString(v)
							localUsage.WriteByte('\n')
						}
					}
					return true
				})
			}
		}
		subs := make([]string, 0, len(subSet))
		for s := range subSet {
			subs = append(subs, s)
		}
		sort.Strings(subs)
		localText := localUsage.String()
		for _, sub := range subs {
			if !tokenPresent(line, sub) {
				issues = append(issues, cliUsageIssue{Where: "usage() " + sp.TopCmd, Missing: sub})
			}
			if localText != "" && !tokenPresent(localText, sub) {
				issues = append(issues, cliUsageIssue{Where: sp.File + " usage: " + sp.TopCmd, Missing: sub})
			}
		}
	}
	return issues
}

func TestEveryCLICommandAndSubcommandDocumentedInUsage(t *testing.T) {
	_, files := parseDirFiles(t, ".")
	if issues := auditCLIUsage(files); len(issues) > 0 {
		for _, iss := range issues {
			t.Errorf("CLI usage drift: %s", iss)
		}
	}
}

func TestCLIFlagCountBounded(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	total := 0
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		af, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		ast.Inspect(af, func(n ast.Node) bool {
			ce, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := ce.Fun.(*ast.SelectorExpr)
			if !ok || sel.Sel == nil {
				return true
			}
			switch sel.Sel.Name {
			case "String", "StringVar", "Int", "IntVar", "Int64", "Int64Var", "Uint64", "Uint64Var",
				"Float64", "Float64Var", "Bool", "BoolVar", "Duration", "DurationVar", "Var", "Func":
				if len(ce.Args) >= 2 {
					total++
				}
			}
			return true
		})
	}
	if total > 320 {
		t.Fatalf("CLI defines %d flags (budget <= 320); consolidate redundant flags or move into config JSON", total)
	}
}

func TestCLIUsageAuditCatchesMissingSubcommand(t *testing.T) {
	fset := token.NewFileSet()
	mainSrc := `package main
import "fmt"
func main() {
	cmd := ""
	switch cmd {
	case "memory":
	case "diag":
	case "-h", "--help", "help":
	}
}
func usage() {
	fmt.Println(` + "`" + `
  memory append|recall
  diag ptxas|numerical
` + "`" + `)
}
`
	memSrc := `package main
import "fmt"
func cmdMemory(args []string) error {
	sub := args[0]
	if len(args) < 1 {
		return fmt.Errorf("usage: memory <append|recall> [flags]")
	}
	if sub == "rewind-import" {
		return nil
	}
	switch sub {
	case "append":
	case "recall":
	}
	return nil
}
`
	diagSrc := `package main
import "fmt"
func cmdDiag(args []string) error {
	sub := args[0]
	if len(args) < 1 {
		return fmt.Errorf("usage: diag <ptxas|numerical> [flags]")
	}
	switch sub {
	case "ptxas":
	case "numerical":
	case "ir":
	}
	return nil
}
`
	mf, err := parser.ParseFile(fset, "main.go", mainSrc, 0)
	if err != nil {
		t.Fatal(err)
	}
	memf, err := parser.ParseFile(fset, "cmd_memory.go", memSrc, 0)
	if err != nil {
		t.Fatal(err)
	}
	df, err := parser.ParseFile(fset, "cmd_check.go", diagSrc, 0)
	if err != nil {
		t.Fatal(err)
	}
	issues := auditCLIUsage(map[string]*ast.File{
		"main.go":       mf,
		"cmd_memory.go": memf,
		"cmd_check.go":  df,
	})
	want := map[string]bool{
		"usage() memory omits \"rewind-import\"":              false,
		"cmd_memory.go usage: memory omits \"rewind-import\"": false,
		"usage() diag omits \"ir\"":                           false,
		"cmd_check.go usage: diag omits \"ir\"":               false,
	}
	for _, iss := range issues {
		if _, ok := want[iss.String()]; ok {
			want[iss.String()] = true
		}
	}
	for msg, seen := range want {
		if !seen {
			t.Errorf("expected auditCLIUsage to report %q, got %v", msg, issues)
		}
	}
}
