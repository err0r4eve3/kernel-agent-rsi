package adapter

import (
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// sharedPythonDir is the sibling directory that adapter scripts add to sys.path for common judge code.
const sharedPythonDir = "_shared"

var rePythonImport = regexp.MustCompile(`(?m)(?:^|[;:])[ \t]*(?:from[ \t]+([.\w]+)[ \t]+import[ \t]+(\([^)]*\)|[^#;\n]+)|import[ \t]+([^#;\n]+))`)

var rePythonImportModule = regexp.MustCompile(`\bimport_module\(\s*["']([\w.]+)["']`)

var rePythonComment = regexp.MustCompile(`#[^\n]*`)

// withPythonImports adds the local Python files that the scripts in files import, directly or not. They
// judge the candidate as much as the script a command names, so they belong to the same seal and cache keys.
func withPythonImports(files []string) []string {
	out := slices.Clone(files)
	for _, entry := range files {
		if !isPythonFile(entry) {
			continue
		}
		seen := map[string]bool{entry: true}
		for queue := []string{entry}; len(queue) > 0; queue = queue[1:] {
			for _, p := range localPythonImports(queue[0], filepath.Dir(entry)) {
				if !seen[p] {
					seen[p] = true
					queue = append(queue, p)
					if !slices.Contains(out, p) {
						out = append(out, p)
					}
				}
			}
		}
	}
	return out
}

// importsLocalPython tells whether a script depends on judge code beyond its own file.
func importsLocalPython(file string) bool {
	return len(localPythonImports(file, filepath.Dir(file))) > 0
}

func isPythonFile(path string) bool { return strings.EqualFold(filepath.Ext(path), ".py") }

// localPythonImports resolves the imports of one file against its own directory, the entry script's
// directory and their _shared siblings. Installed packages resolve to nothing and are left out.
func localPythonImports(file, entryDir string) []string {
	src, err := os.ReadFile(file)
	if err != nil {
		return nil // whoever hashes the seal reports an unreadable file
	}
	dir := filepath.Dir(file)
	roots := []string{dir, entryDir, filepath.Join(dir, "..", sharedPythonDir), filepath.Join(entryDir, "..", sharedPythonDir)}
	if real, err := filepath.EvalSymlinks(file); err == nil && real != file {
		// Python puts the directory of the real script on sys.path.
		realDir := filepath.Dir(real)
		roots = append(roots, realDir, filepath.Join(realDir, "..", sharedPythonDir))
	}
	text := strings.ReplaceAll(string(src), "\\\n", " ")
	var out []string
	for _, m := range rePythonImportModule.FindAllStringSubmatch(text, -1) {
		out = append(out, resolvePythonModule(roots, m[1])...)
	}
	for _, m := range rePythonImport.FindAllStringSubmatch(text, -1) {
		var modules []string
		from := roots
		if m[1] != "" {
			pkg := strings.TrimLeft(m[1], ".")
			if level := len(m[1]) - len(pkg); level > 0 {
				from = []string{filepath.Join(dir, strings.Repeat("../", level-1))}
			}
			// "from pkg import name" may name a submodule, so try both.
			if pkg != "" {
				modules = append(modules, pkg)
				pkg += "."
			}
			for _, name := range importedNames(m[2]) {
				modules = append(modules, pkg+name)
			}
		} else {
			modules = importedNames(m[3])
		}
		for _, mod := range modules {
			out = append(out, resolvePythonModule(from, mod)...)
		}
	}
	return out
}

// importedNames splits "a.b as c, d" into the names it imports.
func importedNames(list string) []string {
	list = rePythonComment.ReplaceAllString(list, "")
	var names []string
	for item := range strings.SplitSeq(strings.Trim(strings.TrimSpace(list), "()\\ \t\n"), ",") {
		if f := strings.Fields(item); len(f) > 0 {
			names = append(names, strings.TrimSuffix(f[0], ";"))
		}
	}
	return names
}

// resolvePythonModule returns the files that importing mod loads from the first root that has it.
func resolvePythonModule(roots []string, mod string) []string {
	parts := strings.Split(mod, ".")
	for _, root := range roots {
		var files []string
		base := filepath.Clean(root)
		for i, part := range parts {
			base = filepath.Join(base, part)
			if init := filepath.Join(base, "__init__.py"); isRegularFile(init) {
				files = append(files, init)
			}
			if i == len(parts)-1 && isRegularFile(base+".py") {
				files = append(files, base+".py")
			}
		}
		if len(files) > 0 {
			return files
		}
	}
	return nil
}

func isRegularFile(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.Mode().IsRegular()
}
