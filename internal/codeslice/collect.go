package codeslice

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// collectRootSources reads supported source files under abs directly into sources without
// running intermediate symbol/call-graph builds before the merged BuildFromSources pass.
func collectRootSources(abs string, sources map[string]string) {
	fi, err := os.Stat(abs)
	if err != nil {
		return
	}
	if !fi.IsDir() {
		if fi.Size() > maxFileBytes || len(sources) >= maxIndexedFiles {
			return
		}
		if _, exists := sources[abs]; exists {
			return
		}
		if b, rerr := os.ReadFile(abs); rerr == nil {
			sources[abs] = string(b)
		}
		return
	}
	_ = walkKernelSources(abs, func() bool { return len(sources) >= maxIndexedFiles }, func(p string) {
		clean := filepath.Clean(p)
		if _, exists := sources[clean]; exists {
			return
		}
		if b, rerr := os.ReadFile(clean); rerr == nil {
			sources[clean] = string(b)
		}
	})
}

// walkKernelSources calls visit for each kernel source under root that is small enough, until full reports true.
// It passes over links and over what it cannot read.
func walkKernelSources(root string, full func() bool, visit func(path string)) error {
	return filepath.WalkDir(root, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return nil
		}
		if d.IsDir() {
			if p != root && skipDirs[d.Name()] {
				return filepath.SkipDir
			}
			return nil
		}
		if d.Type()&os.ModeSymlink != 0 || !verify.IsKernelSourceExt(strings.ToLower(filepath.Ext(d.Name()))) {
			return nil
		}
		if full() {
			return filepath.SkipAll
		}
		if info, err := d.Info(); err == nil && info.Size() <= maxFileBytes {
			visit(p)
		}
		return nil
	})
}
