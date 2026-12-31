package codeslice

import (
	"io/fs"
	"os"
	"path/filepath"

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
	_ = filepath.WalkDir(abs, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return nil
		}
		if d.IsDir() {
			if p != abs && skipDirs[d.Name()] {
				return filepath.SkipDir
			}
			return nil
		}
		if d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if !verify.IsKernelSourceExt(filepath.Ext(d.Name())) {
			return nil
		}
		if len(sources) >= maxIndexedFiles {
			return filepath.SkipAll
		}
		clean := filepath.Clean(p)
		if _, exists := sources[clean]; exists {
			return nil
		}
		info, ierr := d.Info()
		if ierr != nil || info.Size() > maxFileBytes {
			return nil
		}
		if b, rerr := os.ReadFile(clean); rerr == nil {
			sources[clean] = string(b)
		}
		return nil
	})
}
