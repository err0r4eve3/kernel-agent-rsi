package profiler

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

const (
	// MaxIRFileBytes bounds a lowered-code file that is read as a whole.
	MaxIRFileBytes = 4 * 1024 * 1024
	maxIRVisited   = 256 // files and directories; a compile cache is small
)

// irKinds lists the files that hold lowered code, longest suffix first. hint is the format name for the
// diagnosis. A lower prio is closer to the machine code.
var irKinds = []struct {
	suffix, hint string
	prio         int
}{
	{".dlink-asm", "maca_asm", 1},
	{".maca_asm", "maca_asm", 1},
	{".maca.s", "maca_asm", 1},
	{".amdgcn", "amdgcn", 1},
	{".ptx", "ptx", 1},
	{".sass", "sass", 1},
	{".ttgir", "ttgir", 3},
	{".llir", "auto", 3},
	{".ll", "auto", 3},
	{".ir", "auto", 3},
	{".s", "auto", 3},
}

// classifyIR says whether the name of path is that of a lowered-code file.
func classifyIR(path string) (hint string, prio int, ok bool) {
	base := strings.ToLower(filepath.Base(path))
	if base == "lowered.ir" {
		return "auto", 2, true
	}
	for _, k := range irKinds {
		if strings.HasSuffix(base, k.suffix) {
			return k.hint, k.prio, true
		}
	}
	if strings.Contains(base, "dlink") && strings.Contains(base, "asm") {
		return "maca_asm", 1, true
	}
	return "", 0, false
}

func irKernelStem(base string) string {
	low := strings.ToLower(base)
	for _, k := range irKinds {
		if strings.HasSuffix(low, k.suffix) {
			return strings.TrimSpace(base[:len(base)-len(k.suffix)])
		}
	}
	return base
}

// BestIRFile returns the lowered-code file under dir that is closest to the machine code, or "". The larger
// file wins a tie, because it holds the kernel and not a stub. Symlinks are not followed.
// A format other than "auto" leaves out the files of every other named format.
func BestIRFile(dir, format string) string {
	if info, err := os.Stat(dir); dir == "" || err != nil || !info.IsDir() {
		return ""
	}
	best, bestPrio, bestSize, visited := "", 0, int64(0), 0
	_ = filepath.WalkDir(dir, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil || d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if visited++; visited > maxIRVisited {
			return filepath.SkipAll
		}
		if d.IsDir() {
			return nil
		}
		hint, prio, ok := classifyIR(p)
		if !ok {
			return nil
		}
		if format != "" && format != "auto" && hint != format {
			if hint != "auto" {
				return nil
			}
			prio += len(irKinds) // the name does not tell the format, so a file that names it goes first
		}
		fi, err := d.Info()
		if err != nil || fi.Size() <= 0 || fi.Size() > MaxIRFileBytes {
			return nil
		}
		if best == "" || prio < bestPrio || prio == bestPrio && fi.Size() > bestSize {
			best, bestPrio, bestSize = p, prio, fi.Size()
		}
		return nil
	})
	return best
}
