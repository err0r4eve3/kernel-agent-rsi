package profiler

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// BestProfileReportFile scans a compile or profiler cache directory for the highest-fidelity
// offline profiler report file (.ncu-rep, mcprofiler/mctracer JSON, rocprof/ncu/nsys CSV, or stage traces).
// Symlinks are not followed.
func BestProfileReportFile(dir string) string {
	if info, err := os.Stat(dir); dir == "" || err != nil || !info.IsDir() {
		return ""
	}
	best, bestPrio, visited := "", 99, 0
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
		fi, err := d.Info()
		if err != nil || fi.Size() <= 0 {
			return nil
		}
		name := strings.ToLower(d.Name())
		prio := 0
		switch {
		case strings.HasSuffix(name, ".ncu-rep"):
			prio = 1
		case strings.Contains(name, "mcprofiler") && strings.HasSuffix(name, ".json"):
			prio = 1
		case strings.Contains(name, "rocprof") && strings.HasSuffix(name, ".csv"):
			prio = 1
		case strings.Contains(name, "ncu") && strings.HasSuffix(name, ".csv"):
			prio = 1
		case strings.Contains(name, "mctracer") && strings.HasSuffix(name, ".json"):
			prio = 2
		case strings.Contains(name, "nsys") && strings.HasSuffix(name, ".csv"):
			prio = 2
		case name == "stage_trace.json" || name == "phase_cycles.json":
			prio = 3
		default:
			return nil
		}
		if prio < bestPrio {
			best, bestPrio = p, prio
		}
		return nil
	})
	return best
}
