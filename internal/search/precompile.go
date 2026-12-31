package search

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
)

const maxParallelCompiles = 4

func (t *tuner) trialPath(idx int) string {
	return filepath.Join(t.outDir, fmt.Sprintf("trial_%03d%s", idx, t.ext))
}

// precompile builds the trials that are certain to run, in parallel, before the first one is timed.
// It holds the locks of all configured devices via the unified scheduler, so no timing there overlaps
// with the compiler load. It only fills the shared cache: a trial that does not compile is reported by its own screen.
func (t *tuner) precompile(firstIdx int, assignments []map[string]string) {
	limit := min(maxParallelCompiles, runtime.NumCPU()/2)
	if t.cfg.T1Resident != nil { // T1 runs in the resident worker, so most trials never need this binary
		return
	}
	if t.cfg.Scheduler == nil || t.cfg.SharedCacheRoot == "" || limit < 2 || !t.cfg.Adapter.CanPrecompile() {
		return
	}
	var paths []string
	seen := map[string]bool{}
	for i, params := range assignments {
		if ok, _ := checkStaticFeasibility(params, t.cfg.Space, t.cfg.ArchSpec); !ok {
			continue
		}
		src, err := renderTemplate(t.tmpl, params)
		if err != nil {
			continue
		}
		if seen[src] {
			continue
		}
		seen[src] = true
		if !t.cfg.SkipT0 {
			if rep, err := harness.LintKernelWithRules(t.cfg.Verifier, src, t.cfg.Policy, t.cfg.ArchSpec, t.cfg.EvolvedRules); err != nil || !rep.Passed {
				continue // an unlinted source must not reach the compiler
			}
		}
		path := t.trialPath(firstIdx + i)
		if os.WriteFile(path, []byte(src), 0o644) != nil {
			return
		}
		paths = append(paths, path)
	}
	if len(paths) < 2 {
		return
	}
	devices := slices.Clone(t.cfg.DeviceIndices)
	if len(devices) == 0 {
		devices = []int{t.defaultDev}
	}
	slots := make([]string, len(devices))
	for i, dev := range devices {
		slots[i] = scheduler.SlotForDevice(dev)
	}
	start := time.Now()
	okCount, err := t.cfg.Scheduler.RunExclusiveBatch(t.cfg.Ctx, "", slots, limit, len(paths), func(bctx context.Context, idx int) error {
		return t.cfg.Adapter.Precompile(adapter.MultiMeasureRequest{
			Ctx: bctx, SourcePath: paths[idx], Cases: t.cfg.Cases, Mode: "public", Seed: t.cfg.Seed,
			DeviceIndex: t.defaultDev, CacheRoot: t.cfg.SharedCacheRoot,
		})
	})
	if err == nil || okCount > 0 {
		t.rep.Precompiled += okCount
		t.rep.PrecompileMs += time.Since(start).Milliseconds()
	}
}
