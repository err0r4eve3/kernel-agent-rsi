package adapter

import (
	"fmt"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
)

// HostGuardConfig defines optional host RAM and runnable-process thresholds
// used to prevent compile-phase OOM kills (when GPU utilization still reads 0%),
// plus optional exclusive-benchmark enter/exit hooks executed around autonomous runs.
// The exit command runs only after an enter command that succeeded: an enter command that fails must undo its own steps,
// because the resource may belong to someone else.
type HostGuardConfig struct {
	MinFreeMemMB      int      `json:"min_free_mem_mb,omitempty"`
	MaxRunnableProcs  int      `json:"max_runnable_procs,omitempty"`
	ExclusiveEnterCmd []string `json:"exclusive_enter_cmd,omitempty"`
	ExclusiveExitCmd  []string `json:"exclusive_exit_cmd,omitempty"`
}

// HostGuardReport summarizes a host-resource check and self-reports coverage.
type HostGuardReport struct {
	Passed            bool     `json:"passed"`
	FreeMemMB         *int     `json:"free_mem_mb,omitempty"`
	RunnableProcs     *int     `json:"runnable_procs,omitempty"`
	Coverage          string   `json:"coverage"` // complete | partial
	MissingDimensions []string `json:"missing_dimensions,omitempty"`
	Reasons           []string `json:"reasons,omitempty"`
}

// CheckHostGuard delegates to the canonical L0 probe.CheckHost and maps the
// unified probe.Report into the backward-compatible HostGuardReport shape.
func CheckHostGuard(cfg HostGuardConfig) HostGuardReport {
	raw := probe.CheckHost(probe.HostConfig{
		MinFreeMemMB:     cfg.MinFreeMemMB,
		MaxRunnableProcs: cfg.MaxRunnableProcs,
	})
	rep := HostGuardReport{
		Passed:            raw.Passed(),
		Coverage:          string(raw.Coverage),
		MissingDimensions: raw.MissingDimensions,
		Reasons:           raw.Reasons,
	}
	if v, ok := raw.Metrics["free_mem_mb"].(int); ok {
		mb := v
		rep.FreeMemMB = &mb
	}
	if v, ok := raw.Metrics["runnable_procs"].(int); ok {
		n := v
		rep.RunnableProcs = &n
	}
	return rep
}

// CheckThreadCountGuard compares the current process thread count against a baseline
// snapshot taken before candidate execution via the canonical probe package.
func CheckThreadCountGuard(before int) (after int, leaked bool, reason string) {
	cur, err := probe.ReadProcessThreads()
	if err != nil {
		return before, false, ""
	}
	if cur > before {
		return cur, true, fmt.Sprintf("thread_guard: process thread count increased %d -> %d", before, cur)
	}
	return cur, false, ""
}

func probeReadProcessThreads() (int, error) {
	return probe.ReadProcessThreads()
}
