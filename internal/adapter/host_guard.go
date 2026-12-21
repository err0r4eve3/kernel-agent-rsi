package adapter

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
)

// HostGuardConfig defines optional host RAM and runnable-process thresholds
// used to prevent compile-phase OOM kills (when GPU utilization still reads 0%).
type HostGuardConfig struct {
	MinFreeMemMB     int `json:"min_free_mem_mb,omitempty"`
	MaxRunnableProcs int `json:"max_runnable_procs,omitempty"`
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

func readFreeMemMB() (int, error) {
	if raw := strings.TrimSpace(os.Getenv("KARSI_MOCK_FREE_MEM_MB")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil {
			return 0, fmt.Errorf("invalid KARSI_MOCK_FREE_MEM_MB=%q: %w", raw, err)
		}
		return v, nil
	}
	switch runtime.GOOS {
	case "linux":
		b, err := os.ReadFile("/proc/meminfo")
		if err != nil {
			return 0, err
		}
		var memFreeKB int
		foundFree := false
		for _, line := range strings.Split(string(b), "\n") {
			fields := strings.Fields(line)
			if len(fields) < 2 {
				continue
			}
			if fields[0] == "MemAvailable:" {
				kb, err := strconv.Atoi(fields[1])
				if err != nil {
					return 0, err
				}
				return kb / 1024, nil
			}
			if fields[0] == "MemFree:" {
				if kb, err := strconv.Atoi(fields[1]); err == nil {
					memFreeKB = kb
					foundFree = true
				}
			}
		}
		if foundFree {
			return memFreeKB / 1024, nil
		}
		return 0, fmt.Errorf("MemAvailable/MemFree not found in /proc/meminfo")
	case "darwin":
		psOut, err := exec.Command("sysctl", "-n", "hw.pagesize").Output()
		if err != nil {
			return 0, err
		}
		pageSize, err := strconv.ParseInt(strings.TrimSpace(string(psOut)), 10, 64)
		if err != nil || pageSize <= 0 {
			return 0, fmt.Errorf("invalid hw.pagesize: %q", string(psOut))
		}
		vmOut, err := exec.Command("vm_stat").Output()
		if err != nil {
			return 0, err
		}
		var freePages, inactivePages int64
		for _, line := range strings.Split(string(vmOut), "\n") {
			if strings.HasPrefix(line, "Pages free:") || strings.HasPrefix(line, "Pages inactive:") {
				parts := strings.SplitN(line, ":", 2)
				if len(parts) != 2 {
					continue
				}
				numStr := strings.TrimSuffix(strings.TrimSpace(parts[1]), ".")
				n, err := strconv.ParseInt(numStr, 10, 64)
				if err != nil {
					continue
				}
				if strings.HasPrefix(line, "Pages free:") {
					freePages = n
				} else {
					inactivePages = n
				}
			}
		}
		if freePages == 0 && inactivePages == 0 {
			return 0, fmt.Errorf("could not parse free/inactive pages from vm_stat")
		}
		return int(((freePages + inactivePages) * pageSize) / (1024 * 1024)), nil
	default:
		return 0, fmt.Errorf("free memory probe unsupported on GOOS=%s", runtime.GOOS)
	}
}

func readRunnableProcs() (int, error) {
	if raw := strings.TrimSpace(os.Getenv("KARSI_MOCK_RUNNABLE_PROCS")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil {
			return 0, fmt.Errorf("invalid KARSI_MOCK_RUNNABLE_PROCS=%q: %w", raw, err)
		}
		return v, nil
	}
	if runtime.GOOS == "linux" {
		b, err := os.ReadFile("/proc/loadavg")
		if err != nil {
			return 0, err
		}
		fields := strings.Fields(string(b))
		if len(fields) < 4 {
			return 0, fmt.Errorf("unexpected /proc/loadavg format: %q", strings.TrimSpace(string(b)))
		}
		pair := strings.SplitN(fields[3], "/", 2)
		v, err := strconv.Atoi(pair[0])
		if err != nil {
			return 0, fmt.Errorf("invalid runnable proc count %q: %w", fields[3], err)
		}
		return v, nil
	}
	return 0, fmt.Errorf("runnable process probe unsupported on GOOS=%s", runtime.GOOS)
}

// CheckHostGuard checks configured host thresholds and fails closed if any
// requested metric cannot be observed.
func CheckHostGuard(cfg HostGuardConfig) HostGuardReport {
	rep := HostGuardReport{Passed: true, Coverage: "complete"}

	if cfg.MinFreeMemMB > 0 {
		if mb, err := readFreeMemMB(); err != nil {
			rep.Passed = false
			rep.MissingDimensions = append(rep.MissingDimensions, "free_mem_mb")
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("free_mem_mb unavailable: %v", err))
		} else {
			rep.FreeMemMB = &mb
			if mb < cfg.MinFreeMemMB {
				rep.Passed = false
				rep.Reasons = append(rep.Reasons, fmt.Sprintf("free_mem_mb=%d < min_free_mem_mb=%d", mb, cfg.MinFreeMemMB))
			}
		}
	}

	if cfg.MaxRunnableProcs > 0 {
		if n, err := readRunnableProcs(); err != nil {
			rep.Passed = false
			rep.MissingDimensions = append(rep.MissingDimensions, "runnable_procs")
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("runnable_procs unavailable: %v", err))
		} else {
			rep.RunnableProcs = &n
			if n > cfg.MaxRunnableProcs {
				rep.Passed = false
				rep.Reasons = append(rep.Reasons, fmt.Sprintf("runnable_procs=%d > max_runnable_procs=%d", n, cfg.MaxRunnableProcs))
			}
		}
	}

	if len(rep.MissingDimensions) > 0 {
		rep.Coverage = "partial"
	}
	return rep
}
