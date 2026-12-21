package probe

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
)

// HostConfig defines optional host RAM and runnable-process thresholds
// used to prevent compile-phase OOM kills (when GPU utilization still reads 0%).
type HostConfig struct {
	ID               string `json:"id,omitempty"`
	MinFreeMemMB     int    `json:"min_free_mem_mb,omitempty"`
	MaxRunnableProcs int    `json:"max_runnable_procs,omitempty"`
}

// HostProbe checks host free memory and runnable process count.
type HostProbe struct {
	Config HostConfig
}

func (p HostProbe) ID() string {
	if p.Config.ID != "" {
		return p.Config.ID
	}
	return "host"
}

func (p HostProbe) Kind() Kind { return KindHost }

func (p HostProbe) Check(_ context.Context) Report {
	return CheckHost(p.Config)
}

// ReadFreeMemMB reads available host RAM in MB (with mock env override for tests).
func ReadFreeMemMB() (int, error) {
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
		psRes, err := proc.RunIsolated(context.Background(), proc.RunOptions{
			Command: []string{"sysctl", "-n", "hw.pagesize"},
			Timeout: 3 * time.Second,
		})
		if err != nil {
			return 0, err
		}
		pageSize, err := strconv.ParseInt(strings.TrimSpace(string(psRes.Stdout)), 10, 64)
		if err != nil || pageSize <= 0 {
			return 0, fmt.Errorf("invalid hw.pagesize: %q", string(psRes.Stdout))
		}
		vmRes, err := proc.RunIsolated(context.Background(), proc.RunOptions{
			Command: []string{"vm_stat"},
			Timeout: 3 * time.Second,
		})
		if err != nil {
			return 0, err
		}
		var freePages, inactivePages int64
		for _, line := range strings.Split(string(vmRes.Stdout), "\n") {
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

// ReadRunnableProcs reads the host runnable process count (with mock env override for tests).
func ReadRunnableProcs() (int, error) {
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

// CheckHost checks configured host thresholds and fails closed if any
// requested metric cannot be observed.
func CheckHost(cfg HostConfig) Report {
	start := time.Now()
	id := cfg.ID
	if id == "" {
		id = "host"
	}
	rep := Report{
		ProbeID:  id,
		Kind:     KindHost,
		Status:   StatusPass,
		Coverage: CoverageComplete,
		Metrics:  map[string]any{},
	}

	if cfg.MinFreeMemMB > 0 {
		if mb, err := ReadFreeMemMB(); err != nil {
			rep.Status = StatusFail
			rep.MissingDimensions = append(rep.MissingDimensions, "free_mem_mb")
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("free_mem_mb unavailable: %v", err))
		} else {
			rep.Metrics["free_mem_mb"] = mb
			if mb < cfg.MinFreeMemMB {
				rep.Status = StatusFail
				rep.Reasons = append(rep.Reasons, fmt.Sprintf("free_mem_mb=%d < min_free_mem_mb=%d", mb, cfg.MinFreeMemMB))
			}
		}
	}

	if cfg.MaxRunnableProcs > 0 {
		if n, err := ReadRunnableProcs(); err != nil {
			rep.Status = StatusFail
			rep.MissingDimensions = append(rep.MissingDimensions, "runnable_procs")
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("runnable_procs unavailable: %v", err))
		} else {
			rep.Metrics["runnable_procs"] = n
			if n > cfg.MaxRunnableProcs {
				rep.Status = StatusFail
				rep.Reasons = append(rep.Reasons, fmt.Sprintf("runnable_procs=%d > max_runnable_procs=%d", n, cfg.MaxRunnableProcs))
			}
		}
	}

	if len(rep.MissingDimensions) > 0 {
		rep.Coverage = CoveragePartial
	}
	if len(rep.Metrics) == 0 {
		rep.Metrics = nil
	}
	rep.DurationMs = time.Since(start).Milliseconds()
	rep.Timestamp = time.Now().UTC().Format(time.RFC3339Nano)
	return rep
}

// ReadProcessThreads reads the current process thread count (Linux /proc/self/status
// `Threads:` line, with KARSI_MOCK_PROCESS_THREADS override for tests).
func ReadProcessThreads() (int, error) {
	if raw := strings.TrimSpace(os.Getenv("KARSI_MOCK_PROCESS_THREADS")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil {
			return 0, fmt.Errorf("invalid KARSI_MOCK_PROCESS_THREADS=%q: %w", raw, err)
		}
		return v, nil
	}
	if runtime.GOOS == "linux" {
		b, err := os.ReadFile("/proc/self/status")
		if err != nil {
			return 0, err
		}
		for _, line := range strings.Split(string(b), "\n") {
			if strings.HasPrefix(line, "Threads:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					return strconv.Atoi(fields[1])
				}
			}
		}
		return 0, fmt.Errorf("Threads field not found in /proc/self/status")
	}
	return runtime.NumGoroutine(), nil
}
