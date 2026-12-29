package profiler

import (
	"bytes"
	"encoding/csv"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// BuildRocprofV3Command constructs a `rocprofv3 --stats --kernel-trace --output-format csv` invocation.
func BuildRocprofV3Command(cfg RunConfig, outDir string) []string {
	bin := cfg.ProfilerBin
	if bin == "" {
		bin = "rocprofv3"
	}
	args := []string{
		bin,
		"--stats",
		"--kernel-trace",
		"--output-format", "csv",
		"-d", outDir,
		"-o", "karsi",
	}
	if kf := strings.TrimSpace(cfg.KernelName); kf != "" {
		args = append(args, "--kernel-include-regex", kf)
	}
	args = append(args, "--")
	args = append(args, cfg.Command...)
	return args
}

// ParseRocprofCSV parses rocprofv3 `_kernel_stats.csv` (and legacy rocprof stats CSV).
func ParseRocprofCSV(raw []byte) (RawProfile, error) {
	prof := RawProfile{
		Backend:  BackendRocprofV3,
		RawBytes: raw,
		MissingDimensions: []string{
			"registers_per_thread",
			"shared_mem_bytes",
			"grid_ctas",
			"threads_per_block",
			"dram_bytes",
		},
		Warnings: []string{
			"rocprofv3 --stats CSV reports dispatch timing only; pass counter config for registers/shared_mem/DRAM bytes",
		},
	}

	r := csv.NewReader(bytes.NewReader(bytes.TrimSpace(raw)))
	r.FieldsPerRecord = -1
	rows, err := r.ReadAll()
	if err != nil {
		return prof, fmt.Errorf("parse rocprofv3 CSV: %w", err)
	}
	if len(rows) < 2 {
		return prof, fmt.Errorf("rocprofv3 CSV has insufficient rows (%d)", len(rows))
	}

	idx := map[string]int{}
	for i, h := range rows[0] {
		idx[strings.ToLower(strings.TrimSpace(h))] = i
	}
	nameCol, ok := idx["name"]
	if !ok {
		nameCol, ok = idx["kernelname"]
	}
	if !ok {
		return prof, fmt.Errorf("rocprofv3 CSV missing Name column")
	}

	for _, rec := range rows[1:] {
		if nameCol >= len(rec) || strings.TrimSpace(rec[nameCol]) == "" {
			continue
		}
		k := verify.ProfileKernelInput{
			Name:       strings.TrimSpace(rec[nameCol]),
			RawMetrics: map[string]float64{},
		}
		if ci, ok := idx["calls"]; ok && ci < len(rec) {
			if v, ok := parseCleanFloat(rec[ci]); ok && v >= 0 {
				k.Calls = uintPtr(uint64(v + 0.5))
			}
		}
		for _, col := range []string{"averagens", "totaldurationns", "average_ns"} {
			if ti, ok := idx[col]; ok && ti < len(rec) {
				if v, ok := parseCleanFloat(rec[ti]); ok && v > 0 {
					if col == "totaldurationns" && k.Calls != nil && *k.Calls > 0 {
						k.DeviceTimeUs = floatPtr((v / float64(*k.Calls)) / 1000.0)
					} else {
						k.DeviceTimeUs = floatPtr(v / 1000.0)
					}
					break
				}
			}
		}
		if ti, ok := idx["totaldurationns"]; ok && ti < len(rec) {
			if v, ok := parseCleanFloat(rec[ti]); ok && v > 0 {
				k.RawMetrics["total_time_us"] = v / 1000.0
			}
		}
		if pi, ok := idx["percentage"]; ok && pi < len(rec) {
			if v, ok := parseCleanFloat(rec[pi]); ok {
				k.RawMetrics["time_pct"] = v
			}
		}
		prof.Kernels = append(prof.Kernels, k)
	}
	return prof, nil
}
