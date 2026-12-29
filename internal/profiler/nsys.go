package profiler

import (
	"bytes"
	"encoding/csv"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// BuildNSysProfileCommand builds the `nsys profile` capture command.
func BuildNSysProfileCommand(cfg RunConfig, reportPrefix string) []string {
	bin := cfg.ProfilerBin
	if bin == "" {
		bin = "nsys"
	}
	args := []string{bin, "profile", "--force-overwrite=true"}
	if cfg.CaptureRange {
		args = append(args, "--capture-range=cudaProfilerApi", "--capture-range-end=stop")
	}
	args = append(args, "-o", reportPrefix, "--")
	args = append(args, cfg.Command...)
	return args
}

// BuildNSysStatsCommand builds the `nsys stats --report cuda_gpu_kern_sum --format csv --output -` command.
func BuildNSysStatsCommand(cfg RunConfig, reportPath string) []string {
	bin := cfg.ProfilerBin
	if bin == "" {
		bin = "nsys"
	}
	return []string{bin, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", "--output", "-", reportPath}
}

// ParseNSysCSV parses `nsys stats --report cuda_gpu_kern_sum --format csv` output.
func ParseNSysCSV(raw []byte) (RawProfile, error) {
	prof := RawProfile{
		Backend:  BackendNSys,
		RawBytes: raw,
		MissingDimensions: []string{
			"registers_per_thread",
			"shared_mem_bytes",
			"grid_ctas",
			"threads_per_block",
			"dram_bytes",
		},
		Warnings: []string{
			"nsys timeline stats do not include SM hardware counters (registers/shmem/DRAM bytes); run ncu for occupancy and roofline diagnosis",
		},
	}

	r := csv.NewReader(bytes.NewReader(bytes.TrimSpace(raw)))
	r.FieldsPerRecord = -1
	rows, err := r.ReadAll()
	if err != nil {
		return prof, fmt.Errorf("parse nsys CSV: %w", err)
	}
	if len(rows) < 2 {
		return prof, fmt.Errorf("nsys CSV has insufficient rows (%d)", len(rows))
	}

	// Skip optional preamble lines before header containing "Name".
	headerIdx := -1
	for i, rec := range rows {
		for _, cell := range rec {
			if strings.EqualFold(strings.TrimSpace(cell), "Name") {
				headerIdx = i
				break
			}
		}
		if headerIdx >= 0 {
			break
		}
	}
	if headerIdx < 0 || headerIdx+1 >= len(rows) {
		return prof, fmt.Errorf("nsys CSV header with Name column not found")
	}

	idx := map[string]int{}
	for i, h := range rows[headerIdx] {
		idx[strings.ToLower(strings.TrimSpace(h))] = i
	}
	nameCol := idx["name"]

	for _, rec := range rows[headerIdx+1:] {
		if nameCol >= len(rec) || strings.TrimSpace(rec[nameCol]) == "" {
			continue
		}
		k := verify.ProfileKernelInput{
			Name:       strings.TrimSpace(rec[nameCol]),
			RawMetrics: map[string]float64{},
		}
		if ci, ok := idx["instances"]; ok && ci < len(rec) {
			if v, ok := parseCleanFloat(rec[ci]); ok && v >= 0 {
				k.Calls = uintPtr(uint64(v + 0.5))
			}
		}
		// Prefer Med (ns), then Avg (ns), then Total Time (ns)/calls.
		var chosenUs float64
		hasTime := false
		for _, col := range []string{"med (ns)", "avg (ns)", "total time (ns)"} {
			if ti, ok := idx[col]; ok && ti < len(rec) {
				if v, ok := parseCleanFloat(rec[ti]); ok && v > 0 {
					if col == "total time (ns)" && k.Calls != nil && *k.Calls > 0 {
						chosenUs = (v / float64(*k.Calls)) / 1000.0
					} else {
						chosenUs = v / 1000.0
					}
					hasTime = true
					break
				}
			}
		}
		if hasTime {
			k.DeviceTimeUs = floatPtr(chosenUs)
		}
		if ti, ok := idx["total time (ns)"]; ok && ti < len(rec) {
			if v, ok := parseCleanFloat(rec[ti]); ok && v > 0 {
				k.RawMetrics["total_time_us"] = v / 1000.0
			}
		}
		if ti, ok := idx["time (%)"]; ok && ti < len(rec) {
			if v, ok := parseCleanFloat(rec[ti]); ok {
				k.RawMetrics["time_pct"] = v
			}
		}
		prof.Kernels = append(prof.Kernels, k)
	}
	return prof, nil
}
