package profiler

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func joinShellCommand(argv []string) string {
	quoted := make([]string, len(argv))
	for i, a := range argv {
		if a == "" || strings.ContainsAny(a, " \t\n'\"\\$`!&;|<>()*?[]{}~") {
			quoted[i] = "'" + strings.ReplaceAll(a, "'", `'\''`) + "'"
		} else {
			quoted[i] = a
		}
	}
	return strings.Join(quoted, " ")
}

// BuildMcProfilerCommand builds the Linux mcProfiler CLI `perf_exec` command (or `mxprof` when
// ProfilerBin points to mxprof). It intentionally never emits `--single-pass` because C500/C600
// `--single-pass` can report invalid derived duty percentages (>100%).
func BuildMcProfilerCommand(cfg RunConfig, outDir string) []string {
	bin := cfg.ProfilerBin
	if bin == "" {
		bin = "mcProfiler"
	}
	if strings.EqualFold(strings.TrimSuffix(filepath.Base(bin), ".exe"), "mxprof") {
		args := []string{bin, "--output", filepath.Join(outDir, "mxprof_report.json")}
		if cfg.KernelName != "" {
			args = append(args, "--kernel-name", cfg.KernelName)
		}
		args = append(args, "--")
		args = append(args, cfg.Command...)
		return args
	}
	args := []string{bin, "perf_exec"}
	if cfg.ConfigPath != "" {
		args = append(args, "--config", cfg.ConfigPath)
	}
	if cfg.KernelName != "" {
		args = append(args, "--kernelnames", cfg.KernelName)
	}
	launchCount := cfg.LaunchCount
	if launchCount <= 0 {
		launchCount = 4
	}
	args = append(args, "--counts", strconv.Itoa(launchCount))
	args = append(args, "--output", outDir)
	if len(cfg.Command) > 0 {
		args = append(args, "--cmdline", joinShellCommand(cfg.Command))
	}
	return args
}

// BuildMcTracerCommand builds the mcTracer CLI command with `--ip 127.0.0.1`
// to avoid container RPC connect timeouts.
func BuildMcTracerCommand(cfg RunConfig, outDir string) []string {
	bin := cfg.ProfilerBin
	if bin == "" {
		bin = "mcTracer"
	}
	args := []string{bin, "--ip", "127.0.0.1", "--odname", outDir}
	args = append(args, cfg.Command...)
	return args
}

func isInvalidDutyPct(v float64) bool {
	return math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 100
}

func sanitizeMcProfDuty(k *verify.ProfileKernelInput) []string {
	var warnings []string
	warn := func(key string, v float64) {
		warnings = append(warnings, fmt.Sprintf(
			"mcprofiler_invalid_duty_overflow: metric %q=%v out of [0,100] (disable --single-pass and rerun multi-pass)",
			key, v,
		))
	}
	if k.ComputePct != nil && isInvalidDutyPct(*k.ComputePct) {
		warn("compute_pct", *k.ComputePct)
		k.ComputePct = nil
	}
	if k.MemoryPct != nil && isInvalidDutyPct(*k.MemoryPct) {
		warn("memory_pct", *k.MemoryPct)
		k.MemoryPct = nil
	}
	var badKeys []string
	for rk, rv := range k.RawMetrics {
		kl := strings.ToLower(rk)
		if (strings.Contains(kl, "duty") || kl == "compute_pct" || kl == "memory_pct") && isInvalidDutyPct(rv) {
			badKeys = append(badKeys, rk)
		}
	}
	sort.Strings(badKeys)
	for _, rk := range badKeys {
		warn(rk, k.RawMetrics[rk])
		delete(k.RawMetrics, rk)
	}
	return warnings
}

func sanitizeMcProfCounters(k *verify.ProfileKernelInput) []string {
	warnings := sanitizeMcProfDuty(k)
	rawHas := func(key string) (float64, bool) {
		for rk, rv := range k.RawMetrics {
			if strings.EqualFold(rk, key) {
				return rv, true
			}
		}
		return 0, false
	}

	l2WriteQueries, hasL2Write := rawHas("l2_write_sector_queries")
	if !hasL2Write {
		q0, ok0 := rawHas("l2_subp0_total_write_sector_queries")
		q1, ok1 := rawHas("l2_subp1_total_write_sector_queries")
		if ok0 || ok1 {
			l2WriteQueries = q0 + q1
			hasL2Write = true
		}
	}
	dramWriteSectors, hasDramWrite := rawHas("dram_write_sectors")
	if !hasDramWrite {
		w0, ok0 := rawHas("fb_subp0_write_sectors")
		w1, ok1 := rawHas("fb_subp1_write_sectors")
		if ok0 || ok1 {
			dramWriteSectors = w0 + w1
			hasDramWrite = true
		}
	}
	if hasL2Write && l2WriteQueries > 0 {
		l2WriteBytes := l2WriteQueries * 32.0
		refBytes := float64(1 << 20)
		if k.DRAMBytes != nil && *k.DRAMBytes > refBytes {
			refBytes = *k.DRAMBytes
		}
		if hasDramWrite && dramWriteSectors == 0 && l2WriteBytes > 64.0*refBytes {
			warnings = append(warnings, fmt.Sprintf(
				"mcpti_unmapped_or_skewed_l2_write: l2_write_sector_queries=%.0f (%.1f MiB) with dram_write_sectors=0 exceeds 64x DRAM reference (%.1f MiB); counter offset or subpartition mux is likely unmapped — do not infer on-chip L2 write bottleneck",
				l2WriteQueries, l2WriteBytes/float64(1<<20), refBytes/float64(1<<20),
			))
		}
	}

	instExec, hasInst := rawHas("inst_executed")
	tpSum, hasTPSum := rawHas("tensor_pipe_active_cycles_sum")
	if !hasTPSum {
		anyTP := false
		for i := 0; i < 4; i++ {
			if v, ok := rawHas(fmt.Sprintf("tensor_pipe_active_cycles_s%d", i)); ok {
				tpSum += v
				anyTP = true
			}
		}
		hasTPSum = anyTP
	}
	if hasTPSum && tpSum == 0 && hasInst && instExec > 0 {
		warnings = append(warnings,
			"mcpti_zero_tensor_pipe_counters: tensor_pipe_active_cycles read 0 while inst_executed > 0; tensor-pipe PMCs are unmapped or gated on this driver — do not infer 0% matrix-pipe utilization",
		)
	}

	l2ReadQueries, _ := rawHas("l2_read_sector_queries")
	if l2ReadQueries == 0 {
		r0, _ := rawHas("l2_subp0_total_read_sector_queries")
		r1, _ := rawHas("l2_subp1_total_read_sector_queries")
		l2ReadQueries = r0 + r1
	}
	sharedLd, _ := rawHas("shared_ld_transactions")
	sharedSt, _ := rawHas("shared_st_transactions")
	lowDRAM := (k.MemoryPct != nil && *k.MemoryPct < 10.0) || (k.DRAMBytes != nil && *k.DRAMBytes < 8.0*float64(1<<20))
	highOnChip := (l2ReadQueries+l2WriteQueries) > 1e6 || (sharedLd+sharedSt) > 1e6
	if hasInst && instExec > 0 && lowDRAM && highOnChip {
		warnings = append(warnings,
			"c600_onchip_l2_wsm_bound: DRAM bandwidth utilization is <10% while on-chip 2MiB L2/WSM transactions dominate; optimize WSM bank-conflict padding, warp M/N aspect ratio, and 2D CTA L2 swizzle instead of HBM prefetch stages",
		)
	}
	return warnings
}

// ParseMcProfilerPath parses a single JSON/CSV file or an mcProfiler output directory.
func ParseMcProfilerPath(path string) (RawProfile, error) {
	info, err := os.Stat(path)
	if err != nil {
		return RawProfile{}, err
	}
	if !info.IsDir() {
		raw, err := os.ReadFile(path)
		if err != nil {
			return RawProfile{}, err
		}
		if strings.HasSuffix(strings.ToLower(path), ".csv") {
			return ParseMcProfilerCSV(raw)
		}
		return ParseMcProfilerJSON(raw)
	}

	entries, err := os.ReadDir(path)
	if err != nil {
		return RawProfile{}, err
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		low := strings.ToLower(e.Name())
		if strings.HasSuffix(low, ".json") || strings.HasSuffix(low, ".csv") {
			names = append(names, filepath.Join(path, e.Name()))
		}
	}
	sort.Strings(names)
	if len(names) == 0 {
		return RawProfile{}, fmt.Errorf("no .json or .csv report files found in mcprofiler output dir %q", path)
	}

	merged := RawProfile{Backend: BackendMcProfiler}
	var combinedRaw bytes.Buffer
	for _, fp := range names {
		data, err := os.ReadFile(fp)
		if err != nil {
			continue
		}
		combinedRaw.Write(data)
		combinedRaw.WriteByte('\n')
		var sub RawProfile
		if strings.HasSuffix(strings.ToLower(fp), ".csv") {
			sub, err = ParseMcProfilerCSV(data)
		} else {
			sub, err = ParseMcProfilerJSON(data)
		}
		if err == nil {
			merged.Kernels = append(merged.Kernels, sub.Kernels...)
			merged.Warnings = append(merged.Warnings, sub.Warnings...)
			merged.MissingDimensions = append(merged.MissingDimensions, sub.MissingDimensions...)
		}
	}
	merged.Warnings = dedupStrings(merged.Warnings)
	merged.MissingDimensions = dedupStrings(merged.MissingDimensions)
	merged.RawBytes = combinedRaw.Bytes()
	if len(merged.Kernels) == 0 {
		return merged, fmt.Errorf("failed to parse any kernel records from mcprofiler dir %q", path)
	}
	return merged, nil
}

func mcprofNumeric(m map[string]any, keys ...string) (float64, bool) {
	for _, target := range keys {
		tl := strings.ToLower(target)
		for k, v := range m {
			if strings.ToLower(k) == tl {
				switch tv := v.(type) {
				case float64:
					return tv, true
				case string:
					return parseCleanFloat(tv)
				}
			}
		}
	}
	return 0, false
}

func mcprofString(m map[string]any, keys ...string) string {
	for _, target := range keys {
		tl := strings.ToLower(target)
		for k, v := range m {
			if strings.ToLower(k) == tl {
				if s, ok := v.(string); ok && strings.TrimSpace(s) != "" {
					return strings.TrimSpace(s)
				}
			}
		}
	}
	return ""
}

func parseMcProfKernelMap(m map[string]any) (verify.ProfileKernelInput, bool) {
	k := verify.ProfileKernelInput{RawMetrics: map[string]float64{}}
	k.Name = mcprofString(m, "name", "kernel_name", "kernel", "kernelName", "case")
	// Capture numeric metrics first so fixed-window keys are preserved for Rust warnings.
	for key, val := range m {
		if fv, ok := val.(float64); ok {
			k.RawMetrics[key] = fv
		} else if sv, ok := val.(string); ok {
			if fv, ok2 := parseCleanFloat(sv); ok2 && !strings.Contains(strings.ToLower(key), "name") && !strings.EqualFold(key, "case") {
				k.RawMetrics[key] = fv
			}
		}
	}

	// Never derive device_time_us from total_cycles (mcProfiler fixed sampling window).
	if v, ok := mcprofNumeric(m, "device_time_us", "duration_us", "kernel_time_us", "elapsed_us_per_iter"); ok && v > 0 {
		k.DeviceTimeUs = floatPtr(v)
	} else if v, ok := mcprofNumeric(m, "device_time_ns", "duration_ns"); ok && v > 0 {
		k.DeviceTimeUs = floatPtr(v / 1000.0)
	} else if v, ok := mcprofNumeric(m, "device_time_ms", "duration_ms"); ok && v > 0 {
		k.DeviceTimeUs = floatPtr(v * 1000.0)
	}

	if v, ok := mcprofNumeric(m, "grid_ctas", "workgroups", "grid_size"); ok && v > 0 {
		k.GridCTAs = uintPtr(uint64(v + 0.5))
	}
	if v, ok := mcprofNumeric(m, "threads_per_block", "block_size", "workgroup_size"); ok && v > 0 {
		k.ThreadsPerBlock = uintPtr(uint64(v + 0.5))
	}
	if v, ok := mcprofNumeric(m, "registers_per_thread", "vgprs", "mtregs", "regs_per_thread"); ok && v > 0 {
		k.RegistersPerThread = uintPtr(uint64(v + 0.5))
	}
	if v, ok := mcprofNumeric(m, "shared_mem_bytes", "lds_bytes", "smem_bytes", "wsm_bytes", "bsm_bytes"); ok && v >= 0 {
		k.SharedMemBytes = uintPtr(uint64(v + 0.5))
	}
	if v, ok := mcprofNumeric(m, "dram_bytes", "global_bytes", "hbm_bytes", "dram_bytes_per_iter"); ok && v >= 0 {
		k.DRAMBytes = floatPtr(v)
	}
	if v, ok := mcprofNumeric(m, "flops"); ok && v >= 0 {
		k.FLOPs = floatPtr(v)
	}
	if v, ok := mcprofNumeric(m, "compute_pct", "compute_busy_duty", "compute_busy_pct", "ap_mma_duty", "mma_duty", "计算指令占用率"); ok {
		k.ComputePct = floatPtr(v)
	}
	if v, ok := mcprofNumeric(m, "memory_pct", "mem_busy_pct", "dram_util_pct"); ok {
		k.MemoryPct = floatPtr(v)
	}
	if v, ok := mcprofNumeric(m, "l2_hit_pct", "l2_hit_rate", "l2c_hit_rate", "l2c.hit_rate"); ok {
		k.L2HitPct = floatPtr(v)
	}
	if v, ok := mcprofNumeric(m, "wave_life_cycles", "avg_wave_life_cycles", "Average Wave life cycles"); ok && v > 0 {
		k.WaveLifeCycles = floatPtr(v)
	}
	if v, ok := mcprofNumeric(m, "total_cycles", "Total Cycles", "summary_total_cycles"); ok && v > 0 {
		k.TotalCycles = floatPtr(v)
	}

	// Parse explicit JSON stall_top array when present.
	if rawStalls, ok := m["stall_top"].([]any); ok {
		for _, elem := range rawStalls {
			if sm, ok2 := elem.(map[string]any); ok2 {
				r := mcprofString(sm, "reason", "name", "stall")
				if p, okp := mcprofNumeric(sm, "pct", "percent", "value"); okp && r != "" && p > 0 {
					upsertStallSample(&k, r, p)
				}
			}
		}
	}
	// Parse flat stall metrics (stall_<reason> / Stall <reason> / real mcProfiler PMU stall keys).
	for key, val := range k.RawMetrics {
		kl := strings.ToLower(strings.TrimSpace(key))
		if strings.HasPrefix(kl, "stall_") || strings.HasPrefix(kl, "stall ") {
			r := strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(kl, "stall_"), "stall "))
			if r != "" && val > 0 {
				upsertStallSample(&k, r, val)
			}
		} else if strings.HasPrefix(kl, "isu_stall_") && val > 0 {
			r := strings.TrimSuffix(strings.TrimPrefix(kl, "isu_stall_"), "_pct")
			if r != "" {
				upsertStallSample(&k, r, val)
			}
		} else if kl == "bsm_bank_conflict_pct" && val > 0 {
			upsertStallSample(&k, "bsm_bank_conflict", val)
		}
	}

	// Parse nested metrics / MCPTI derived & domain maps if present.
	mergeNested := func(nested map[string]any) {
		sub, _ := parseMcProfKernelMap(nested)
		if k.DeviceTimeUs == nil {
			k.DeviceTimeUs = sub.DeviceTimeUs
		}
		if k.GridCTAs == nil {
			k.GridCTAs = sub.GridCTAs
		}
		if k.ThreadsPerBlock == nil {
			k.ThreadsPerBlock = sub.ThreadsPerBlock
		}
		if k.RegistersPerThread == nil {
			k.RegistersPerThread = sub.RegistersPerThread
		}
		if k.SharedMemBytes == nil {
			k.SharedMemBytes = sub.SharedMemBytes
		}
		if k.DRAMBytes == nil {
			k.DRAMBytes = sub.DRAMBytes
		}
		if k.FLOPs == nil {
			k.FLOPs = sub.FLOPs
		}
		if k.ComputePct == nil {
			k.ComputePct = sub.ComputePct
		}
		if k.MemoryPct == nil {
			k.MemoryPct = sub.MemoryPct
		}
		if k.L2HitPct == nil {
			k.L2HitPct = sub.L2HitPct
		}
		if k.WaveLifeCycles == nil {
			k.WaveLifeCycles = sub.WaveLifeCycles
		}
		if k.TotalCycles == nil {
			k.TotalCycles = sub.TotalCycles
		}
		for _, st := range sub.StallTop {
			upsertStallSample(&k, st.Reason, st.Pct)
		}
		for rk, rv := range sub.RawMetrics {
			k.RawMetrics[rk] = rv
		}
	}
	if nested, ok := m["metrics"].(map[string]any); ok {
		mergeNested(nested)
	}
	if derived, ok := m["derived"].(map[string]any); ok {
		mergeNested(derived)
	}
	if counters, ok := m["counters"].(map[string]any); ok {
		for _, dv := range counters {
			if dm, ok2 := dv.(map[string]any); ok2 {
				mergeNested(dm)
			}
		}
	}

	if k.Name == "" && k.DeviceTimeUs == nil && k.TotalCycles == nil && k.WaveLifeCycles == nil {
		return k, false
	}
	if k.Name == "" {
		k.Name = "mcprof_kernel"
	}
	return k, true
}

// ParseMcProfilerJSON parses mcProfiler JSON exports (single object, array, {"kernels": [...]}, or {"events": [...]}).
func ParseMcProfilerJSON(raw []byte) (RawProfile, error) {
	prof := RawProfile{Backend: BackendMcProfiler, RawBytes: raw}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return prof, fmt.Errorf("empty mcprofiler JSON")
	}

	var items []map[string]any
	if trimmed[0] == '[' {
		if err := json.Unmarshal(trimmed, &items); err != nil {
			return prof, fmt.Errorf("parse mcprofiler JSON array: %w", err)
		}
	} else {
		var obj map[string]any
		if err := json.Unmarshal(trimmed, &obj); err != nil {
			return prof, fmt.Errorf("parse mcprofiler JSON object: %w", err)
		}
		if _, hasTrace := obj["traceEvents"].([]any); hasTrace {
			return ParseMcTracerJSON(trimmed)
		}
		extracted := false
		for _, field := range []string{"kernels", "events", "batches"} {
			if arr, ok := obj[field].([]any); ok {
				for _, elem := range arr {
					if m, ok := elem.(map[string]any); ok {
						items = append(items, m)
					}
				}
				extracted = true
				break
			}
		}
		if !extracted {
			items = append(items, obj)
		}
	}

	for _, item := range items {
		if k, ok := parseMcProfKernelMap(item); ok {
			prof.Warnings = append(prof.Warnings, sanitizeMcProfCounters(&k)...)
			prof.Kernels = append(prof.Kernels, k)
		}
	}
	prof.Warnings = dedupStrings(prof.Warnings)
	if len(prof.Kernels) == 0 {
		return prof, fmt.Errorf("no kernel records found in mcprofiler JSON")
	}
	return prof, nil
}

// ParseMcProfilerCSV parses tabular CSV exports derived from mcProfiler reports.
func ParseMcProfilerCSV(raw []byte) (RawProfile, error) {
	prof := RawProfile{Backend: BackendMcProfiler, RawBytes: raw}
	r := csv.NewReader(bytes.NewReader(bytes.TrimSpace(raw)))
	r.FieldsPerRecord = -1
	rows, err := r.ReadAll()
	if err != nil {
		return prof, fmt.Errorf("parse mcprofiler CSV: %w", err)
	}
	if len(rows) < 2 {
		return prof, fmt.Errorf("mcprofiler CSV has insufficient rows (%d)", len(rows))
	}
	header := rows[0]
	for _, rec := range rows[1:] {
		m := make(map[string]any, len(header))
		for i, h := range header {
			if i >= len(rec) {
				break
			}
			m[strings.TrimSpace(h)] = strings.TrimSpace(rec[i])
		}
		if k, ok := parseMcProfKernelMap(m); ok {
			prof.Warnings = append(prof.Warnings, sanitizeMcProfCounters(&k)...)
			prof.Kernels = append(prof.Kernels, k)
		}
	}
	prof.Warnings = dedupStrings(prof.Warnings)
	if len(prof.Kernels) == 0 {
		return prof, fmt.Errorf("no kernel records found in mcprofiler CSV")
	}
	return prof, nil
}

// ParseMcTracerJSON parses Chrome Trace JSON exported by mcTracer/Kineto and extracts
// per-kernel hotspot shares, correlation-based host_launch_gap_us, gpu_idle_ratio,
// comm_overlap_ratio, and framework implicit_glue_pct.
func ParseMcTracerJSON(raw []byte) (RawProfile, error) {
	return parseChromeTraceTimeline(raw, BackendMcProfiler)
}
