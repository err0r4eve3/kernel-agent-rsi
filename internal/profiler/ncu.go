package profiler

import (
	"bytes"
	"encoding/csv"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// DefaultNCUMetrics is the curated 1-2 pass metric set covering duration, 3-limit occupancy,
// DRAM/SM roofline utilization, L2 hit rate, and top warp issue stall reasons.
const DefaultNCUMetrics = "gpu__time_duration.sum,launch__registers_per_thread,launch__shared_mem_per_block,dram__bytes.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct"

// BuildNCUCommand constructs a canonical `ncu --csv --page raw` invocation compatible with
// Nsight Compute 2025.x (omits deprecated `--units base`).
func BuildNCUCommand(cfg RunConfig) []string {
	bin := cfg.ProfilerBin
	if bin == "" {
		bin = "ncu"
	}
	isReport := len(cfg.Command) == 1 && strings.HasSuffix(cfg.Command[0], ".ncu-rep")
	args := []string{bin, "--csv", "--page", "raw"}
	if isReport {
		if cfg.Metrics != "" && cfg.Metrics != "default" && cfg.Metrics != "all" {
			args = append(args, "--metrics", cfg.Metrics)
		}
		if cfg.KernelName != "" {
			args = append(args, "--kernel-name", cfg.KernelName)
		}
		args = append(args, "-i", cfg.Command[0])
		return args
	}
	args = append(args, "--target-processes", "all")
	if cfg.CaptureRange {
		args = append(args, "--profile-from-start", "off")
	}
	switch m := strings.TrimSpace(cfg.Metrics); m {
	case "":
		args = append(args, "--metrics", DefaultNCUMetrics)
	case "default", "all":
	default:
		args = append(args, "--metrics", m)
	}
	if cfg.KernelName != "" {
		args = append(args, "--kernel-name", cfg.KernelName)
	}
	if cfg.LaunchSkip > 0 {
		args = append(args, "--launch-skip", strconv.Itoa(cfg.LaunchSkip))
	}
	launchCount := cfg.LaunchCount
	if launchCount <= 0 {
		launchCount = 8
	}
	args = append(args, "--launch-count", strconv.Itoa(launchCount))
	args = append(args, "--")
	args = append(args, cfg.Command...)
	return args
}

// ParseNCUCSV parses either `ncu --csv --page raw` (2-row header with units)
// or `ncu --csv --page details` (Metric Name, Metric Unit, Metric Value).
func ParseNCUCSV(raw []byte) (RawProfile, error) {
	prof := RawProfile{Backend: BackendNCU, RawBytes: raw}
	lines := strings.Split(string(raw), "\n")
	var csvLines []string
	started := false
	for _, line := range lines {
		t := strings.TrimSpace(line)
		if t == "" || strings.HasPrefix(t, "==PROF==") || strings.HasPrefix(t, "==WARNING==") || strings.HasPrefix(t, "==ERROR==") || strings.HasPrefix(t, "==DISCONNECTED==") {
			continue
		}
		if !started {
			// Skip child-process stdout lines emitted before the NCU CSV header.
			tl := strings.ToLower(t)
			if strings.Contains(t, ",") && (strings.Contains(tl, "kernel name") || strings.Contains(tl, "metric name")) {
				started = true
			} else {
				continue
			}
		}
		csvLines = append(csvLines, line)
	}
	if len(csvLines) < 2 {
		return prof, fmt.Errorf("ncu CSV has insufficient rows (%d)", len(csvLines))
	}

	r := csv.NewReader(bytes.NewBufferString(strings.Join(csvLines, "\n")))
	r.FieldsPerRecord = -1
	rows, err := r.ReadAll()
	if err != nil {
		return prof, fmt.Errorf("parse ncu CSV: %w", err)
	}
	if len(rows) < 2 {
		return prof, fmt.Errorf("ncu CSV parsed fewer than 2 rows")
	}

	header := rows[0]
	headerLow := make([]string, len(header))
	for i, h := range header {
		headerLow[i] = strings.ToLower(strings.TrimSpace(h))
	}

	isDetails := false
	for _, h := range headerLow {
		if h == "metric name" {
			isDetails = true
			break
		}
	}
	if isDetails {
		return parseNCUDetails(rows, prof)
	}
	return parseNCURaw(rows, headerLow, prof)
}

type sharedMemTracker struct {
	hasTotal      bool
	total         uint64
	totalFallback bool
	static        uint64
	dynamic       uint64
}

func (s *sharedMemTracker) apply(k *verify.ProfileKernelInput) {
	if s.hasTotal {
		k.SharedMemBytes = uintPtr(s.total)
	} else if s.static > 0 || s.dynamic > 0 {
		k.SharedMemBytes = uintPtr(s.static + s.dynamic)
	}
}

func applyNCUMetric(k *verify.ProfileKernelInput, smt *sharedMemTracker, name, unit, valStr string) {
	nl := strings.ToLower(strings.TrimSpace(name))
	if strings.HasPrefix(nl, "device__attribute_") {
		return
	}
	if nl == "kernel name" {
		if k.Name == "" {
			k.Name = strings.TrimSpace(valStr)
		}
		return
	}
	if strings.Contains(nl, "grid_size") || nl == "grid size" {
		if g, ok := parseTupleProduct(valStr); ok {
			k.GridCTAs = uintPtr(g)
		}
		return
	}
	if strings.Contains(nl, "block_size") || nl == "block size" {
		if b, ok := parseTupleProduct(valStr); ok {
			k.ThreadsPerBlock = uintPtr(b)
		}
		return
	}

	v, ok := parseCleanFloat(valStr)
	if !ok {
		return
	}
	if k.RawMetrics == nil {
		k.RawMetrics = make(map[string]float64)
	}
	k.RawMetrics[strings.TrimSpace(name)] = v

	switch {
	case (strings.Contains(nl, "gpu__time_duration") || nl == "duration") && !strings.Contains(nl, ".per_second"):
		if strings.Contains(nl, ".min") || strings.Contains(nl, ".max") {
			return
		}
		if strings.Contains(nl, ".avg") && k.DeviceTimeUs != nil {
			return
		}
		if us, ok := convertToMicros(v, unit); ok {
			k.DeviceTimeUs = floatPtr(us)
		} else if unit == "" {
			k.DeviceTimeUs = floatPtr(v)
		}
	case strings.Contains(nl, "registers_per_thread") || strings.Contains(nl, "registers per thread"):
		if strings.Contains(nl, "max_registers") {
			return
		}
		if strings.Contains(nl, "_allocated") && k.RegistersPerThread != nil {
			return
		}
		if v > 0 {
			k.RegistersPerThread = uintPtr(uint64(v + 0.5))
		}
	case strings.Contains(nl, "shared_mem_per_block") || strings.Contains(nl, "shared memory per block"):
		if strings.Contains(nl, "_driver") || strings.Contains(nl, "_config_size") {
			return
		}
		bval := v
		if bb, ok := convertToBytes(v, unit); ok {
			bval = bb
		}
		if bval >= 0 {
			u := uint64(bval + 0.5)
			if strings.Contains(nl, "static shared") || strings.HasSuffix(nl, "_static") {
				smt.static = u
			} else if strings.Contains(nl, "dynamic shared") || strings.HasSuffix(nl, "_dynamic") {
				smt.dynamic = u
			} else if strings.Contains(nl, "_allocated") {
				if !smt.hasTotal {
					smt.hasTotal = true
					smt.totalFallback = true
					smt.total = u
				}
			} else if !smt.hasTotal || smt.totalFallback {
				smt.hasTotal = true
				smt.totalFallback = false
				smt.total = u
			}
		}
	case strings.Contains(nl, "dram__bytes") && !strings.Contains(nl, ".per_second"):
		if strings.Contains(nl, ".min") || strings.Contains(nl, ".max") {
			return
		}
		if strings.Contains(nl, ".avg") && k.DRAMBytes != nil {
			return
		}
		if bb, ok := convertToBytes(v, unit); ok {
			k.DRAMBytes = floatPtr(bb)
		} else {
			k.DRAMBytes = floatPtr(v)
		}
	case strings.Contains(nl, "sm__throughput") || strings.Contains(nl, "compute (sm) throughput"):
		if strings.Contains(nl, ".min") || strings.Contains(nl, ".max") || strings.Contains(nl, ".sum") {
			return
		}
		k.ComputePct = floatPtr(v)
	case strings.Contains(nl, "dram__throughput") || strings.Contains(nl, "memory throughput"):
		if strings.Contains(nl, ".min") || strings.Contains(nl, ".max") || strings.Contains(nl, ".sum") {
			return
		}
		k.MemoryPct = floatPtr(v)
	case strings.Contains(nl, "lts__t_sector_hit_rate") || strings.Contains(nl, "l2 cache hit rate"):
		k.L2HitPct = floatPtr(v)
	case strings.Contains(nl, "smsp__warp_issue_stalled_"):
		// Extract reason between `smsp__warp_issue_stalled_` and next `.` or `_per_`.
		rest := strings.TrimPrefix(nl[strings.Index(nl, "smsp__warp_issue_stalled_"):], "smsp__warp_issue_stalled_")
		reason := rest
		if idx := strings.IndexAny(reason, ". "); idx > 0 {
			reason = reason[:idx]
		}
		if idx := strings.Index(reason, "_per_"); idx > 0 {
			reason = reason[:idx]
		}
		if reason != "" && v > 0 {
			upsertStallSample(k, reason, v)
		}
	case strings.HasPrefix(nl, "stall_") || strings.HasPrefix(nl, "stall "):
		reason := strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(nl, "stall_"), "stall "))
		if reason != "" && v > 0 {
			upsertStallSample(k, reason, v)
		}
	}
}

func upsertStallSample(k *verify.ProfileKernelInput, reason string, pct float64) {
	if pct <= 0 {
		return
	}
	for i := range k.StallTop {
		if strings.EqualFold(k.StallTop[i].Reason, reason) {
			if pct > k.StallTop[i].Pct {
				k.StallTop[i].Pct = pct
			}
			trimTopStalls(k)
			return
		}
	}
	k.StallTop = append(k.StallTop, verify.StallSample{Reason: reason, Pct: pct})
	trimTopStalls(k)
}

func trimTopStalls(k *verify.ProfileKernelInput) {
	sort.Slice(k.StallTop, func(i, j int) bool {
		if k.StallTop[i].Pct != k.StallTop[j].Pct {
			return k.StallTop[i].Pct > k.StallTop[j].Pct
		}
		return k.StallTop[i].Reason < k.StallTop[j].Reason
	})
	if len(k.StallTop) > 5 {
		k.StallTop = k.StallTop[:5]
	}
}

func parseNCURaw(rows [][]string, headerLow []string, prof RawProfile) (RawProfile, error) {
	// Detect optional 2nd row containing units (ncu --csv --page raw always emits a units row).
	units := make([]string, len(headerLow))
	dataStart := 1
	if len(rows) >= 3 {
		isUnitsRow := false
		for i, cell := range rows[1] {
			cl := strings.ToLower(strings.TrimSpace(cell))
			switch cl {
			case "ns", "us", "ms", "s", "nsecond", "usecond", "msecond", "second",
				"byte", "bytes", "byte/block", "bytes/block", "kbyte", "mbyte", "gbyte",
				"gbyte/second", "tbyte/second", "cycle/nsecond",
				"%", "register/thread", "register", "cycle",
				"inst", "sector", "request", "block", "thread", "warp",
				"hz", "khz", "mhz", "ghz":
				isUnitsRow = true
			}
			if i < len(units) {
				units[i] = strings.TrimSpace(cell)
			}
		}
		if isUnitsRow {
			dataStart = 2
		}
	}

	for _, rec := range rows[dataStart:] {
		if len(rec) == 0 {
			continue
		}
		k := verify.ProfileKernelInput{}
		var smt sharedMemTracker
		for i, val := range rec {
			if i >= len(rows[0]) {
				break
			}
			unit := ""
			if i < len(units) {
				unit = units[i]
			}
			applyNCUMetric(&k, &smt, rows[0][i], unit, val)
		}
		smt.apply(&k)
		if k.Name == "" && len(k.RawMetrics) == 0 && k.GridCTAs == nil && k.ThreadsPerBlock == nil {
			continue
		}
		if k.Name == "" {
			k.Name = fmt.Sprintf("kernel_%d", len(prof.Kernels))
		}
		prof.Kernels = append(prof.Kernels, k)
	}
	return prof, nil
}

func parseNCUDetails(rows [][]string, prof RawProfile) (RawProfile, error) {
	idx := map[string]int{}
	for i, h := range rows[0] {
		idx[strings.ToLower(strings.TrimSpace(h))] = i
	}
	nameCol, okN := idx["kernel name"]
	mNameCol, okM := idx["metric name"]
	mUnitCol, okU := idx["metric unit"]
	mValCol, okV := idx["metric value"]
	if !okM || !okV {
		return prof, fmt.Errorf("ncu details CSV missing Metric Name/Metric Value columns")
	}

	byKernel := map[string]*verify.ProfileKernelInput{}
	smByKernel := map[string]*sharedMemTracker{}
	var order []string
	for _, rec := range rows[1:] {
		if mNameCol >= len(rec) || mValCol >= len(rec) {
			continue
		}
		kname := "kernel_0"
		if okN && nameCol < len(rec) && strings.TrimSpace(rec[nameCol]) != "" {
			kname = strings.TrimSpace(rec[nameCol])
		}
		k, exists := byKernel[kname]
		if !exists {
			k = &verify.ProfileKernelInput{Name: kname}
			byKernel[kname] = k
			smByKernel[kname] = &sharedMemTracker{}
			order = append(order, kname)
		}
		unit := ""
		if okU && mUnitCol < len(rec) {
			unit = rec[mUnitCol]
		}
		applyNCUMetric(k, smByKernel[kname], rec[mNameCol], unit, rec[mValCol])
	}
	for _, kname := range order {
		k := byKernel[kname]
		smByKernel[kname].apply(k)
		prof.Kernels = append(prof.Kernels, *k)
	}
	return prof, nil
}
