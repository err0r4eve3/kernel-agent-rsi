package profiler

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// parseJSONIDString decodes numeric or string Chrome Trace pid/tid/correlation values cleanly.
func parseJSONIDString(raw json.RawMessage) string {
	s := strings.TrimSpace(string(raw))
	if s == "" || s == "null" {
		return ""
	}
	if strings.HasPrefix(s, `"`) {
		var out string
		if json.Unmarshal(raw, &out) == nil {
			return strings.TrimSpace(out)
		}
		return strings.Trim(s, `"`)
	}
	return s
}

func isImplicitGlueOp(name string) bool {
	nl := strings.ToLower(strings.TrimSpace(name))
	for _, op := range []string{
		"aten::contiguous",
		"aten::to",
		"aten::_to_copy",
		"aten::copy_",
		"aten::cat",
		"aten::clone",
		"aten::reshape",
	} {
		if nl == op || strings.HasPrefix(nl, op+"(") {
			return true
		}
	}
	return false
}

func isCommOrCopyStreamEvent(name, cat string) bool {
	cl := strings.ToLower(cat)
	nl := strings.ToLower(name)
	for _, tok := range []string{"nccl", "rccl", "mccl", "sdma", "allreduce", "allgather", "reducescatter"} {
		if strings.Contains(nl, tok) || strings.Contains(cl, tok) {
			return true
		}
	}
	return false
}

func extractCorrelationID(args map[string]json.RawMessage) string {
	for _, key := range []string{"correlation", "correlation_id", "co_id", "Correlation", "External id", "external_id"} {
		if raw, ok := args[key]; ok {
			if id := parseJSONIDString(raw); id != "" && (key == "co_id" || id != "0") {
				return id
			}
		}
	}
	return ""
}

func extractSourceHints(args map[string]json.RawMessage) (kernelFile string, stack []string) {
	if len(args) == 0 {
		return "", nil
	}
	for _, key := range []string{"kernel_file", "source_file", "file"} {
		if raw, ok := args[key]; ok {
			if val := parseJSONIDString(raw); val != "" {
				kernelFile = val
				break
			}
		}
	}
	seen := make(map[string]bool)
	addFrame := func(f string) {
		f = strings.TrimSpace(f)
		if f == "" || seen[f] || len(stack) >= 24 {
			return
		}
		seen[f] = true
		stack = append(stack, f)
	}
	for _, key := range []string{"Python stack", "python_stack", "call_stack", "stack"} {
		raw, ok := args[key]
		if !ok {
			continue
		}
		trimmed := strings.TrimSpace(string(raw))
		if trimmed == "" || trimmed == "null" {
			continue
		}
		if strings.HasPrefix(trimmed, "[") {
			var arr []string
			if json.Unmarshal(raw, &arr) == nil {
				for _, item := range arr {
					addFrame(item)
				}
			}
			continue
		}
		if val := parseJSONIDString(raw); val != "" {
			for _, line := range strings.Split(val, "\n") {
				addFrame(line)
			}
		}
	}
	return kernelFile, stack
}

// parseJSONNumberIntFloat parses a json.Number preserving full int64 precision for nanosecond timestamps.
func parseJSONNumberIntFloat(n json.Number) (intVal int64, floatVal float64, isInt bool, ok bool) {
	s := strings.TrimSpace(n.String())
	if s == "" {
		return 0, 0, false, false
	}
	if i, err := strconv.ParseInt(s, 10, 64); err == nil {
		return i, float64(i), true, true
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil {
		return 0, f, false, true
	}
	return 0, 0, false, false
}

func parseDimProduct(raw json.RawMessage) (uint64, bool) {
	if len(raw) == 0 {
		return 0, false
	}
	var dim struct {
		X uint64 `json:"x"`
		Y uint64 `json:"y"`
		Z uint64 `json:"z"`
	}
	if err := json.Unmarshal(raw, &dim); err != nil {
		return 0, false
	}
	if dim.X == 0 && dim.Y == 0 && dim.Z == 0 {
		return 0, false
	}
	if dim.X == 0 {
		dim.X = 1
	}
	if dim.Y == 0 {
		dim.Y = 1
	}
	if dim.Z == 0 {
		dim.Z = 1
	}
	return dim.X * dim.Y * dim.Z, true
}

func extractMcLaunchResources(args map[string]json.RawMessage) (gridCTAs, threadsPerBlock, regsPerThread, smemBytes *uint64) {
	if len(args) == 0 {
		return nil, nil, nil, nil
	}
	if raw, ok := args["grid"]; ok {
		if prod, ok := parseDimProduct(raw); ok && prod > 0 {
			gridCTAs = uintPtr(prod)
		}
	}
	if raw, ok := args["block"]; ok {
		if prod, ok := parseDimProduct(raw); ok && prod > 0 {
			threadsPerBlock = uintPtr(prod)
		}
	}
	if raw, ok := args["mem"]; ok {
		var mem struct {
			RegistersPerThread *uint64 `json:"registers_per_thread"`
			StaticShared       uint64  `json:"static_shared"`
			DynamicShared      uint64  `json:"dynamic_shared"`
		}
		if err := json.Unmarshal(raw, &mem); err == nil {
			if mem.RegistersPerThread != nil && *mem.RegistersPerThread > 0 {
				regsPerThread = uintPtr(*mem.RegistersPerThread)
			}
			totalSmem := mem.StaticShared + mem.DynamicShared
			if totalSmem > 0 || mem.RegistersPerThread != nil {
				smemBytes = uintPtr(totalSmem)
			}
		}
	}
	return gridCTAs, threadsPerBlock, regsPerThread, smemBytes
}

type timelineSpan struct {
	start           float64
	end             float64
	dur             float64
	name            string
	pid             string
	tid             string
	corr            string
	isComm          bool
	isGlue          bool
	opName          string
	kernelFile      string
	callStack       []string
	gridCTAs        *uint64
	threadsPerBlock *uint64
	regsPerThread   *uint64
	smemBytes       *uint64
}

type traceRangeRec struct {
	pid        string
	tid        string
	start      float64
	end        float64
	dur        float64
	name       string
	isGlue     bool
	kernelFile string
	callStack  []string
}

func appendUniqueStrings(dst []string, src []string, limit int) []string {
	if len(src) == 0 || (limit > 0 && len(dst) >= limit) {
		return dst
	}
	seen := make(map[string]bool, len(dst))
	for _, s := range dst {
		seen[s] = true
	}
	for _, s := range src {
		s = strings.TrimSpace(s)
		if s == "" || seen[s] {
			continue
		}
		seen[s] = true
		dst = append(dst, s)
		if limit > 0 && len(dst) >= limit {
			break
		}
	}
	return dst
}

// isHarnessScaffoldKernelName identifies framework-injected timing preload, stream-delay,
// and L2-flush helper kernels so vendor profilers focus strictly on candidate kernels.
func isHarnessScaffoldKernelName(name string) bool {
	low := strings.ToLower(strings.TrimSpace(name))
	for _, marker := range []string{
		"karsi_preload_burn",
		"karsi_stream_delay_spin",
		"karsi_sum_finite",
		"karsi_l2_flush",
		"karsi_flush_l2",
		"karsi_cache_flush",
	} {
		if strings.Contains(low, marker) {
			return true
		}
	}
	return false
}

// parseChromeTraceTimeline parses Chrome Trace / mcTracer (including 3.10.x nanosecond schema)
// / Kineto JSON into per-subkernel hotspot records enriched with correlation-based launch gaps,
// multi-stream comm overlap, framework implicit glue attribution, launch resources, and source hints.
func parseChromeTraceTimeline(raw []byte, backend string) (RawProfile, error) {
	if backend == "" {
		backend = BackendMcProfiler
	}
	prof := RawProfile{Backend: backend, RawBytes: raw}
	var doc struct {
		TraceEvents []struct {
			Name string                     `json:"name"`
			Cat  string                     `json:"cat"`
			Ph   string                     `json:"ph"`
			Ts   json.Number                `json:"ts"`
			Dur  json.Number                `json:"dur"`
			Pid  json.RawMessage            `json:"pid"`
			Tid  json.RawMessage            `json:"tid"`
			Args map[string]json.RawMessage `json:"args"`
		} `json:"traceEvents"`
	}
	dec := json.NewDecoder(bytes.NewReader(bytes.TrimSpace(raw)))
	dec.UseNumber()
	if err := dec.Decode(&doc); err != nil {
		return prof, fmt.Errorf("parse %s timeline JSON: %w", backend, err)
	}

	// First pass: collect decorative view track PIDs first, then detect nanosecond timestamps & minTs.
	viewPids := make(map[string]bool)
	for _, ev := range doc.TraceEvents {
		if ev.Ph == "M" && ev.Name == "process_name" {
			if rawName, ok := ev.Args["name"]; ok {
				pn := strings.ToLower(parseJSONIDString(rawName))
				if strings.Contains(pn, "stream view") || strings.Contains(pn, "queue view") || strings.Contains(pn, "line diagram") {
					viewPids[parseJSONIDString(ev.Pid)] = true
				}
			}
		}
	}

	isNanoTrace := false
	hasMinInt := false
	var minTsInt int64
	hasMinFloat := false
	var minTsFloat float64
	allIntTs := true

	for _, ev := range doc.TraceEvents {
		if ev.Ph != "X" {
			continue
		}
		pid := parseJSONIDString(ev.Pid)
		if viewPids[pid] || strings.HasPrefix(ev.Name, "[queue:") || strings.HasPrefix(ev.Name, "[stream:") {
			continue
		}
		if _, hasComplete := ev.Args["complete_ts"]; hasComplete {
			isNanoTrace = true
		}
		if ti, tf, isInt, ok := parseJSONNumberIntFloat(ev.Ts); ok {
			// Unix epoch in nanoseconds is ~1.7e18 (19 digits); microseconds is ~1.7e15 (16 digits).
			if tf > 1e17 {
				isNanoTrace = true
			}
			if isInt {
				if !hasMinInt || ti < minTsInt {
					hasMinInt = true
					minTsInt = ti
				}
			} else {
				allIntTs = false
			}
			if !hasMinFloat || tf < minTsFloat {
				hasMinFloat = true
				minTsFloat = tf
			}
		}
	}

	scale := 1.0
	if isNanoTrace {
		scale = 0.001
	}
	normalizeTs := func(n json.Number) float64 {
		ti, tf, isInt, ok := parseJSONNumberIntFloat(n)
		if !ok {
			return 0
		}
		if allIntTs && isInt && hasMinInt {
			return float64(ti-minTsInt) * scale
		}
		if hasMinFloat {
			return (tf - minTsFloat) * scale
		}
		return tf * scale
	}
	normalizeDur := func(n json.Number) (float64, bool) {
		ti, tf, isInt, ok := parseJSONNumberIntFloat(n)
		if !ok {
			return 0, false
		}
		if isInt {
			return float64(ti) * scale, ti > 0
		}
		return tf * scale, tf > 0
	}

	type launchRec struct {
		end        float64
		isGlue     bool
		opName     string
		kernelFile string
		callStack  []string
	}

	var cpuOps []traceRangeRec
	var pyFrames []traceRangeRec
	var runtimeLaunches []timelineSpan
	var devSpans []timelineSpan

	for _, ev := range doc.TraceEvents {
		if ev.Ph != "X" {
			continue
		}
		dur, ok := normalizeDur(ev.Dur)
		if !ok || dur <= 0 {
			continue
		}
		pid := parseJSONIDString(ev.Pid)
		if viewPids[pid] || strings.HasPrefix(ev.Name, "[queue:") || strings.HasPrefix(ev.Name, "[stream:") {
			continue
		}
		ts := normalizeTs(ev.Ts)
		tid := parseJSONIDString(ev.Tid)
		cl := strings.ToLower(ev.Cat)
		nl := strings.ToLower(ev.Name)
		corr := extractCorrelationID(ev.Args)
		kFile, kStack := extractSourceHints(ev.Args)

		if strings.Contains(cl, "python") {
			pyFrames = append(pyFrames, traceRangeRec{
				pid:   pid,
				tid:   tid,
				start: ts,
				end:   ts + dur,
				dur:   dur,
				name:  ev.Name,
			})
			continue
		}

		if strings.Contains(cl, "cpu_op") || strings.HasPrefix(nl, "aten::") || strings.Contains(cl, "user_annotation") {
			cpuOps = append(cpuOps, traceRangeRec{
				pid:        pid,
				tid:        tid,
				start:      ts,
				end:        ts + dur,
				dur:        dur,
				name:       ev.Name,
				isGlue:     isImplicitGlueOp(ev.Name),
				kernelFile: kFile,
				callStack:  kStack,
			})
			continue
		}

		_, hasDevID := ev.Args["device_id"]
		_, hasStreamID := ev.Args["stream_id"]
		hasMcDeviceArgs := hasDevID && hasStreamID
		_, hasProcID := ev.Args["process_id"]

		isMcHostLaunch := !hasMcDeviceArgs && hasProcID && (strings.Contains(nl, "launch") ||
			strings.HasPrefix(nl, "mcmemcpy") ||
			strings.HasPrefix(nl, "mcmemset"))

		isRuntime := isMcHostLaunch ||
			strings.Contains(cl, "runtime") ||
			strings.Contains(cl, "driver") ||
			strings.Contains(nl, "launchkernel") ||
			strings.Contains(nl, "mclaunch") ||
			strings.Contains(nl, "culaunch") ||
			strings.Contains(nl, "hipmodulelaunch") ||
			strings.Contains(nl, "cudamemcpyasync") ||
			strings.Contains(nl, "mcmemcpyasync") ||
			strings.Contains(nl, "hipmemcpyasync")
		if isRuntime {
			runtimeLaunches = append(runtimeLaunches, timelineSpan{
				start:      ts,
				end:        ts + dur,
				dur:        dur,
				name:       ev.Name,
				pid:        pid,
				tid:        tid,
				corr:       corr,
				kernelFile: kFile,
				callStack:  kStack,
			})
			continue
		}

		isHostMeta := (!hasMcDeviceArgs && hasProcID) ||
			strings.Contains(cl, "host") ||
			strings.Contains(cl, "cpu") ||
			strings.Contains(cl, "sync") ||
			strings.Contains(nl, "mcdevicesynchronize") ||
			strings.Contains(nl, "cudadevicesynchronize")
		if isHostMeta {
			continue
		}

		isMemCopy := strings.Contains(cl, "gpu_memcpy") ||
			strings.HasPrefix(nl, "memcpy") ||
			strings.HasPrefix(nl, "memset") ||
			strings.Contains(nl, "catarraybatchedcopy")
		isComm := isCommOrCopyStreamEvent(ev.Name, ev.Cat)
		isKernel := hasMcDeviceArgs || strings.Contains(cl, "kernel") || strings.Contains(cl, "gpu") || strings.Contains(cl, "device") || isComm || isMemCopy
		if !isKernel {
			continue
		}
		gridCTAs, threadsPerBlock, regsPerThread, smemBytes := extractMcLaunchResources(ev.Args)
		devSpans = append(devSpans, timelineSpan{
			start:           ts,
			end:             ts + dur,
			dur:             dur,
			name:            ev.Name,
			pid:             pid,
			tid:             tid,
			corr:            corr,
			isComm:          isComm,
			isGlue:          isMemCopy && strings.Contains(nl, "catarraybatchedcopy"),
			kernelFile:      kFile,
			callStack:       kStack,
			gridCTAs:        gridCTAs,
			threadsPerBlock: threadsPerBlock,
			regsPerThread:   regsPerThread,
			smemBytes:       smemBytes,
		})
	}

	if len(devSpans) == 0 {
		return prof, fmt.Errorf("no GPU kernel traceEvents found in mctracer JSON")
	}
	var nonScaffold []timelineSpan
	for _, sp := range devSpans {
		if !isHarnessScaffoldKernelName(sp.name) {
			nonScaffold = append(nonScaffold, sp)
		}
	}
	if len(nonScaffold) > 0 {
		devSpans = nonScaffold
	}

	launchByCorr := make(map[string]launchRec, len(runtimeLaunches))
	for _, lr := range runtimeLaunches {
		if lr.corr == "" {
			continue
		}
		rec := launchRec{
			end:        lr.end,
			kernelFile: lr.kernelFile,
			callStack:  append([]string(nil), lr.callStack...),
		}
		bestOpDur := -1.0
		for _, op := range cpuOps {
			if op.pid == lr.pid && op.tid == lr.tid && lr.start >= op.start && lr.end <= op.end+1.0 {
				if op.isGlue {
					rec.isGlue = true
				}
				if bestOpDur < 0 || op.dur < bestOpDur {
					bestOpDur = op.dur
					rec.opName = op.name
				}
				if rec.kernelFile == "" && op.kernelFile != "" {
					rec.kernelFile = op.kernelFile
				}
				rec.callStack = appendUniqueStrings(rec.callStack, op.callStack, 24)
			}
		}
		var enclosingPy []traceRangeRec
		for _, pf := range pyFrames {
			if pf.pid == lr.pid && pf.tid == lr.tid && lr.start >= pf.start && lr.end <= pf.end+1.0 {
				enclosingPy = append(enclosingPy, pf)
			}
		}
		sort.SliceStable(enclosingPy, func(i, j int) bool { return enclosingPy[i].dur < enclosingPy[j].dur })
		for _, pf := range enclosingPy {
			rec.callStack = appendUniqueStrings(rec.callStack, []string{pf.name}, 24)
		}
		launchByCorr[lr.corr] = rec
	}

	sort.Slice(devSpans, func(i, j int) bool { return devSpans[i].start < devSpans[j].start })

	var totalDur, totalGap, totalGlueDur, totalComputeDur, totalCommOverlap float64
	var corrGaps, interGaps []float64
	maxEnd := devSpans[0].end
	for i := range devSpans {
		sp := &devSpans[i]
		if sp.corr != "" {
			if lr, ok := launchByCorr[sp.corr]; ok {
				if lr.isGlue {
					sp.isGlue = true
				}
				if sp.opName == "" && lr.opName != "" {
					sp.opName = lr.opName
				}
				if sp.kernelFile == "" && lr.kernelFile != "" {
					sp.kernelFile = lr.kernelFile
				}
				sp.callStack = appendUniqueStrings(sp.callStack, lr.callStack, 24)
				if gap := sp.start - lr.end; gap >= 0 {
					corrGaps = append(corrGaps, gap)
				}
			}
		}
		totalDur += sp.dur
		if sp.isGlue {
			totalGlueDur += sp.dur
		}
		if !sp.isComm {
			totalComputeDur += sp.dur
		}
		if i > 0 {
			if sp.start > maxEnd {
				gap := sp.start - maxEnd
				interGaps = append(interGaps, gap)
				totalGap += gap
			} else {
				interGaps = append(interGaps, 0)
			}
		}
		if sp.end > maxEnd {
			maxEnd = sp.end
		}
	}

	// Compute cross-stream communication overlap ratio as the union of communication intervals
	// clipped to each compute span (so two concurrent comm streams never double-count coverage).
	type spanInterval struct {
		start float64
		end   float64
	}
	for _, c := range devSpans {
		if c.isComm {
			continue
		}
		var ivs []spanInterval
		for _, m := range devSpans {
			if !m.isComm || (m.tid != "" && m.tid == c.tid) {
				continue
			}
			ovStart := max(c.start, m.start)
			ovEnd := min(c.end, m.end)
			if ovEnd > ovStart {
				ivs = append(ivs, spanInterval{start: ovStart, end: ovEnd})
			}
		}
		if len(ivs) == 0 {
			continue
		}
		sort.Slice(ivs, func(i, j int) bool {
			if ivs[i].start != ivs[j].start {
				return ivs[i].start < ivs[j].start
			}
			return ivs[i].end < ivs[j].end
		})
		curStart, curEnd := ivs[0].start, ivs[0].end
		for _, iv := range ivs[1:] {
			if iv.start <= curEnd {
				if iv.end > curEnd {
					curEnd = iv.end
				}
			} else {
				totalCommOverlap += curEnd - curStart
				curStart, curEnd = iv.start, iv.end
			}
		}
		totalCommOverlap += curEnd - curStart
	}

	medianOf := func(vals []float64) float64 {
		if len(vals) == 0 {
			return 0
		}
		cp := append([]float64(nil), vals...)
		sort.Float64s(cp)
		mid := len(cp) / 2
		if len(cp)%2 == 1 {
			return cp[mid]
		}
		return 0.5 * (cp[mid-1] + cp[mid])
	}

	// Prefer host-to-device correlation latency when launches are present; fall back to inter-kernel gap.
	medianGap := max(medianOf(interGaps), medianOf(corrGaps))

	wall := maxEnd - devSpans[0].start
	idleRatio := 0.0
	if wall > 0 {
		idleRatio = totalGap / wall
		if idleRatio < 0 {
			idleRatio = 0
		}
		if idleRatio > 1 {
			idleRatio = 1
		}
	}

	type kernelAgg struct {
		name            string
		total           float64
		calls           uint64
		opName          string
		kernelFile      string
		callStack       []string
		gridCTAs        *uint64
		threadsPerBlock *uint64
		regsPerThread   *uint64
		smemBytes       *uint64
	}
	byName := make(map[string]*kernelAgg)
	for _, sp := range devSpans {
		agg, ok := byName[sp.name]
		if !ok {
			agg = &kernelAgg{name: sp.name}
			byName[sp.name] = agg
		}
		agg.total += sp.dur
		agg.calls++
		if agg.opName == "" && sp.opName != "" {
			agg.opName = sp.opName
		}
		if agg.kernelFile == "" && sp.kernelFile != "" {
			agg.kernelFile = sp.kernelFile
		}
		if agg.gridCTAs == nil && sp.gridCTAs != nil {
			agg.gridCTAs = sp.gridCTAs
		}
		if agg.threadsPerBlock == nil && sp.threadsPerBlock != nil {
			agg.threadsPerBlock = sp.threadsPerBlock
		}
		if agg.regsPerThread == nil && sp.regsPerThread != nil {
			agg.regsPerThread = sp.regsPerThread
		}
		if agg.smemBytes == nil && sp.smemBytes != nil {
			agg.smemBytes = sp.smemBytes
		}
		agg.callStack = appendUniqueStrings(agg.callStack, sp.callStack, 24)
	}
	aggs := make([]*kernelAgg, 0, len(byName))
	for _, a := range byName {
		aggs = append(aggs, a)
	}
	sort.Slice(aggs, func(i, j int) bool {
		if aggs[i].total != aggs[j].total {
			return aggs[i].total > aggs[j].total
		}
		return aggs[i].name < aggs[j].name
	})

	gluePct := 0.0
	if totalDur > 0 && totalGlueDur > 0 {
		gluePct = 100.0 * totalGlueDur / totalDur
	}
	commOverlapRatio := 0.0
	if totalComputeDur > 0 && totalCommOverlap > 0 {
		commOverlapRatio = totalCommOverlap / totalComputeDur
		if commOverlapRatio > 1.0 {
			commOverlapRatio = 1.0
		}
	}

	prof.traceHints = make([]kernelTraceHint, 0, len(aggs))
	for idx, agg := range aggs {
		avgDur := agg.total / float64(agg.calls)
		timePct := 0.0
		if totalDur > 0 {
			timePct = 100.0 * agg.total / totalDur
		}
		rawMetrics := map[string]float64{
			"time_pct": timePct,
		}
		if idx == 0 {
			rawMetrics["host_launch_gap_us"] = medianGap
			rawMetrics["gpu_idle_ratio"] = idleRatio
			rawMetrics["mctracer_kernel_cnt"] = float64(len(devSpans))
			rawMetrics["mctracer_wall_span_us"] = wall
			if gluePct > 0 {
				rawMetrics["implicit_glue_pct"] = gluePct
			}
			if commOverlapRatio > 0 {
				rawMetrics["comm_overlap_ratio"] = commOverlapRatio
			}
		}
		prof.Kernels = append(prof.Kernels, verify.ProfileKernelInput{
			Name:               agg.name,
			Calls:              uintPtr(agg.calls),
			DeviceTimeUs:       floatPtr(avgDur),
			GridCTAs:           agg.gridCTAs,
			ThreadsPerBlock:    agg.threadsPerBlock,
			RegistersPerThread: agg.regsPerThread,
			SharedMemBytes:     agg.smemBytes,
			RawMetrics:         rawMetrics,
		})
		prof.traceHints = append(prof.traceHints, kernelTraceHint{
			opName:     agg.opName,
			kernelFile: agg.kernelFile,
			callStack:  agg.callStack,
		})
	}
	if gluePct >= 5.0 {
		prof.Warnings = append(prof.Warnings, fmt.Sprintf(
			"implicit_glue_detected: %.1f%% of GPU time spent in copy/cast/contiguous helper kernels",
			gluePct,
		))
	}
	if commOverlapRatio > 0.25 {
		prof.Warnings = append(prof.Warnings, fmt.Sprintf(
			"comm_stream_overlap: %.1f%% of compute duration overlapped with communication stream",
			commOverlapRatio*100.0,
		))
	}
	return prof, nil
}

// ExtractAmdahlOpsFromTimeline aggregates a Chrome Trace / Kineto / mcTracer JSON timeline
// into total-duration Amdahl operator entries (AutoKernel arXiv:2603.21331), enriched with
// patchability verdicts and mapped source coordinates from searchRoots.
func ExtractAmdahlOpsFromTimeline(raw []byte, searchRoots []string, targetArch string) ([]verify.AmdahlOpInput, error) {
	prof, err := parseChromeTraceTimeline(raw, BackendCustom)
	if err != nil {
		return nil, err
	}
	resolve := newKernelSourceResolver(searchRoots, targetArch)
	ops := make([]verify.AmdahlOpInput, 0, len(prof.Kernels))
	for i, k := range prof.Kernels {
		if k.DeviceTimeUs == nil || *k.DeviceTimeUs <= 0 {
			continue
		}
		calls := uint64(1)
		if k.Calls != nil && *k.Calls > 0 {
			calls = *k.Calls
		}
		totalUs := (*k.DeviceTimeUs) * float64(calls)
		if totalUs <= 0 {
			continue
		}
		res := resolve(&prof, i)
		patchable := res.Patchable
		op := verify.AmdahlOpInput{
			Name:             k.Name,
			DurationUs:       totalUs,
			Patchable:        &patchable,
			NonPatchableKind: res.NonPatchableKind,
			SourceFile:       res.SourceFile,
			SourceSymbol:     res.SourceSymbol,
			ResolutionMethod: res.Method,
		}
		if res.SourceLine > 0 {
			line := res.SourceLine
			op.SourceLine = &line
		}
		ops = append(ops, op)
	}
	if len(ops) == 0 {
		return nil, fmt.Errorf("no positive-duration device kernel events found in timeline JSON")
	}
	return ops, nil
}
