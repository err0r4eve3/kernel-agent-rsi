package profiler

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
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
	for _, key := range []string{"correlation", "correlation_id", "Correlation", "External id", "external_id"} {
		if raw, ok := args[key]; ok {
			if id := parseJSONIDString(raw); id != "" && id != "0" {
				return id
			}
		}
	}
	return ""
}

type timelineSpan struct {
	start  float64
	end    float64
	dur    float64
	name   string
	pid    string
	tid    string
	corr   string
	isComm bool
	isGlue bool
}

// parseChromeTraceTimeline parses Chrome Trace / mcTracer / Kineto JSON into per-subkernel
// hotspot records enriched with correlation-based launch gaps, multi-stream comm overlap,
// and framework implicit glue attribution (copy/cast/contiguous/cat).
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
			Ts   float64                    `json:"ts"`
			Dur  float64                    `json:"dur"`
			Pid  json.RawMessage            `json:"pid"`
			Tid  json.RawMessage            `json:"tid"`
			Args map[string]json.RawMessage `json:"args"`
		} `json:"traceEvents"`
	}
	if err := json.Unmarshal(bytes.TrimSpace(raw), &doc); err != nil {
		return prof, fmt.Errorf("parse %s timeline JSON: %w", backend, err)
	}

	type opRange struct {
		pid   string
		tid   string
		start float64
		end   float64
	}
	type launchRec struct {
		end    float64
		isGlue bool
	}

	var glueOps []opRange
	var runtimeLaunches []timelineSpan
	var devSpans []timelineSpan

	for _, ev := range doc.TraceEvents {
		if ev.Ph != "X" || ev.Dur <= 0 {
			continue
		}
		pid := parseJSONIDString(ev.Pid)
		tid := parseJSONIDString(ev.Tid)
		cl := strings.ToLower(ev.Cat)
		nl := strings.ToLower(ev.Name)
		corr := extractCorrelationID(ev.Args)

		if strings.Contains(cl, "cpu_op") || strings.HasPrefix(nl, "aten::") {
			if isImplicitGlueOp(ev.Name) {
				glueOps = append(glueOps, opRange{
					pid:   pid,
					tid:   tid,
					start: ev.Ts,
					end:   ev.Ts + ev.Dur,
				})
			}
			continue
		}

		isRuntime := strings.Contains(cl, "runtime") ||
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
				start: ev.Ts,
				end:   ev.Ts + ev.Dur,
				dur:   ev.Dur,
				name:  ev.Name,
				pid:   pid,
				tid:   tid,
				corr:  corr,
			})
			continue
		}

		isHostMeta := strings.Contains(cl, "host") ||
			strings.Contains(cl, "cpu") ||
			strings.Contains(cl, "python") ||
			strings.Contains(cl, "sync") ||
			strings.Contains(nl, "mcdevicesynchronize") ||
			strings.Contains(nl, "cudadevicesynchronize")
		if isHostMeta {
			continue
		}

		isMemCopy := strings.Contains(cl, "gpu_memcpy") || strings.Contains(nl, "memcpy dtod") || strings.Contains(nl, "catarraybatchedcopy")
		isComm := isCommOrCopyStreamEvent(ev.Name, ev.Cat)
		isKernel := strings.Contains(cl, "kernel") || strings.Contains(cl, "gpu") || strings.Contains(cl, "device") || isComm || isMemCopy
		if !isKernel {
			continue
		}
		devSpans = append(devSpans, timelineSpan{
			start:  ev.Ts,
			end:    ev.Ts + ev.Dur,
			dur:    ev.Dur,
			name:   ev.Name,
			pid:    pid,
			tid:    tid,
			corr:   corr,
			isComm: isComm,
			isGlue: isMemCopy && strings.Contains(nl, "catarraybatchedcopy"),
		})
	}

	if len(devSpans) == 0 {
		return prof, fmt.Errorf("no GPU kernel traceEvents found in mctracer JSON")
	}

	launchByCorr := make(map[string]launchRec, len(runtimeLaunches))
	for _, lr := range runtimeLaunches {
		if lr.corr == "" {
			continue
		}
		isGlue := false
		for _, g := range glueOps {
			if g.pid == lr.pid && g.tid == lr.tid && lr.start >= g.start && lr.end <= g.end+1.0 {
				isGlue = true
				break
			}
		}
		launchByCorr[lr.corr] = launchRec{
			end:    lr.end,
			isGlue: isGlue,
		}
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
	medianGap := medianOf(interGaps)
	if len(corrGaps) > 0 && len(interGaps) == 0 {
		medianGap = medianOf(corrGaps)
	} else if len(corrGaps) > 0 && medianOf(corrGaps) > medianGap {
		medianGap = medianOf(corrGaps)
	}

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
		name  string
		total float64
		calls uint64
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
			Name:         agg.name,
			Calls:        uintPtr(agg.calls),
			DeviceTimeUs: floatPtr(avgDur),
			RawMetrics:   rawMetrics,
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
// into total-duration Amdahl operator entries (AutoKernel arXiv:2603.21331).
func ExtractAmdahlOpsFromTimeline(raw []byte) ([]verify.AmdahlOpInput, error) {
	prof, err := parseChromeTraceTimeline(raw, BackendCustom)
	if err != nil {
		return nil, err
	}
	ops := make([]verify.AmdahlOpInput, 0, len(prof.Kernels))
	for _, k := range prof.Kernels {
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
		ops = append(ops, verify.AmdahlOpInput{
			Name:       k.Name,
			DurationUs: totalUs,
		})
	}
	if len(ops) == 0 {
		return nil, fmt.Errorf("no positive-duration device kernel events found in timeline JSON")
	}
	return ops, nil
}
