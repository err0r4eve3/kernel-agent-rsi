package search

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// measureRoute names how a set of cases was timed. Latencies are only comparable within one route:
// a warm resident worker and a fresh process do not have the same overhead.
type measureRoute string

const (
	routeResident measureRoute = "resident"
	routeMulti    measureRoute = "multi"
	routeSingle   measureRoute = "single"
)

const (
	maxToolErrorBytes = 1200 // compiler or checker text per distinct error in a quick_eval reply
)

type quickEvalParentKey struct{}
type sweepGPUMeterKey struct{}

type quickEvalParent struct {
	id  string
	src string
}

func withSweepGPUMeter(ctx context.Context, fn func(elapsed time.Duration)) context.Context {
	if fn == nil {
		return ctx
	}
	return context.WithValue(ctx, sweepGPUMeterKey{}, fn)
}

func recordSweepGPUMeter(ctx context.Context, elapsed time.Duration) {
	if fn, ok := ctx.Value(sweepGPUMeterKey{}).(func(time.Duration)); ok && fn != nil {
		fn(elapsed)
	}
}

// auditOracleOut enforces fail-closed oracle verification (missing/unreadable files, nil verifier,
// and IPC errors all fail correctness instead of passing silently).
func (r *optimizeRun) auditOracleOut(path string) (bool, string) {
	if strings.TrimSpace(path) == "" {
		return true, ""
	}
	if r.cfg.Verifier == nil {
		return false, "oracle verifier not configured"
	}
	oa, oerr := funnel.AuditOracleSample(r.cfg.Verifier, path, r.cfg.OracleConfig, r.lookupControlOracle(path))
	if oerr != nil {
		return false, "oracle sample unreadable: " + oerr.Error()
	}
	if !oa.Passed {
		return false, strings.Join(oa.Reasons, "; ")
	}
	return true, ""
}

func withQuickEvalParent(ctx context.Context, id, src string) context.Context {
	if strings.TrimSpace(src) == "" {
		return ctx
	}
	return context.WithValue(ctx, quickEvalParentKey{}, quickEvalParent{id: strings.TrimSpace(id), src: src})
}

// caseMeasurements holds the results of one source over several cases.
type caseMeasurements struct {
	route   measureRoute
	results map[int]adapter.MeasureResult
	missing map[int]string // why a case has no result
}

// measureCases times one source on the given cases for the tool loop. It tries the resident worker,
// then the multi-case adapter, then one adapter call per case when the adapter has no multi-case support.
func (r *optimizeRun) measureCases(ctx context.Context, src string, cases []int) (caseMeasurements, error) {
	var firstErr error
	for _, route := range []measureRoute{routeResident, routeMulti, routeSingle} {
		if !r.routeAvailable(route) {
			continue
		}
		m, err := r.measureVia(ctx, route, src, cases, false)
		if err == nil && len(m.results) > 0 {
			return m, nil
		}
		if err == nil {
			err = fmt.Errorf("the adapter returned no results: %s", strings.Join(sortedReasons(m.missing), "; "))
		}
		// Close T1Resident before falling back to subprocess routes so cached resident tensors
		// never hold tens of GiB of GPU VRAM while cmd_compile / check-multi / bench-multi spawn!
		if route == routeResident && r.cfg.T1Resident != nil {
			_ = r.cfg.T1Resident.Close()
		}
		if firstErr == nil || route != routeResident {
			firstErr = err
		}
		if ctx.Err() != nil {
			break
		}
	}
	if firstErr == nil {
		firstErr = fmt.Errorf("no GPU adapter configured")
	}
	return caseMeasurements{}, firstErr
}

func (r *optimizeRun) preferredMeasureRoute() (measureRoute, bool) {
	for _, route := range []measureRoute{routeResident, routeMulti, routeSingle} {
		if r.routeAvailable(route) {
			return route, true
		}
	}
	return "", false
}

func (r *optimizeRun) routeAvailable(route measureRoute) bool {
	switch route {
	case routeResident:
		return r.cfg.T1Resident != nil
	case routeMulti:
		return r.cfg.Adapter != nil && r.cfg.Adapter.SupportsMultiCase
	default:
		return r.cfg.Adapter != nil && !r.cfg.Adapter.SupportsMultiCase
	}
}

// measureVia times one source on one route. With ablate, the adapter skips the correctness check; the
// resident route does not support this.
func (r *optimizeRun) measureVia(ctx context.Context, route measureRoute, src string, cases []int, ablate bool) (caseMeasurements, error) {
	out := caseMeasurements{route: route, missing: make(map[int]string)}
	samples := 4
	if r.cfg.PairedSamples > 0 {
		samples = max(2, r.cfg.PairedSamples)
	}
	effSeed := r.cfg.EffectiveSeed()
	cacheRoot := r.sourceCacheDir(src)
	effFlush := r.cfg.FlushBytes
	if effFlush <= 0 && (r.cfg.TimingMode == "" || strings.EqualFold(strings.TrimSpace(r.cfg.TimingMode), "cold")) {
		effFlush = funnel.RecommendedFlushBytes(r.cfg.ArchSpec)
	}
	if route == routeSingle {
		started := time.Now()
		out.results = make(map[int]adapter.MeasureResult, len(cases))
		for i, cid := range cases {
			mr, err := r.cfg.Adapter.Measure(adapter.MeasureRequest{
				Ctx: ctx, DeviceIndex: r.defaultDev, SourcePath: src, Case: cid, Mode: "public",
				Seed: effSeed + cid, Samples: samples, TimingMode: r.cfg.TimingMode,
				FlushBytes: effFlush, Monitor: r.cfg.Monitor, CacheRoot: cacheRoot, Ablate: ablate,
			})
			if err != nil {
				out.missing[cid] = err.Error()
				if stopsRun(ctx, err) { // says nothing about the source
					recordSweepGPUMeter(ctx, time.Since(started))
					return out, err
				}
				continue
			}
			out.results[cid] = mr
			if why := r.singleRouteEarlyStopReason(mr, ablate); why != "" {
				for _, rest := range cases[i+1:] {
					out.missing[rest] = why
				}
				break
			}
		}
		if len(cases) > 0 {
			recordSweepGPUMeter(ctx, time.Since(started))
		}
		return out, ctx.Err()
	}
	req := adapter.MultiMeasureRequest{
		Ctx: ctx, DeviceIndex: r.defaultDev, SourcePath: src, Cases: cases, Mode: "public",
		Seed: effSeed, Samples: samples, TimingMode: r.cfg.TimingMode,
		FlushBytes: effFlush, Monitor: r.cfg.Monitor, CacheRoot: cacheRoot, Ablate: ablate,
	}
	started := time.Now()
	var err error
	if route == routeResident {
		out.results, err = r.cfg.T1Resident.MeasureMulti(req)
	} else {
		out.results, err = r.cfg.Adapter.MeasureMulti(req)
	}
	recordSweepGPUMeter(ctx, time.Since(started))
	for _, cid := range cases {
		if _, ok := out.results[cid]; !ok {
			out.missing[cid] = "the adapter returned no result for this case"
		}
	}
	return out, err
}

func sortedReasons(missing map[int]string) []string {
	seen := make(map[string]bool)
	var out []string
	for _, why := range missing {
		if !seen[why] {
			seen[why] = true
			out = append(out, trimMax(why, 400))
		}
	}
	slices.Sort(out)
	return out
}

func preferredMeasureUs(mr adapter.MeasureResult) (float64, bool) {
	if mr.GPUEventUs != nil && *mr.GPUEventUs > 0 {
		return *mr.GPUEventUs, true
	}
	if mr.MedianUs != nil && *mr.MedianUs > 0 {
		return *mr.MedianUs, true
	}
	return 0, false
}

// storeBaseline keeps correct baseline timings per route and fills the archive where it has none.
func (r *optimizeRun) storeBaseline(m caseMeasurements) {
	r.mu.Lock()
	if r.routeBaselineUs == nil {
		r.routeBaselineUs = make(map[measureRoute]map[int]float64)
	}
	if r.routeBaselineUs[m.route] == nil {
		r.routeBaselineUs[m.route] = make(map[int]float64)
	}
	var root *Candidate
	if r.arch != nil {
		root = r.arch.byID["root"]
	}
	for cid, mr := range m.results {
		if !mr.Correct {
			continue
		}
		us, ok := preferredMeasureUs(mr)
		if !ok {
			continue
		}
		r.routeBaselineUs[m.route][cid] = us
		if r.baselineUs[cid] > 0 {
			continue
		}
		r.baselineUs[cid] = us
		if root != nil {
			if root.CaseLatenciesUs == nil {
				root.CaseLatenciesUs = make(map[int]float64)
			}
			root.CaseLatenciesUs[cid] = us
		}
	}
	r.mu.Unlock()
	r.recordControlOracleSamples(m)
	r.saveDiskRouteBaseline(m)
	if len(r.ctrlRaw) > 0 {
		r.storeSourceTimings(string(r.ctrlRaw), m)
	}
}

// storeSourceTimings caches per-case latencies by canonical code hash on the measurement route,
// so promoted drafts become zero-GPU-cost parent baselines in subsequent tool-loop iterations.
func (r *optimizeRun) storeSourceTimings(srcText string, m caseMeasurements) {
	canon := patch.CanonicalCodeHash(srcText)
	if canon == "" {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.routeSourceUs == nil {
		r.routeSourceUs = make(map[measureRoute]map[string]map[int]float64)
	}
	if r.routeSourceUs[m.route] == nil {
		r.routeSourceUs[m.route] = make(map[string]map[int]float64)
	}
	if r.routeSourceUs[m.route][canon] == nil {
		r.routeSourceUs[m.route][canon] = make(map[int]float64)
	}
	for cid, mr := range m.results {
		if !mr.Correct {
			continue
		}
		if us, ok := preferredMeasureUs(mr); ok {
			r.routeSourceUs[m.route][canon][cid] = us
		}
	}
}

// parentBaselineFor returns same-route latencies for a non-root parent source, measuring only missing cases.
func (r *optimizeRun) parentBaselineFor(ctx context.Context, route measureRoute, parentID, parentSrc string, cases []int) (string, map[int]float64) {
	parentID = strings.TrimSpace(parentID)
	if parentID == "" || parentID == "root" || strings.TrimSpace(parentSrc) == "" {
		return "", nil
	}
	canon := patch.CanonicalCodeHash(parentSrc)
	if len(r.ctrlRaw) > 0 && canon == patch.CanonicalCodeHash(string(r.ctrlRaw)) {
		return "", nil
	}
	known := func() (map[int]float64, []int) {
		r.mu.Lock()
		defer r.mu.Unlock()
		out := make(map[int]float64, len(cases))
		var missing []int
		cached := r.routeSourceUs[route][canon]
		for _, cid := range cases {
			if us := cached[cid]; us > 0 {
				out[cid] = us
			} else {
				missing = append(missing, cid)
			}
		}
		return out, missing
	}
	out, missing := known()
	// On a warm resident worker, re-measure non-root parent back-to-back in the same device lock
	// so cross-turn GPU clock/thermal drift never falsely prunes a faster child candidate.
	if route == routeResident {
		missing = cases
	}
	if len(missing) > 0 {
		pPath, err := r.writeToolDraft(parentSrc)
		if err == nil {
			var pm caseMeasurements
			if pm, err = r.measureVia(ctx, route, pPath, missing, false); err == nil {
				r.storeSourceTimings(parentSrc, pm)
			}
		}
		if err != nil && ctx.Err() == nil {
			recordEngineRSIFailure(ctx, r.cfg.Store, r.campaignID, "measure:parent_baseline_failed", err)
		}
		out, _ = known()
	}
	if len(out) == 0 {
		return "", nil
	}
	return parentID, out
}

// baselineFor returns the baseline latency of each case on the given route and measures what is missing.
func (r *optimizeRun) baselineFor(ctx context.Context, route measureRoute, cases []int) map[int]float64 {
	out, _ := r.baselineForWithCacheHit(ctx, route, cases)
	return out
}

func (r *optimizeRun) knownRouteBaseline(route measureRoute, cases []int) (map[int]float64, []int) {
	sameRouteAsScore := (route == routeResident) == (r.cfg.SearchResidentT2 && r.cfg.T1Resident != nil)
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make(map[int]float64, len(cases))
	var missing []int
	var rootLats map[int]float64
	if sameRouteAsScore && r.arch != nil {
		if root := r.arch.byID["root"]; root != nil {
			rootLats = root.CaseLatenciesUs
		}
	}
	for _, cid := range cases {
		us := cmp.Or(r.routeBaselineUs[route][cid], pickIf(sameRouteAsScore, cmp.Or(r.baselineUs[cid], rootLats[cid])))
		if us > 0 {
			out[cid] = us
		} else {
			missing = append(missing, cid)
		}
	}
	return out, missing
}

func pickIf(cond bool, v float64) float64 {
	if cond {
		return v
	}
	return 0
}

func (r *optimizeRun) baselineForWithCacheHit(ctx context.Context, route measureRoute, cases []int) (map[int]float64, bool) {
	out, missing := r.knownRouteBaseline(route, cases)
	if len(missing) > 0 {
		r.loadDiskRouteBaseline(route, missing)
		out, missing = r.knownRouteBaseline(route, cases)
	}
	if len(missing) == 0 {
		return out, len(cases) > 0
	}
	m, err := r.measureVia(ctx, route, r.cfg.ControlPath, missing, false)
	if (err != nil || !hasMeasuredCorrectCases(m, missing)) && route == routeResident && r.cfg.T1Resident != nil && ctx.Err() == nil {
		// Reset T1Resident so cached candidate tensors do not crowd out heavy FP32 reference baselines in VRAM.
		_ = r.cfg.T1Resident.Close()
		m, err = r.measureVia(ctx, route, r.cfg.ControlPath, missing, false)
	}
	if err == nil {
		r.storeBaseline(m)
	}
	out, _ = r.knownRouteBaseline(route, cases)
	return out, false
}

func quickNeedsPairedRootRecheck(rep map[string]any) bool {
	if rep == nil {
		return false
	}
	v, _ := rep["verdict"].(string)
	if v == "PASS_FASTER" {
		return true
	}
	allCases, _ := rep["all_cases"].(bool)
	return v == "PASS_SLOWER_ON_TAIL" && allCases
}

func hasMeasuredCorrectCases(m caseMeasurements, cases []int) bool {
	if len(cases) == 0 {
		return false
	}
	for _, cid := range cases {
		mr, ok := m.results[cid]
		if !ok || !mr.Correct {
			return false
		}
		if _, okUs := preferredMeasureUs(mr); !okUs {
			return false
		}
	}
	return true
}

// sanitizerDetail puts the parsed summary before the raw sanitizer output of a case that failed there, so
// that a length limit cuts the raw output first.
func sanitizerDetail(v *verify.Client, mr adapter.MeasureResult) string {
	if mr.SanitizerPassed == nil || *mr.SanitizerPassed {
		return mr.SanitizerStderr
	}
	_, summary := funnel.SummarizeSanitizer(v, mr.SanitizerStderr)
	return strings.TrimSpace(summary + "\n" + mr.SanitizerStderr)
}

// caseReceipt is one case in the worst_cases list of a quick_eval reply.
type caseReceipt struct {
	ID         int     `json:"id"`
	Correct    bool    `json:"correct"`
	Stage      string  `json:"stage,omitempty"`
	Us         float64 `json:"us,omitempty"`
	GPUEventUs float64 `json:"gpu_event_us,omitempty"`
	WallUs     float64 `json:"wall_us,omitempty"`
	Speedup    float64 `json:"speedup,omitempty"`
}

// quickEvalReport turns raw case results into the compact reply that the model reads. The full
// per-case report goes to a file next to the draft when the reply leaves something out.
func (r *optimizeRun) quickEvalReport(draftPath string, cases []int, m caseMeasurements, base map[int]float64, parentID string, parentBase map[int]float64) map[string]any {
	receipts := make([]caseReceipt, 0, len(cases))
	var summary, parentSummary []funnel.T1CaseResult
	var speedups, caseUs []string
	errCases := make(map[string][]int)
	var errOrder []string
	compileErr, cornerErr, correct, minSpeedup, parentMinSpeedup, logSum := false, false, 0, math.Inf(1), math.Inf(1), 0.0
	var gpuEventLogSum, wallLogSum float64
	var gpuEventCnt, wallCnt int
	var maxRegs, maxSpills *int
	var maxShared *int64
	var cornerPassed *bool
	var cornerErrMsg string
	fail := func(cid int, stage, msg string) {
		receipts = append(receipts, caseReceipt{ID: cid, Stage: stage})
		if _, seen := errCases[msg]; !seen {
			errOrder = append(errOrder, msg)
		}
		errCases[msg] = append(errCases[msg], cid)
	}
	for _, cid := range cases {
		mr, ok := m.results[cid]
		if !ok {
			why := m.missing[cid]
			if why == "" {
				why = "no result"
			}
			fail(cid, "not_measured", why)
			continue
		}
		raiseQuickMaxInt(&maxRegs, mr.NRegs)
		raiseQuickMaxInt(&maxSpills, mr.NSpills)
		raiseQuickMaxInt64(&maxShared, mr.SharedBytes)
		if mr.CornerChecksPassed != nil {
			if cornerPassed == nil {
				v := *mr.CornerChecksPassed
				cornerPassed = &v
			} else if !*mr.CornerChecksPassed {
				v := false
				cornerPassed = &v
			}
		}
		if mr.CornerError != "" && cornerErrMsg == "" {
			cornerErrMsg = mr.CornerError
		}
		if !mr.Correct {
			compileErr = compileErr || strings.Contains(strings.ToLower(mr.ErrorStage), "compile")
			cornerErr = cornerErr || mr.ErrorStage == "corner_check" || (mr.CornerChecksPassed != nil && !*mr.CornerChecksPassed)
			msg := strings.TrimSpace(strings.Join([]string{mr.CornerError, mr.CompileStderr, mr.CheckStderr, sanitizerDetail(r.cfg.Verifier, mr)}, "\n"))
			if msg == "" {
				msg = "incorrect result; the harness printed no detail"
			}
			fail(cid, mr.ErrorStage, msg)
			continue
		}
		if mr.OracleOutPath != "" {
			if okOracle, why := r.auditOracleOut(mr.OracleOutPath); !okOracle {
				fail(cid, "oracle", why+" (hint: keep intermediate activations/products in float32 — e.g. use tl.sigmoid/tl.math.exp and cast to bf16/fp16 only once at final store)")
				continue
			}
		}
		correct++
		rc := caseReceipt{ID: cid, Correct: true}
		effUs, hasUs := preferredMeasureUs(mr)
		if mr.GPUEventUs != nil && *mr.GPUEventUs > 0 {
			rc.GPUEventUs = math.Round(*mr.GPUEventUs*100) / 100
			gpuEventLogSum += math.Log(*mr.GPUEventUs)
			gpuEventCnt++
		}
		if mr.WallUs != nil && *mr.WallUs > 0 {
			rc.WallUs = math.Round(*mr.WallUs*100) / 100
			wallLogSum += math.Log(*mr.WallUs)
			wallCnt++
		}
		if hasUs {
			rc.Us = math.Round(effUs*100) / 100
			if b := base[cid]; b > 0 {
				sp := b / effUs
				rc.Speedup = round3(sp)
				minSpeedup = math.Min(minSpeedup, sp)
				logSum += math.Log(sp)
				speedups = append(speedups, fmt.Sprintf("%d:%.2fx", cid, sp))
				caseUs = append(caseUs, fmt.Sprintf("%d:%.1fus", cid, effUs))
				summary = append(summary, funnel.T1CaseResult{Case: cid, ControlUs: b, CandidateUs: effUs})
			}
			if pb := parentBase[cid]; pb > 0 {
				parentMinSpeedup = math.Min(parentMinSpeedup, pb/effUs)
				parentSummary = append(parentSummary, funnel.T1CaseResult{Case: cid, ControlUs: pb, CandidateUs: effUs})
			}
		}
		receipts = append(receipts, rc)
	}
	passed := len(cases) > 0 && correct == len(cases)
	r.fillQuickCompilerStats(cases, m, &maxRegs, &maxSpills, &maxShared)
	covered := make(map[int]bool, len(summary))
	for _, s := range summary {
		covered[s.Case] = true
	}
	all := passed
	for _, cid := range r.cfg.Cases {
		all = all && covered[cid]
	}
	subset := len(cases) < len(r.cfg.Cases) // what the call asked for; all_cases also needs a pass and a baseline
	res := map[string]any{
		"passed": passed, "all_cases": all, "subset_only": subset,
		"gate": map[string]any{"all_correct": passed, "cases_passed": correct, "cases_total": len(cases)},
	}
	if gpuEventCnt > 0 {
		res["gpu_event_us"] = round3(math.Exp(gpuEventLogSum / float64(gpuEventCnt)))
	}
	if wallCnt > 0 {
		res["wall_us"] = round3(math.Exp(wallLogSum / float64(wallCnt)))
	}
	if maxRegs != nil {
		res["n_regs"] = *maxRegs
	}
	if maxSpills != nil {
		res["n_spills"] = *maxSpills
	}
	if maxShared != nil {
		res["shared_bytes"] = *maxShared
	}
	if cliff := funnel.FormatOccupancyCliff(r.cfg.ArchSpec, maxRegs, maxShared, maxSpills); cliff != "" {
		res["occupancy_cliff"] = cliff
	}
	if cornerPassed != nil {
		res["corner_checks_passed"] = *cornerPassed
	}
	if cornerErrMsg != "" {
		res["corner_error"] = cornerErrMsg
	}
	objective := 0.0
	if len(summary) > 0 {
		gain := funnel.WeightedT1GainPctWithMode(summary, r.cfg.CaseWeights, r.cfg.ObjectiveMode)
		ratio, _ := memory.SpeedupFromReductionPct(gain)
		objective = round3(ratio)
		res["objective"], res["objective_speedup"] = objectiveName(r.cfg.ObjectiveMode), objective
		res["geomean_speedup"] = round3(math.Exp(logSum / float64(len(summary))))
		res["min_speedup"] = round3(minSpeedup)
		res["speedups"] = trimMax(strings.Join(speedups, " "), 400)
		res["case_us"] = trimMax(strings.Join(caseUs, " "), 400)
	}
	parentObjective := 0.0
	if len(parentSummary) > 0 {
		pGain := funnel.WeightedT1GainPctWithMode(parentSummary, r.cfg.CaseWeights, r.cfg.ObjectiveMode)
		ratio, _ := memory.SpeedupFromReductionPct(pGain)
		parentObjective = round3(ratio)
		res["parent_id"] = parentID
		res["parent_speedup"] = parentObjective
		res["parent_min_speedup"] = round3(parentMinSpeedup)
	}
	if len(summary) > 0 {
		candUs := make(map[int]float64, len(summary))
		for _, s := range summary {
			candUs[s.Case] = s.CandidateUs
		}
		buckets, overallSOL, tailRegs := ComputeBucketPerf(cases, base, parentBase, candUs, r.solFloorsUs(), r.cfg.CaseWeights)
		if len(buckets) > 0 {
			res["buckets"] = buckets
			res["weighted_sol"] = overallSOL
			res["weighted_sol_pct"] = math.Round(overallSOL*10000) / 100
			var physSum float64
			var physCnt int
			for _, bp := range buckets {
				if bp.PhysicalRooflinePct > 0 {
					physSum += bp.PhysicalRooflinePct * float64(len(bp.Cases))
					physCnt += len(bp.Cases)
				}
			}
			launchFloor := 14.0
			if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.LaunchFloorUs != nil && *r.cfg.ArchSpec.LaunchFloorUs > 0 {
				launchFloor = *r.cfg.ArchSpec.LaunchFloorUs
			}
			isShortKernel := gpuEventCnt == 0 || math.Exp(gpuEventLogSum/float64(gpuEventCnt)) <= math.Max(120.0, 6.0*launchFloor)
			if physCnt > 0 {
				physPct := math.Round((physSum/float64(physCnt))*100) / 100
				res["physical_roofline_pct"] = physPct
				if physPct < 5.0 && isShortKernel {
					res["launch_bound"] = true
					res["roofline_note"] = "Kernel is launch/dispatch-bound (<5% physical Roofline and short device duration; weighted_sol_pct only scores relative gain vs eager baseline) — cut host/Python dispatch, skip unnecessary copies via views, and use hardware SFU intrinsics."
				}
			} else if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.LaunchFloorUs != nil && *r.cfg.ArchSpec.LaunchFloorUs > 0 && gpuEventCnt > 0 {
				meanGPU := math.Exp(gpuEventLogSum / float64(gpuEventCnt))
				if meanGPU < 3.0*(*r.cfg.ArchSpec.LaunchFloorUs) {
					res["launch_bound"] = true
					res["roofline_note"] = "Kernel runtime is near hardware launch floor (weighted_sol_pct only scores relative gain vs eager baseline) — minimize host/Python dispatch and extra launches."
				}
			}
		}
		if len(tailRegs) > 0 {
			res["tail_regression_cases"] = tailRegs
		}
	}
	var full []string
	for _, msg := range errOrder {
		full = append(full, fmt.Sprintf("cases %v: %s", errCases[msg], msg))
	}
	joinedErrs := strings.ToLower(strings.Join(full, "\n"))
	switch {
	case compileErr:
		res["error_stage"] = "compile"
		res["verdict"], res["diag_hint"] = "FAIL_COMPILE", r.compileHint(joinedErrs)
	case cornerErr:
		res["error_stage"] = "corner_check"
		res["verdict"], res["diag_hint"] = "FAIL_CORNER_CHECK", "Candidate failed parameter corner correctness or fell back to slow PyTorch eager on uncovered kwargs; see corner_error / errors."
	case !passed:
		hint := "At least one case is incorrect or was not measured; see errors."
		primaryCheckFailed := strings.Contains(joinedErrs, "[a]:") || strings.Contains(joinedErrs, "[b]:")
		if primaryCheckFailed {
			hint = "Primary numerical check failed on contiguous inputs [A]/[B] — fix core math/reductions in errors[0] first."
		} else if strings.Contains(joinedErrs, "[strided_view]") {
			hint = "Failed non-contiguous [strided_view] check (inputs are non-contiguous views padded with NaN canaries): pass explicit tensor.stride(0), tensor.stride(1), ... into @triton.jit and compute pointer offsets with real strides instead of assuming contiguous H*D or TOPK row strides (or guard non-contiguous views)."
		}
		res["verdict"], res["diag_hint"] = "FAIL_CHECK", hint
	case len(summary) == 0:
		res["verdict"], res["diag_hint"] = "PASS_UNTIMED", "Correct, but there is no baseline timing to compare with."
	case objective > 1 && len(parentSummary) > 0 && parentObjective < 0.995:
		res["verdict"] = "PASS_SLOWER_THAN_PARENT"
		res["diag_hint"] = fmt.Sprintf("Faster than root baseline (%.3fx), but slower than current parent %s (%.3fx vs parent); improve over parent before submitting.", objective, parentID, parentObjective)
	case objective > 1 && minSpeedup < 0.99:
		res["verdict"], res["diag_hint"] = "PASS_SLOWER_ON_TAIL", "Faster on the objective, but at least one case is slower than 0.99x; check worst_cases."
	case objective > 1:
		res["verdict"] = "PASS_FASTER"
	default:
		res["verdict"], res["diag_hint"] = "PASS_SLOWER", "Correct, but no faster than the baseline; profile it or try a structural change."
	}
	if passed && maxSpills != nil && *maxSpills > 0 {
		spillMsg := fmt.Sprintf("Register spills detected (n_spills=%d): eliminate spills to 0 first by tiling outer reduction/K loops dynamically or splitting wide D across waves while keeping full #pragma unroll on inner loops indexing register arrays (frag[i]).", *maxSpills)
		if strings.EqualFold(filepath.Ext(draftPath), ".py") {
			spillMsg = fmt.Sprintf("Register spills detected (n_spills=%d): eliminate spills to 0 first with dynamic K/reduction tiling (`for k0 in range(0, K, BLOCK_K):`, BLOCK_K=32 or 64, num_stages=1) or sequential phase splits; NEVER use `tl.static_range` (unrolls loop and worsens spills).", *maxSpills)
		}
		res["spill_warning"] = spillMsg
		if cur, ok := res["diag_hint"].(string); ok && strings.TrimSpace(cur) != "" {
			res["diag_hint"] = cur + " " + spillMsg
		} else {
			res["diag_hint"] = spillMsg
		}
	}
	if passed && subset {
		res["note"] = fmt.Sprintf("speedups cover %d of %d cases; run campaign_submit with purpose=\"quick\" and omit cases before full score promotion", len(covered), len(r.cfg.Cases))
	}
	slices.SortStableFunc(receipts, func(a, b caseReceipt) int { // failures first, then the slowest
		if a.Correct != b.Correct {
			if b.Correct {
				return -1
			}
			return 1
		}
		return cmp.Compare(a.Speedup, b.Speedup)
	})
	res["worst_cases"] = receipts[:min(len(receipts), 3)]
	if len(full) > 0 { // the first cause gets the room; a second one only shows that it differs
		errs := []string{clipMiddle(full[0], maxToolErrorBytes)}
		if len(full) > 1 {
			errs = append(errs, clipMiddle(full[1], maxToolErrorBytes/4))
		}
		res["errors"] = errs
		if len(full) > 2 {
			res["errors_omitted"] = len(full) - 2
		}
	}
	if draftPath != "" && (len(cases) > 3 || len(full) > 2) {
		if b, err := json.MarshalIndent(map[string]any{"verdict": res["verdict"], "cases": receipts, "errors": full}, "", "  "); err == nil {
			path := draftPath + ".eval.json"
			if os.WriteFile(path, b, 0o644) == nil {
				res["full_report_path"] = path
			}
		}
	}
	return res
}

func objectiveName(mode string) string {
	if strings.EqualFold(strings.TrimSpace(mode), "geomean") {
		return "geomean"
	}
	return "total_time"
}

func round3(v float64) float64 { return math.Round(v*1000) / 1000 }

// clipMiddle keeps both ends of multi-line tool output: compilers put the first cause at the start,
// Python tracebacks put it at the end.
func clipMiddle(s string, maxBytes int) string {
	s = strings.TrimSpace(s)
	if len(s) <= maxBytes {
		return s
	}
	half := maxBytes / 2
	return verify.ClipHead(s, half) + "\n...[truncated]...\n" + verify.ClipTail(s, half)
}

// compileHint names the next step for a compile failure; errs is the lower-cased error text.
func (r *optimizeRun) compileHint(errs string) string {
	switch {
	case strings.Contains(errs, "compile step timed out"):
		return "The compiler did not finish in time; the source may be valid. Make each kernel cheaper to compile: smaller tl.dot tiles, less loop unrolling, or fewer specialized variants."
	case strings.Contains(errs, "maxnreg was specified but unrecognised"):
		return "This Triton backend has no maxnreg option: remove maxnreg from the kernel launch."
	case strings.Contains(errs, "outofresources") || strings.Contains(errs, "out of resource: shared memory"):
		smemCeil := 65536
		if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.MaxSharedMemPerWorkgroupBytes != nil && *r.cfg.ArchSpec.MaxSharedMemPerWorkgroupBytes > 0 {
			smemCeil = int(*r.cfg.ArchSpec.MaxSharedMemPerWorkgroupBytes)
		}
		return fmt.Sprintf("Shared memory / LDS exceeded hardware CTA ceiling (%d B = %.0f KiB): shrink BLOCK_N / BLOCK_K (e.g. 64->32 or 32->16), set num_stages=1, or process wide D=512 dimensions in 128/256-element chunks instead of loading full [BLOCK, 512] tiles at once.", smemCeil, float64(smemCeil)/1024.0)
	}
	return "Fix the compiler error before tuning performance."
}
