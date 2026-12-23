package search

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/probe"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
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
	maxToolErrorBytes = 1500 // compiler or checker text per distinct error in a quick_eval reply
	maxTrialBytes     = 600  // one unsubmitted draft in the feedback of the next turn
	maxTrialDiffBytes = 360
)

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
		m, err := r.measureVia(ctx, route, src, cases)
		if err == nil && len(m.results) > 0 {
			return m, nil
		}
		if err == nil {
			err = fmt.Errorf("the adapter returned no results: %s", strings.Join(sortedReasons(m.missing), "; "))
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

func (r *optimizeRun) measureVia(ctx context.Context, route measureRoute, src string, cases []int) (caseMeasurements, error) {
	out := caseMeasurements{route: route, missing: make(map[int]string)}
	samples := maxInt(2, r.cfg.PairedSamples)
	cacheRoot := r.sourceCacheDir(src)
	if route == routeSingle {
		out.results = make(map[int]adapter.MeasureResult, len(cases))
		for i, cid := range cases {
			mr, err := r.cfg.Adapter.Measure(adapter.MeasureRequest{
				Ctx: ctx, DeviceIndex: r.defaultDev, SourcePath: src, Case: cid, Mode: "public",
				Seed: r.cfg.Seed + cid, Samples: samples, TimingMode: r.cfg.TimingMode,
				FlushBytes: r.cfg.FlushBytes, Monitor: r.cfg.Monitor, CacheRoot: cacheRoot,
			})
			if err != nil {
				out.missing[cid] = err.Error()
				if ctx.Err() != nil {
					break
				}
				continue
			}
			out.results[cid] = mr
			if mr.ErrorStage == "compile" { // the other cases compile the same source
				for _, rest := range cases[i+1:] {
					out.missing[rest] = "not run: the source does not compile"
				}
				break
			}
		}
		return out, ctx.Err()
	}
	req := adapter.MultiMeasureRequest{
		Ctx: ctx, DeviceIndex: r.defaultDev, SourcePath: src, Cases: cases, Mode: "public",
		Seed: r.cfg.Seed, Samples: samples, TimingMode: r.cfg.TimingMode,
		FlushBytes: r.cfg.FlushBytes, Monitor: r.cfg.Monitor, CacheRoot: cacheRoot,
	}
	var err error
	if route == routeResident {
		out.results, err = r.cfg.T1Resident.MeasureMulti(req)
	} else {
		out.results, err = r.cfg.Adapter.MeasureMulti(req)
	}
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

// storeBaseline keeps correct baseline timings per route and fills the archive where it has none.
func (r *optimizeRun) storeBaseline(m caseMeasurements) {
	r.mu.Lock()
	defer r.mu.Unlock()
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
		if !mr.Correct || mr.MedianUs == nil || *mr.MedianUs <= 0 {
			continue
		}
		r.routeBaselineUs[m.route][cid] = *mr.MedianUs
		if r.baselineUs[cid] > 0 {
			continue
		}
		r.baselineUs[cid] = *mr.MedianUs
		if root != nil {
			if root.CaseLatenciesUs == nil {
				root.CaseLatenciesUs = make(map[int]float64)
			}
			root.CaseLatenciesUs[cid] = *mr.MedianUs
		}
	}
}

// baselineFor returns the baseline latency of each case on the given route and measures what is missing.
func (r *optimizeRun) baselineFor(ctx context.Context, route measureRoute, cases []int) map[int]float64 {
	known := func() (map[int]float64, []int) {
		r.mu.Lock()
		defer r.mu.Unlock()
		out := make(map[int]float64, len(cases))
		var missing []int
		for _, cid := range cases {
			if us := r.routeBaselineUs[route][cid]; us > 0 {
				out[cid] = us
			} else {
				missing = append(missing, cid)
			}
		}
		return out, missing
	}
	out, missing := known()
	if len(missing) == 0 {
		return out
	}
	if m, err := r.measureVia(ctx, route, r.cfg.ControlPath, missing); err == nil {
		r.storeBaseline(m)
	}
	out, _ = known()
	return out
}

// quickEvalReport turns raw case results into the reply that the model reads.
func (r *optimizeRun) quickEvalReport(cases []int, m caseMeasurements, base map[int]float64) map[string]any {
	passed := len(cases) > 0
	perCase := make(map[string]any, len(cases))
	var summary []funnel.T1CaseResult
	errCases := make(map[string][]int)
	var errOrder []string
	fail := func(cid int, msg string) {
		passed = false
		if _, seen := errCases[msg]; !seen {
			errOrder = append(errOrder, msg)
		}
		errCases[msg] = append(errCases[msg], cid)
	}
	for _, cid := range cases {
		key := fmt.Sprintf("%d", cid)
		mr, ok := m.results[cid]
		if !ok {
			why := m.missing[cid]
			if why == "" {
				why = "no result"
			}
			perCase[key] = map[string]any{"correct": false, "error_stage": "not_measured"}
			fail(cid, clipMiddle(why, maxToolErrorBytes))
			continue
		}
		entry := map[string]any{"correct": mr.Correct, "error_stage": mr.ErrorStage}
		perCase[key] = entry
		if !mr.Correct {
			msg := strings.TrimSpace(strings.Join([]string{mr.CompileStderr, mr.CheckStderr, mr.SanitizerStderr}, "\n"))
			if msg == "" {
				msg = "incorrect result; the harness printed no detail"
			}
			fail(cid, clipMiddle(msg, maxToolErrorBytes))
			continue
		}
		if mr.MedianUs == nil || *mr.MedianUs <= 0 {
			continue
		}
		entry["median_us"] = *mr.MedianUs
		if b := base[cid]; b > 0 {
			entry["baseline_us"] = b
			entry["speedup"] = round3(b / *mr.MedianUs)
			summary = append(summary, funnel.T1CaseResult{Case: cid, ControlUs: b, CandidateUs: *mr.MedianUs})
		}
	}
	res := map[string]any{"passed": passed, "per_case": perCase, "all_cases": false}
	if len(summary) > 0 {
		var logSum float64
		for _, s := range summary {
			logSum += math.Log(s.ControlUs / s.CandidateUs)
		}
		res["geomean_speedup"] = round3(math.Exp(logSum / float64(len(summary))))
		gain := funnel.WeightedT1GainPctWithMode(summary, r.cfg.CaseWeights, r.cfg.ObjectiveMode)
		res["objective_speedup"] = round3(100 / (100 - gain))
		res["objective"] = objectiveName(r.cfg.ObjectiveMode)
	}
	covered := make(map[int]bool, len(summary))
	for _, s := range summary {
		covered[s.Case] = true
	}
	all := passed
	for _, cid := range r.cfg.Cases {
		all = all && covered[cid]
	}
	res["all_cases"] = all
	if passed && !all {
		res["note"] = fmt.Sprintf("speedups cover %d of %d cases; run quick_eval without `cases` before you submit", len(covered), len(r.cfg.Cases))
	}
	if len(errOrder) > 0 {
		errs := make([]string, 0, len(errOrder))
		for _, msg := range errOrder {
			errs = append(errs, fmt.Sprintf("cases %v: %s", errCases[msg], msg))
		}
		res["errors"] = errs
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
	return strings.ToValidUTF8(s[:half], "") + "\n...[truncated]...\n" + strings.ToValidUTF8(s[len(s)-half:], "")
}

// runBackendProfiler runs a native profiler around the profile command, which executes the candidate.
func (r *optimizeRun) runBackendProfiler(ctx context.Context, backend, srcPath string, cases []int, cacheDir string) (string, error) {
	var parts []string
	var firstErr error
	for _, cid := range cases {
		pp := profiler.NewProfilerProbe("prof-"+backend, profiler.RunConfig{
			Ctx:         ctx,
			Env:         adapter.HeldEnv(ctx),
			Backend:     backend,
			Command:     expandProfileCmd(r.cfg.ProfileCmd, srcPath, cid, cacheDir),
			Verifier:    r.cfg.Verifier,
			ArchSpec:    r.cfg.ArchSpec,
			Cases:       []string{fmt.Sprintf("%d", cid)},
			MemoryStore: r.cfg.MemoryStore,
		})
		rep := pp.Check(ctx)
		summary, _ := rep.Metrics["summary"].(string)
		if rep.Status == probe.StatusFail || summary == "" {
			if firstErr == nil {
				firstErr = fmt.Errorf("case %d: %s", cid, strings.Join(rep.Reasons, "; "))
			}
			continue
		}
		parts = append(parts, fmt.Sprintf("case %d: %s", cid, summary))
	}
	if len(parts) > 0 {
		return strings.Join(parts, "\n"), nil
	}
	return "", firstErr
}
