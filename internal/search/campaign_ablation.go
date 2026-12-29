package search

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

const (
	// ablationPairs is even, so that parent and ablated kernel go first equally often and drift cancels.
	ablationPairs = 4
	// Removing one stage rarely removes this much. The compiler more likely found the rest useless as well.
	dceCodeLeft  = 0.4
	dceTimeSaved = 95.0
)

// evalAblation times a kernel with a stage removed against its parent, in alternating order. The time saved
// bounds what any optimization of this stage can gain.
func (r *optimizeRun) evalAblation(ctx context.Context, src, parentPath string, cases []int) (store.SubmissionOutcome, error) {
	start := time.Now()
	if rejected := r.rejectAblationDraft(src); rejected != nil {
		so, err := outcomeJSON(store.SubmissionDone, false, start, rejected)
		so.ZeroGPUT0 = true
		so.GPUMillis = 0
		return so, err
	}
	r.loadBaselineProfile(ctx, true)
	draft, err := r.writeToolDraft(src)
	if err != nil {
		return store.SubmissionOutcome{}, err
	}
	route := routeSingle
	if r.routeAvailable(routeMulti) {
		route = routeMulti // a resident worker always checks results, so it cannot time an ablation
	}
	var parents, ablated []caseMeasurements
	err = r.withDevice(ctx, func(lctx context.Context) error {
		parents, ablated = nil, nil
		timeParent := func() error {
			// The first run checks the parent. The others skip the check, like the runs of the ablated kernel.
			m, err := r.measureVia(lctx, route, parentPath, cases, len(parents) > 0)
			if err != nil {
				return fmt.Errorf("%w: parent measurement failed: %w", adapter.ErrInfra, err)
			}
			parents = append(parents, m)
			return nil
		}
		timeAblated := func() error {
			m, err := r.measureVia(lctx, route, draft, cases, true)
			ablated = append(ablated, m)
			return err
		}
		for i := range ablationPairs {
			steps := []func() error{timeParent, timeAblated}
			if i%2 == 1 {
				slices.Reverse(steps)
			}
			for _, step := range steps {
				if err := step(); err != nil {
					return err
				}
			}
			if i == 0 && len(timedCases(ablated[0], cases)) < len(cases) {
				return nil // it does not run, so more pairs cannot help
			}
		}
		return nil
	})
	if stopsRun(ctx, err) {
		return store.SubmissionOutcome{}, err
	}
	out, jerr := judgeAblation(cases, parents, ablated)
	if jerr != nil {
		return store.SubmissionOutcome{}, jerr
	}
	if out.Verdict == "ABLATION_TIMED" {
		if why := lostKernelCode(r.sourceCacheDir(parentPath), r.sourceCacheDir(draft)); why != "" {
			out.Warnings = append(out.Warnings, dceWarning(why))
		}
	}
	if err != nil {
		out = AblationOutcome{Verdict: "ABLATION_FAILED", Pairs: out.Pairs, Diagnostic: clipMiddle(err.Error(), 2000)}
	}
	return outcomeJSON(store.SubmissionDone, true, start, out)
}

func timedCases(m caseMeasurements, cases []int) []int {
	var out []int
	for _, cid := range cases {
		if us := m.results[cid].MedianUs; us != nil && *us > 0 {
			out = append(out, cid)
		}
	}
	return out
}

func judgeAblation(cases []int, parents, ablated []caseMeasurements) (AblationOutcome, error) {
	out := AblationOutcome{Verdict: "ABLATION_TIMED", Pairs: min(len(parents), len(ablated)),
		Note: "The result may be wrong on purpose. max_gain_pct is the upper bound for this stage, not a gain."}
	parentUs, ablatedUs := make([]float64, out.Pairs), make([]float64, out.Pairs) // sums over all cases, per pair
	for _, cid := range cases {
		if len(parents) == 0 || !parents[0].results[cid].Correct {
			why := ""
			if len(parents) > 0 {
				why = parents[0].missing[cid]
			}
			return out, fmt.Errorf("%w: the parent has no valid timing on case %d: %s", adapter.ErrInfra, cid, why)
		}
		ps, as := make([]float64, out.Pairs), make([]float64, out.Pairs)
		failed := out.Pairs == 0
		for i := range out.Pairs {
			p, a := parents[i].results[cid], ablated[i].results[cid]
			if p.MedianUs == nil || *p.MedianUs <= 0 {
				return out, fmt.Errorf("%w: the parent has no valid timing on case %d: %s", adapter.ErrInfra, cid, parents[i].missing[cid])
			}
			if a.MedianUs == nil || *a.MedianUs <= 0 {
				if failed = true; out.Diagnostic == "" {
					out.Diagnostic = clipMiddle(strings.TrimSpace(strings.Join([]string{ablated[i].missing[cid], a.CompileStderr, a.CheckStderr, a.SanitizerStderr}, "\n")), 2000)
				}
				break
			}
			ps[i], as[i] = *p.MedianUs, *a.MedianUs
			parentUs[i] += ps[i]
			ablatedUs[i] += as[i]
		}
		if failed {
			out.Verdict, out.Note = "ABLATION_FAILED", ""
			continue
		}
		saved := make([]float64, out.Pairs)
		for i := range saved {
			saved[i] = ps[i] - as[i]
		}
		c := AblationCase{Case: cid, ParentUs: round3(middle(ps)), AblatedUs: round3(middle(as)), SavedUs: round3(middle(saved))}
		c.SavedPct, c.LowPct, c.HighPct = savedPct(ps, as)
		out.Cases = append(out.Cases, c)
		if why := deadCodeSuspicion(cid, c.SavedPct, parents[0].results[cid], ablated[0].results[cid]); why != "" {
			out.Warnings = append(out.Warnings, dceWarning(why))
		}
	}
	if out.Verdict == "ABLATION_TIMED" {
		out.SavedPct, out.LowPct, out.HighPct = savedPct(parentUs, ablatedUs)
		if out.Resolved = out.LowPct > 0 || out.HighPct < 0; !out.Resolved {
			out.Note += " The pairs disagree on the sign, so this stage is within the noise."
		}
	}
	return out, nil
}

// savedPct returns the middle, the least and the most time that the pairs saved, in percent of the parent.
func savedPct(parent, ablated []float64) (mid, low, high float64) {
	pct := make([]float64, len(parent))
	for i := range parent {
		pct[i] = 100 * (parent[i] - ablated[i]) / parent[i]
	}
	return round3(middle(pct)), round3(slices.Min(pct)), round3(slices.Max(pct))
}

func middle(v []float64) float64 {
	s := slices.Sorted(slices.Values(v))
	n := len(s)
	return (s[(n-1)/2] + s[n/2]) / 2
}

func dceWarning(why string) string {
	return "DCE_SUSPECTED: " + why + " Keep the inputs and outputs of the removed stage alive, for example by writing a cheap value that depends on them, and ablate again."
}

// lostKernelCode compares the GPU kernels of both sources by name. The parent may hold kernels for cases that
// this ablation did not run, so a missing kernel alone is no sign, unless none is left.
func lostKernelCode(parentDir, ablatedDir string) string {
	parent, ablated := funnel.DeviceKernelSizes(parentDir), funnel.DeviceKernelSizes(ablatedDir)
	if len(parent) > 0 && len(ablated) == 0 {
		return "no GPU kernel is left."
	}
	for _, name := range slices.Sorted(maps.Keys(ablated)) {
		if p, a := parent[name], ablated[name]; float64(a) < dceCodeLeft*float64(p) {
			return fmt.Sprintf("kernel %s has %d bytes of code left of %d.", name, a, p)
		}
	}
	return ""
}

// deadCodeSuspicion says why an ablated kernel may have lost more than the stage that was removed.
func deadCodeSuspicion(cid int, saved float64, p, a adapter.MeasureResult) string {
	ps, ok1 := funnel.CodeSize(funnel.FindArtifactInCache(p.CacheDir, cid))
	as, ok2 := funnel.CodeSize(funnel.FindArtifactInCache(a.CacheDir, cid))
	switch {
	case ok1 && ok2 && float64(as) < dceCodeLeft*float64(ps):
		return fmt.Sprintf("case %d has %d bytes of code left of %d.", cid, as, ps)
	case p.NRegs != nil && a.NRegs != nil && *p.NRegs >= 8 && float64(*a.NRegs) < dceCodeLeft*float64(*p.NRegs):
		return fmt.Sprintf("case %d uses %d registers instead of %d.", cid, *a.NRegs, *p.NRegs)
	case saved >= dceTimeSaved:
		return fmt.Sprintf("case %d lost %.1f%% of its time.", cid, saved)
	}
	return ""
}
