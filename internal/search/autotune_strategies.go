package search

import (
	"context"
	"encoding/json"
	"maps"
	"math"
	"sync"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/evo"
)

// eagleStudyID names a stored firefly pool. A stored objective is only valid for the source and the parameter
// values that it was measured with, so both are part of the name.
func eagleStudyID(prefix string, params map[string][]string, src string) string {
	grid, _ := json.Marshal(params) // sorts the keys
	return prefix + ":" + hashContent(string(grid) + "\x00" + src)[:16]
}

// sweepEagle searches discrete/categorical knob spaces via derivative-free Eagle Strategy
// (Halton warmup + firefly attraction) without requiring matrix inversion.
func (t *tuner) sweepEagle() error {
	keys := orderedParamKeys(t.cfg.Space.Params)
	if len(keys) == 0 {
		return nil
	}
	var specs []evo.ParamSpec
	for _, k := range keys {
		vals := t.cfg.Space.Params[k]
		if len(vals) == 0 {
			continue
		}
		specs = append(specs, evo.ParamSpec{
			Name:       k,
			Type:       evo.ParamCategorical,
			Categories: append([]string(nil), vals...),
		})
	}
	if len(specs) == 0 {
		return nil
	}
	space := evo.Space{Params: specs}
	maxTrials := t.cfg.Space.MaxTrials
	if maxTrials <= 0 {
		maxTrials = min(16, max(4, totalSpaceSize(t.cfg.Space)))
	}
	opt, err := evo.NewEagleOptimizer(space, evo.EagleConfig{
		Seed:         t.cfg.Space.Seed,
		WarmupTrials: min(4, maxTrials),
	})
	if err != nil {
		return err
	}
	studyID := t.cfg.StudyID
	if studyID == "" {
		studyID = eagleStudyID("autotune:"+t.cfg.TemplatePath, t.cfg.Space.Params, t.tmpl)
	}
	if t.cfg.Store != nil {
		_ = opt.LoadFromStore(t.cfg.Ctx, t.cfg.Store, studyID)
	}
	for i := 0; i < maxTrials; i++ {
		trialID, parentFlyID, dna := opt.Suggest()
		params := space.FlattenActive(dna)
		tr, evalErr := t.eval(i, params, t.cfg.MultiFidelity, t.defaultDev)
		if evalErr != nil {
			return evalErr
		}
		t.record(tr)
		opt.Update(trialID, parentFlyID, dna, tr.SpeedupPct, tr.Passed && !tr.Pruned)
	}
	if t.cfg.Store != nil {
		// best-effort: the next sweep of this study starts without these trials
		_ = opt.SaveToStore(t.cfg.Ctx, t.cfg.Store, studyID)
	}
	return nil
}

// sweepCoordinate varies one parameter at a time and keeps the best value found so far.
func (t *tuner) sweepCoordinate() error {
	space := t.cfg.Space
	keys := orderedParamKeys(space.Params)
	cur := make(map[string]string, len(keys))
	for _, k := range keys {
		if len(space.Params[k]) > 0 {
			cur[k] = space.Params[k][0]
		}
	}
	idx := 0
	for _, k := range keys {
		// Only this key varies here, so its trials are known before the first one runs.
		batch := make([]map[string]string, 0, len(space.Params[k]))
		for _, v := range space.Params[k] {
			if space.MaxTrials <= 0 || t.rep.TrialsRun+len(batch) < space.MaxTrials {
				params := maps.Clone(cur)
				params[k] = v
				batch = append(batch, params)
			}
		}
		t.precompile(idx, batch)
		for _, v := range space.Params[k] {
			if space.MaxTrials > 0 && t.rep.TrialsRun >= space.MaxTrials {
				return nil
			}
			params := maps.Clone(cur)
			params[k] = v
			tr, err := t.eval(idx, params, t.cfg.MultiFidelity, t.defaultDev)
			if err != nil {
				return err
			}
			idx++
			if t.record(tr) {
				cur[k] = v
			}
		}
	}
	return nil
}

// sweepList screens a fixed list of assignments, on all GPUs when several are available.
func (t *tuner) sweepList(cfgs []map[string]string) error {
	t.precompile(0, cfgs)
	if len(t.cfg.DeviceIndices) > 1 && t.cfg.MultiFidelity && len(cfgs) > 1 {
		return t.sweepParallel(cfgs)
	}
	for i, params := range cfgs {
		tr, err := t.eval(i, params, t.cfg.MultiFidelity, t.defaultDev)
		if err != nil {
			return err
		}
		t.record(tr)
	}
	return nil
}

// sweepParallel is a bounded multi-GPU T1 worker pool: each worker exclusively owns one GPU device index.
func (t *tuner) sweepParallel(cfgs []map[string]string) error {
	results := make([]TuneTrial, len(cfgs))
	var firstErr error
	var errMu sync.Mutex
	jobs := make(chan int, len(cfgs))
	for i := range cfgs {
		jobs <- i
	}
	close(jobs)
	parent := t.cfg.Ctx
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	t.cfg.Ctx = ctx // the first failure also ends the trials and retry waits on the other GPUs
	defer func() { t.cfg.Ctx = parent }()
	var wg sync.WaitGroup
	for _, dev := range t.cfg.DeviceIndices {
		wg.Add(1)
		go func(devID int) {
			defer wg.Done()
			for i := range jobs {
				tr, err := t.eval(i, cfgs[i], true, devID)
				if err != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					errMu.Unlock()
					cancel()
					return
				}
				results[i] = tr
			}
		}(dev)
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	for _, tr := range results {
		t.record(tr)
	}
	return nil
}

// surrogate predicts the gain of untried assignments from the measured ones.
type surrogate struct {
	feats   [][]float64
	visited []bool
	obs     []surrogateObs
}

type surrogateObs struct {
	idx  int
	gain float64
	ok   bool
}

// sweepSurrogate measures evenly spaced seeds, then follows the surrogate until MaxTrials.
func (t *tuner) sweepSurrogate() error {
	feasible := t.enumerateFeasible(256)
	if len(feasible) == 0 {
		return nil
	}
	maxTrials := t.cfg.Space.MaxTrials
	if maxTrials <= 0 || maxTrials > len(feasible) {
		maxTrials = len(feasible)
	}
	sg := &surrogate{visited: make([]bool, len(feasible))}
	keys := orderedParamKeys(t.cfg.Space.Params)
	for _, p := range feasible {
		sg.feats = append(sg.feats, encodeParams(keys, t.cfg.Space.Params, p))
	}
	seeds := min(4, maxTrials)
	plan := &surrogate{feats: sg.feats, visited: make([]bool, len(feasible))}
	var batch []map[string]string
	for trial := range seeds {
		if pick := plan.seed(trial, seeds); pick >= 0 {
			plan.visited[pick] = true
			batch = append(batch, feasible[pick])
		}
	}
	t.precompile(0, batch)
	for trial := 0; trial < maxTrials; trial++ {
		var pick int
		if trial < seeds {
			pick = sg.seed(trial, seeds)
		} else {
			pick = sg.next()
		}
		if pick < 0 {
			break
		}
		sg.visited[pick] = true
		tr, err := t.eval(trial, feasible[pick], t.cfg.MultiFidelity, t.defaultDev)
		if err != nil {
			return err
		}
		t.record(tr)
		sg.obs = append(sg.obs, surrogateObs{idx: pick, gain: tr.SpeedupPct, ok: tr.Passed})
	}
	return nil
}

// enumerateFeasible lists up to limit grid points and reports the statically infeasible ones as pruned.
func (t *tuner) enumerateFeasible(limit int) []map[string]string {
	space := t.cfg.Space
	space.MaxTrials = limit
	var feasible []map[string]string
	for _, params := range expandGrid(space) {
		if ok, why := checkStaticFeasibility(params, t.cfg.Space, t.cfg.ArchSpec); !ok {
			t.rep.PrunedStatic++
			t.rep.Trials = append(t.rep.Trials, prunedTrial(params, why))
			continue
		}
		feasible = append(feasible, params)
	}
	return feasible
}

// encodeParams maps each value to its position in the parameter's list, scaled to 0..1.
func encodeParams(keys []string, space map[string][]string, p map[string]string) []float64 {
	vec := make([]float64, len(keys))
	for i, k := range keys {
		vals := space[k]
		if len(vals) <= 1 {
			continue
		}
		for j, v := range vals {
			if v == p[k] {
				vec[i] = float64(j) / float64(len(vals)-1)
				break
			}
		}
	}
	return vec
}

// seed returns the n-th of count evenly spaced points, or the next free one after it.
func (sg *surrogate) seed(n, count int) int {
	pick := (n * (len(sg.feats) - 1)) / max(1, count-1)
	for ; pick < len(sg.feats); pick++ {
		if !sg.visited[pick] {
			return pick
		}
	}
	return -1
}

// next maximizes the inverse-distance-weighted mean plus a min-distance exploration bonus.
func (sg *surrogate) next() int {
	bestIdx := -1
	bestScore := math.Inf(-1)
	for i := range sg.feats {
		if sg.visited[i] {
			continue
		}
		wsum, vsum := 0.0, 0.0
		minD := math.Inf(1)
		for _, op := range sg.obs {
			d := euclidean(sg.feats[i], sg.feats[op.idx])
			minD = min(minD, d)
			w := 1.0 / (d*d + 1e-3)
			val := op.gain
			if !op.ok {
				val = -20.0
			}
			wsum += w
			vsum += w * val
		}
		mu := 0.0
		if wsum > 0 {
			mu = vsum / wsum
		}
		if score := mu + 0.35*minD; score > bestScore {
			bestScore = score
			bestIdx = i
		}
	}
	return bestIdx
}

func euclidean(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		d := a[i] - b[i]
		sum += d * d
	}
	return math.Sqrt(sum)
}
