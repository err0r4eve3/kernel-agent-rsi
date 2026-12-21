package search

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TuneSpace defines discrete hyperparameter combinations for template placeholders (`{{KEY}}`),
// `#define KEY`, `constexpr ... KEY = ...;`, or `/* KARSI_PARAM:KEY */`.
type TuneSpace struct {
	Params       map[string][]string `json:"params"`
	Strategy     string              `json:"strategy"` // grid | random | coordinate | surrogate
	MaxTrials    int                 `json:"max_trials,omitempty"`
	Seed         int64               `json:"seed,omitempty"`
	ThreadsParam string              `json:"threads_param,omitempty"`
	RegsParam    string              `json:"regs_param,omitempty"`
	SmemParam    string              `json:"smem_param,omitempty"`
}

// TuneTrial records one screened parameter assignment.
type TuneTrial struct {
	Params          map[string]string      `json:"params"`
	Stage           string                 `json:"stage"`
	Passed          bool                   `json:"passed"`
	Pruned          bool                   `json:"pruned,omitempty"`
	PruneWhy        string                 `json:"prune_reason,omitempty"`
	SpeedupPct      float64                `json:"speedup_pct"`
	Verdict         string                 `json:"verdict"`
	CandPath        string                 `json:"cand_path,omitempty"`
	EpisodeID       string                 `json:"episode_id,omitempty"`
	Verdicts        []verify.VerdictResult `json:"verdicts,omitempty"`
	CaseLatenciesUs map[int]float64        `json:"case_latencies_us,omitempty"`
	CaseVerdicts    map[int]string         `json:"case_verdicts,omitempty"`
	CaseBaselineUs  map[int]float64        `json:"case_baseline_us,omitempty"`
}

// TuneReport summarizes an autotune sweep (including static feasibility pruning & multi-fidelity promotion).
type TuneReport struct {
	Strategy            string                 `json:"strategy"`
	TotalSpace          int                    `json:"total_space"`
	PrunedStatic        int                    `json:"pruned_static"`
	TrialsRun           int                    `json:"trials_run"`
	T1Screened          int                    `json:"t1_screened"`
	T2Verified          int                    `json:"t2_verified"`
	BestParams          map[string]string      `json:"best_params,omitempty"`
	BestGain            float64                `json:"best_gain_pct"`
	BestCandPath        string                 `json:"best_cand_path,omitempty"`
	BestEpisodeID       string                 `json:"best_episode_id,omitempty"`
	BestVerdicts        []verify.VerdictResult `json:"best_verdicts,omitempty"`
	BestCaseLatenciesUs map[int]float64        `json:"best_case_latencies_us,omitempty"`
	BestCaseVerdicts    map[int]string         `json:"best_case_verdicts,omitempty"`
	BestCaseBaselineUs  map[int]float64        `json:"best_case_baseline_us,omitempty"`
	Trials              []TuneTrial            `json:"trials"`
}

type TuneConfig struct {
	TemplatePath  string
	ControlPath   string
	Cases         []int
	Space         TuneSpace
	Adapter       *adapter.Runner
	T1Resident    *adapter.ResidentWorker
	Verifier      *verify.Client
	MemoryStore   *memory.Store
	ArchSpec      *verify.ArchSpec
	MultiFidelity bool
	PromoteTopK   int
	CacheFile     string
	OutputDir     string
	SkipT0        bool
	TimingMode    string
	FlushBytes    int64
	PairedProcs   int
	PairedSample  int
	Monitor         string
	DeviceIndices   []int
	Policy          *verify.PreflightPolicy
	CaseWeights     map[int]float64
	Seed            int
	SharedCacheRoot string
}

func renderTemplate(tmpl string, params map[string]string) string {
	out, _, err := patch.ApplyParamOverrides(tmpl, params)
	if err == nil {
		return out
	}
	// Preserve fallback replacement for partial templates that contain only `{{KEY}}`.
	res := tmpl
	for k, v := range params {
		res = strings.ReplaceAll(res, "{{"+k+"}}", v)
	}
	return res
}

func orderedParamKeys(params map[string][]string) []string {
	keys := make([]string, 0, len(params))
	for k := range params {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func totalSpaceSize(space TuneSpace) int {
	if len(space.Params) == 0 {
		return 0
	}
	prod := 1
	for _, vals := range space.Params {
		if len(vals) == 0 {
			continue
		}
		if prod > 1_000_000/len(vals) {
			return 1_000_000
		}
		prod *= len(vals)
	}
	return prod
}

func checkStaticFeasibility(params map[string]string, space TuneSpace, arch *verify.ArchSpec) (bool, string) {
	if arch == nil {
		return true, ""
	}
	if space.ThreadsParam != "" {
		if raw, ok := params[space.ThreadsParam]; ok {
			t, err := strconv.ParseUint(strings.TrimSpace(raw), 10, 64)
			if err != nil || t == 0 {
				return false, fmt.Sprintf("invalid %s=%q", space.ThreadsParam, raw)
			}
			if arch.MaxThreadsPerCU != nil && *arch.MaxThreadsPerCU > 0 && t > *arch.MaxThreadsPerCU {
				return false, fmt.Sprintf("%s=%d > max_threads_per_cu=%d", space.ThreadsParam, t, *arch.MaxThreadsPerCU)
			}
			if arch.WarpSize != nil && *arch.WarpSize > 0 && t%*arch.WarpSize != 0 {
				return false, fmt.Sprintf("%s=%d not divisible by warp_size=%d", space.ThreadsParam, t, *arch.WarpSize)
			}
		}
	}
	if space.SmemParam != "" {
		if raw, ok := params[space.SmemParam]; ok {
			s, err := strconv.ParseUint(strings.TrimSpace(raw), 10, 64)
			if err != nil {
				return false, fmt.Sprintf("invalid %s=%q", space.SmemParam, raw)
			}
			if arch.MaxSharedMemPerCUBytes != nil && *arch.MaxSharedMemPerCUBytes > 0 && s > *arch.MaxSharedMemPerCUBytes {
				return false, fmt.Sprintf("%s=%d > max_shared_mem_per_cu_bytes=%d", space.SmemParam, s, *arch.MaxSharedMemPerCUBytes)
			}
		}
	}
	if space.RegsParam != "" && space.ThreadsParam != "" && arch.MaxRegsPerCU != nil && *arch.MaxRegsPerCU > 0 {
		rawR, okR := params[space.RegsParam]
		rawT, okT := params[space.ThreadsParam]
		if okR && okT {
			r, errR := strconv.ParseUint(strings.TrimSpace(rawR), 10, 64)
			t, errT := strconv.ParseUint(strings.TrimSpace(rawT), 10, 64)
			if errR != nil || errT != nil || r == 0 || t == 0 {
				return false, fmt.Sprintf("invalid %s=%q or %s=%q", space.ThreadsParam, rawT, space.RegsParam, rawR)
			}
			if t > (*arch.MaxRegsPerCU)/r {
				return false, fmt.Sprintf("%s*%s=%d > max_regs_per_cu=%d", space.ThreadsParam, space.RegsParam, t*r, *arch.MaxRegsPerCU)
			}
		}
	}
	return true, ""
}

func expandGrid(space TuneSpace) []map[string]string {
	keys := orderedParamKeys(space.Params)
	if len(keys) == 0 {
		return nil
	}
	var out []map[string]string
	var rec func(idx int, cur map[string]string)
	rec = func(idx int, cur map[string]string) {
		if space.MaxTrials > 0 && len(out) >= space.MaxTrials {
			return
		}
		if idx == len(keys) {
			cp := make(map[string]string, len(cur))
			for k, v := range cur {
				cp[k] = v
			}
			out = append(out, cp)
			return
		}
		k := keys[idx]
		for _, v := range space.Params[k] {
			cur[k] = v
			rec(idx+1, cur)
			if space.MaxTrials > 0 && len(out) >= space.MaxTrials {
				return
			}
		}
	}
	rec(0, map[string]string{})
	return out
}

func expandRandom(space TuneSpace) []map[string]string {
	keys := orderedParamKeys(space.Params)
	if len(keys) == 0 {
		return nil
	}
	n := space.MaxTrials
	if n <= 0 {
		n = 8
	}
	seed := space.Seed
	if seed == 0 {
		seed = 42
	}
	rng := rand.New(rand.NewSource(seed))
	out := make([]map[string]string, 0, n)
	seen := make(map[string]bool)
	for i := 0; i < n*4 && len(out) < n; i++ {
		cfg := make(map[string]string, len(keys))
		var sig strings.Builder
		for _, k := range keys {
			vals := space.Params[k]
			if len(vals) == 0 {
				continue
			}
			v := vals[rng.Intn(len(vals))]
			cfg[k] = v
			sig.WriteString(k + "=" + v + ";")
		}
		if !seen[sig.String()] {
			seen[sig.String()] = true
			out = append(out, cfg)
		}
	}
	return out
}

// meanVerdictGain returns the total-time reduction across cases (not the mean of per-case
// percentages, which lets a small case dominate) and the worst verdict by severity.
func meanVerdictGain(verdicts []verify.VerdictResult) (float64, string) {
	return weightedVerdictGain(verdicts, nil)
}

func weightedVerdictGain(verdicts []verify.VerdictResult, weights map[int]float64) (float64, string) {
	if len(verdicts) == 0 {
		return 0, "UNKNOWN"
	}
	agg := funnel.AggregateVerdicts(verdicts, weights)
	return agg.GainPct, agg.WorstVerdict
}

func meanT1GainPct(summary []funnel.T1CaseResult) float64 {
	if len(summary) == 0 {
		return 0
	}
	sum := 0.0
	cnt := 0
	for _, s := range summary {
		if s.ControlUs > 0 && s.CandidateUs > 0 {
			sum += 100.0 * (1.0 - s.CandidateUs/s.ControlUs)
			cnt++
		}
	}
	if cnt == 0 {
		return 0
	}
	return sum / float64(cnt)
}

func paramsKey(p map[string]string) string {
	keys := make([]string, 0, len(p))
	for k := range p {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, len(keys))
	for i, k := range keys {
		parts[i] = k + "=" + p[k]
	}
	return strings.Join(parts, ",")
}

// RunAutotune decouples discrete parameter sweeps from LLM structural edits,
// optionally pruning infeasible hardware configs statically and screening with
// multi-fidelity T1 -> Top-K fresh isolated T2 promotion.
func RunAutotune(cfg TuneConfig) (TuneReport, error) {
	raw, err := os.ReadFile(cfg.TemplatePath)
	if err != nil {
		return TuneReport{}, err
	}
	tmpl := string(raw)
	strat := strings.ToLower(strings.TrimSpace(cfg.Space.Strategy))
	if strat == "" {
		strat = "grid"
	}
	outDir := cfg.OutputDir
	if outDir == "" {
		outDir, err = os.MkdirTemp("", "karsi-tune-*")
		if err != nil {
			return TuneReport{}, err
		}
	}
	_ = os.MkdirAll(outDir, 0o755)
	cacheFile := cfg.CacheFile
	if cacheFile == "" {
		cacheFile = filepath.Join(outDir, "t1-cache.json")
	}

	rep := TuneReport{
		Strategy:   strat,
		TotalSpace: totalSpaceSize(cfg.Space),
	}
	ext := filepath.Ext(cfg.TemplatePath)
	if ext == "" {
		ext = ".txt"
	}

	promoteK := cfg.PromoteTopK
	if promoteK <= 0 {
		promoteK = 2
	}
	defaultDev := 0
	if len(cfg.DeviceIndices) > 0 {
		defaultDev = cfg.DeviceIndices[0]
	}

	var repMu sync.Mutex
	evalOne := func(idx int, params map[string]string, t1Only bool, devIdx int) (TuneTrial, error) {
		if ok, why := checkStaticFeasibility(params, cfg.Space, cfg.ArchSpec); !ok {
			repMu.Lock()
			rep.PrunedStatic++
			repMu.Unlock()
			return TuneTrial{
				Params:   params,
				Stage:    "STATIC_PRUNE",
				Passed:   false,
				Pruned:   true,
				PruneWhy: why,
				Verdict:  "PRUNED_STATIC",
			}, nil
		}
		candPath := filepath.Join(outDir, fmt.Sprintf("trial_%03d%s", idx, ext))
		rendered := renderTemplate(tmpl, params)
		if err := os.WriteFile(candPath, []byte(rendered), 0o644); err != nil {
			return TuneTrial{}, err
		}
		lam := 0.5
		srep, err := funnel.RunScreen(funnel.ScreenConfig{
			ControlPath:   cfg.ControlPath,
			CandidatePath: candPath,
			Cases:         cfg.Cases,
			Adapter:       cfg.Adapter,
			T1Resident:    cfg.T1Resident,
			Verifier:      cfg.Verifier,
			MemoryStore: func() *memory.Store {
				if t1Only {
					return nil
				}
				return cfg.MemoryStore
			}(),
			ArchSpec:        cfg.ArchSpec,
			Family:          "autotune",
			CacheFile:       cacheFile,
			OutputDir:       filepath.Join(outDir, fmt.Sprintf("out_%03d", idx)),
			SharedCacheRoot: cfg.SharedCacheRoot,
			Policy:          cfg.Policy,
			CaseWeights:     cfg.CaseWeights,
			Seed:            cfg.Seed,
			SkipT0:          cfg.SkipT0,
			T1Only:          t1Only,
			TimingMode:      cfg.TimingMode,
			FlushBytes:      cfg.FlushBytes,
			PairedProcs:     cfg.PairedProcs,
			PairedSamples:   cfg.PairedSample,
			Monitor:         cfg.Monitor,
			DeviceIndex:     devIdx,
			EarlyStopLambda: &lam,
		})
		if err != nil {
			return TuneTrial{}, err
		}
		if t1Only {
			repMu.Lock()
			rep.T1Screened++
			repMu.Unlock()
			g := meanT1GainPct(srep.T1Summary)
			verdict := "T1_SCREENED"
			if !srep.Passed {
				verdict = "REJECTED_" + srep.StageReached
			}
			return TuneTrial{
				Params:     params,
				Stage:      srep.StageReached,
				Passed:     srep.Passed,
				SpeedupPct: g,
				Verdict:    verdict,
				CandPath:   candPath,
			}, nil
		}
		repMu.Lock()
		rep.T2Verified++
		repMu.Unlock()
		gain, verdict := meanVerdictGain(srep.Verdicts)
		if len(srep.Verdicts) == 0 {
			verdict = "REJECTED_" + srep.StageReached
		}
		caseLats, caseVerds, caseBases := extractCaseMetrics(srep.Verdicts)
		return TuneTrial{
			Params:          params,
			Stage:           srep.StageReached,
			Passed:          srep.Passed,
			SpeedupPct:      gain,
			Verdict:         verdict,
			CandPath:        candPath,
			EpisodeID:       srep.EpisodeRecorded,
			Verdicts:        srep.Verdicts,
			CaseLatenciesUs: caseLats,
			CaseVerdicts:    caseVerds,
			CaseBaselineUs:  caseBases,
		}, nil
	}

	setBest := func(tr TuneTrial) {
		rep.BestGain = tr.SpeedupPct
		rep.BestParams = tr.Params
		rep.BestCandPath = tr.CandPath
		rep.BestEpisodeID = tr.EpisodeID
		rep.BestVerdicts = tr.Verdicts
		rep.BestCaseLatenciesUs = tr.CaseLatenciesUs
		rep.BestCaseVerdicts = tr.CaseVerdicts
		rep.BestCaseBaselineUs = tr.CaseBaselineUs
	}

	promoteWinners := func(screened []TuneTrial) error {
		var cands []TuneTrial
		seen := make(map[string]bool)
		for _, tr := range screened {
			if tr.Pruned || !tr.Passed {
				continue
			}
			k := paramsKey(tr.Params)
			if seen[k] {
				continue
			}
			seen[k] = true
			cands = append(cands, tr)
		}
		sort.Slice(cands, func(i, j int) bool { return cands[i].SpeedupPct > cands[j].SpeedupPct })
		if len(cands) > promoteK {
			cands = cands[:promoteK]
		}
		bestGain := math.Inf(-1)
		for i, c := range cands {
			verified, err := evalOne(1000+i, c.Params, false, defaultDev)
			if err != nil {
				return err
			}
			rep.Trials = append(rep.Trials, verified)
			if verified.Passed && verified.SpeedupPct > bestGain {
				bestGain = verified.SpeedupPct
				setBest(verified)
			}
		}
		return nil
	}

	if strat == "coordinate" {
		keys := orderedParamKeys(cfg.Space.Params)
		cur := make(map[string]string, len(keys))
		for _, k := range keys {
			if len(cfg.Space.Params[k]) > 0 {
				cur[k] = cfg.Space.Params[k][0]
			}
		}
		idx := 0
		bestGain := math.Inf(-1)
		var screened []TuneTrial
		for _, k := range keys {
			for _, v := range cfg.Space.Params[k] {
				if cfg.Space.MaxTrials > 0 && rep.TrialsRun >= cfg.Space.MaxTrials {
					break
				}
				trialParams := make(map[string]string, len(cur))
				for ck, cv := range cur {
					trialParams[ck] = cv
				}
				trialParams[k] = v
				tr, err := evalOne(idx, trialParams, cfg.MultiFidelity, defaultDev)
				if err != nil {
					return rep, err
				}
				idx++
				if !tr.Pruned {
					rep.TrialsRun++
				}
				rep.Trials = append(rep.Trials, tr)
				screened = append(screened, tr)
				if tr.Passed && tr.SpeedupPct > bestGain {
					bestGain = tr.SpeedupPct
					cur[k] = v
					if !cfg.MultiFidelity {
						setBest(tr)
					}
				}
			}
		}
		if cfg.MultiFidelity {
			if err := promoteWinners(screened); err != nil {
				return rep, err
			}
		}
		return rep, nil
	}

	if strat == "surrogate" {
		keys := orderedParamKeys(cfg.Space.Params)
		enumSpace := cfg.Space
		enumSpace.MaxTrials = 256
		allCfgs := expandGrid(enumSpace)
		var feasible []map[string]string
		for _, params := range allCfgs {
			if ok, why := checkStaticFeasibility(params, cfg.Space, cfg.ArchSpec); !ok {
				rep.PrunedStatic++
				rep.Trials = append(rep.Trials, TuneTrial{
					Params:   params,
					Stage:    "STATIC_PRUNE",
					Passed:   false,
					Pruned:   true,
					PruneWhy: why,
					Verdict:  "PRUNED_STATIC",
				})
				continue
			}
			feasible = append(feasible, params)
		}
		if len(feasible) == 0 {
			return rep, nil
		}
		encode := func(p map[string]string) []float64 {
			vec := make([]float64, len(keys))
			for i, k := range keys {
				vals := cfg.Space.Params[k]
				if len(vals) <= 1 {
					vec[i] = 0.0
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
		dist := func(a, b []float64) float64 {
			sum := 0.0
			for i := range a {
				d := a[i] - b[i]
				sum += d * d
			}
			return math.Sqrt(sum)
		}
		feats := make([][]float64, len(feasible))
		for i, p := range feasible {
			feats[i] = encode(p)
		}

		maxTrials := cfg.Space.MaxTrials
		if maxTrials <= 0 || maxTrials > len(feasible) {
			maxTrials = len(feasible)
		}
		seedN := 4
		if seedN > maxTrials {
			seedN = maxTrials
		}
		visited := make([]bool, len(feasible))
		type obsPoint struct {
			idx  int
			gain float64
			ok   bool
		}
		var obs []obsPoint
		var screened []TuneTrial
		bestGain := math.Inf(-1)
		evalIdx := func(candIdx, trialNum int) error {
			visited[candIdx] = true
			tr, err := evalOne(trialNum, feasible[candIdx], cfg.MultiFidelity, defaultDev)
			if err != nil {
				return err
			}
			if !tr.Pruned {
				rep.TrialsRun++
			}
			rep.Trials = append(rep.Trials, tr)
			screened = append(screened, tr)
			obs = append(obs, obsPoint{idx: candIdx, gain: tr.SpeedupPct, ok: tr.Passed})
			if !cfg.MultiFidelity && tr.Passed && tr.SpeedupPct > bestGain {
				bestGain = tr.SpeedupPct
				setBest(tr)
			}
			return nil
		}

		// Evenly spaced initial seeds across the feasible parameter space.
		trialNum := 0
		for s := 0; s < seedN; s++ {
			pick := (s * (len(feasible) - 1)) / maxInt(1, seedN-1)
			if seedN == 1 {
				pick = 0
			}
			for pick < len(feasible) && visited[pick] {
				pick++
			}
			if pick >= len(feasible) {
				break
			}
			if err := evalIdx(pick, trialNum); err != nil {
				return rep, err
			}
			trialNum++
		}

		// IDW surrogate mean + min-distance exploration bonus.
		for trialNum < maxTrials {
			bestIdx := -1
			bestScore := math.Inf(-1)
			for i := range feasible {
				if visited[i] {
					continue
				}
				wsum := 0.0
				vsum := 0.0
				minD := math.Inf(1)
				for _, op := range obs {
					d := dist(feats[i], feats[op.idx])
					if d < minD {
						minD = d
					}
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
				score := mu + 0.35*minD
				if score > bestScore {
					bestScore = score
					bestIdx = i
				}
			}
			if bestIdx < 0 {
				break
			}
			if err := evalIdx(bestIdx, trialNum); err != nil {
				return rep, err
			}
			trialNum++
		}
		if cfg.MultiFidelity {
			if err := promoteWinners(screened); err != nil {
				return rep, err
			}
		}
		return rep, nil
	}

	var cfgs []map[string]string
	if strat == "random" {
		cfgs = expandRandom(cfg.Space)
	} else {
		cfgs = expandGrid(cfg.Space)
	}
	bestGain := math.Inf(-1)
	var screened []TuneTrial
	if len(cfg.DeviceIndices) > 1 && cfg.MultiFidelity && len(cfgs) > 1 {
		// Bounded multi-GPU T1 worker pool: each worker exclusively owns one GPU device index.
		type workItem struct {
			idx    int
			params map[string]string
		}
		results := make([]TuneTrial, len(cfgs))
		var firstErr error
		var errMu sync.Mutex
		jobs := make(chan workItem, len(cfgs))
		for i, params := range cfgs {
			jobs <- workItem{idx: i, params: params}
		}
		close(jobs)
		var wg sync.WaitGroup
		for _, dev := range cfg.DeviceIndices {
			wg.Add(1)
			go func(devID int) {
				defer wg.Done()
				for item := range jobs {
					tr, err := evalOne(item.idx, item.params, true, devID)
					if err != nil {
						errMu.Lock()
						if firstErr == nil {
							firstErr = err
						}
						errMu.Unlock()
						continue
					}
					results[item.idx] = tr
				}
			}(dev)
		}
		wg.Wait()
		if firstErr != nil {
			return rep, firstErr
		}
		for _, tr := range results {
			if !tr.Pruned {
				rep.TrialsRun++
			}
			rep.Trials = append(rep.Trials, tr)
			screened = append(screened, tr)
		}
	} else {
		for i, params := range cfgs {
			tr, err := evalOne(i, params, cfg.MultiFidelity, defaultDev)
			if err != nil {
				return rep, err
			}
			if !tr.Pruned {
				rep.TrialsRun++
			}
			rep.Trials = append(rep.Trials, tr)
			screened = append(screened, tr)
			if !cfg.MultiFidelity && tr.Passed && tr.SpeedupPct > bestGain {
				bestGain = tr.SpeedupPct
				setBest(tr)
			}
		}
	}
	if cfg.MultiFidelity {
		if err := promoteWinners(screened); err != nil {
			return rep, err
		}
	}
	return rep, nil
}
