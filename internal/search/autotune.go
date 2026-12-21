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
	Strategy     string              `json:"strategy"` // grid | random | coordinate
	MaxTrials    int                 `json:"max_trials,omitempty"`
	Seed         int64               `json:"seed,omitempty"`
	ThreadsParam string              `json:"threads_param,omitempty"`
	SmemParam    string              `json:"smem_param,omitempty"`
}

// TuneTrial records one screened parameter assignment.
type TuneTrial struct {
	Params     map[string]string `json:"params"`
	Stage      string            `json:"stage"`
	Passed     bool              `json:"passed"`
	Pruned     bool              `json:"pruned,omitempty"`
	PruneWhy   string            `json:"prune_reason,omitempty"`
	SpeedupPct float64           `json:"speedup_pct"`
	Verdict    string            `json:"verdict"`
	CandPath   string            `json:"cand_path,omitempty"`
}

// TuneReport summarizes an autotune sweep (including static feasibility pruning & multi-fidelity promotion).
type TuneReport struct {
	Strategy     string            `json:"strategy"`
	TotalSpace   int               `json:"total_space"`
	PrunedStatic int               `json:"pruned_static"`
	TrialsRun    int               `json:"trials_run"`
	T1Screened   int               `json:"t1_screened"`
	T2Verified   int               `json:"t2_verified"`
	BestParams   map[string]string `json:"best_params,omitempty"`
	BestGain     float64           `json:"best_gain_pct"`
	BestCandPath string            `json:"best_cand_path,omitempty"`
	Trials       []TuneTrial       `json:"trials"`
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
	Monitor       string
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

func meanVerdictGain(verdicts []verify.VerdictResult) (float64, string) {
	if len(verdicts) == 0 {
		return 0, "UNKNOWN"
	}
	sum := 0.0
	cnt := 0
	worst := verdicts[0].Verdict
	for _, v := range verdicts {
		if v.MeanReductionPct != nil {
			sum += *v.MeanReductionPct
			cnt++
		}
		if v.Verdict == "INCORRECT" || v.Verdict == "CHECK_MEASUREMENT" {
			worst = v.Verdict
		}
	}
	if cnt == 0 {
		return 0, worst
	}
	return sum / float64(cnt), worst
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

	evalOne := func(idx int, params map[string]string, t1Only bool) (TuneTrial, error) {
		if ok, why := checkStaticFeasibility(params, cfg.Space, cfg.ArchSpec); !ok {
			rep.PrunedStatic++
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
			ControlPath:     cfg.ControlPath,
			CandidatePath:   candPath,
			Cases:           cfg.Cases,
			Adapter:         cfg.Adapter,
			T1Resident:      cfg.T1Resident,
			Verifier:        cfg.Verifier,
			MemoryStore:     func() *memory.Store { if t1Only { return nil }; return cfg.MemoryStore }(),
			Family:          "autotune",
			CacheFile:       cacheFile,
			OutputDir:       filepath.Join(outDir, fmt.Sprintf("out_%03d", idx)),
			SkipT0:          cfg.SkipT0,
			T1Only:          t1Only,
			TimingMode:      cfg.TimingMode,
			FlushBytes:      cfg.FlushBytes,
			PairedProcs:     cfg.PairedProcs,
			PairedSamples:   cfg.PairedSample,
			Monitor:         cfg.Monitor,
			EarlyStopLambda: &lam,
		})
		if err != nil {
			return TuneTrial{}, err
		}
		if t1Only {
			rep.T1Screened++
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
		rep.T2Verified++
		gain, verdict := meanVerdictGain(srep.Verdicts)
		if len(srep.Verdicts) == 0 {
			verdict = "REJECTED_" + srep.StageReached
		}
		return TuneTrial{
			Params:     params,
			Stage:      srep.StageReached,
			Passed:     srep.Passed,
			SpeedupPct: gain,
			Verdict:    verdict,
			CandPath:   candPath,
		}, nil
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
			verified, err := evalOne(1000+i, c.Params, false)
			if err != nil {
				return err
			}
			rep.Trials = append(rep.Trials, verified)
			if verified.Passed && verified.SpeedupPct > bestGain {
				bestGain = verified.SpeedupPct
				rep.BestGain = verified.SpeedupPct
				rep.BestParams = verified.Params
				rep.BestCandPath = verified.CandPath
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
				tr, err := evalOne(idx, trialParams, cfg.MultiFidelity)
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
						rep.BestGain = tr.SpeedupPct
						rep.BestParams = trialParams
						rep.BestCandPath = tr.CandPath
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

	var cfgs []map[string]string
	if strat == "random" {
		cfgs = expandRandom(cfg.Space)
	} else {
		cfgs = expandGrid(cfg.Space)
	}
	bestGain := math.Inf(-1)
	var screened []TuneTrial
	for i, params := range cfgs {
		tr, err := evalOne(i, params, cfg.MultiFidelity)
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
			rep.BestGain = tr.SpeedupPct
			rep.BestParams = params
			rep.BestCandPath = tr.CandPath
		}
	}
	if cfg.MultiFidelity {
		if err := promoteWinners(screened); err != nil {
			return rep, err
		}
	}
	return rep, nil
}
