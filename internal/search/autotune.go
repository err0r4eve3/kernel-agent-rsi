package search

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TuneSpace defines discrete hyperparameter combinations for template placeholders `{{KEY}}`.
type TuneSpace struct {
	Params    map[string][]string `json:"params"`
	Strategy  string              `json:"strategy"` // grid | random | coordinate
	MaxTrials int                 `json:"max_trials,omitempty"`
	Seed      int64               `json:"seed,omitempty"`
}

// TuneTrial records one screened parameter assignment.
type TuneTrial struct {
	Params     map[string]string `json:"params"`
	Stage      string            `json:"stage"`
	Passed     bool              `json:"passed"`
	SpeedupPct float64           `json:"speedup_pct"`
	Verdict    string            `json:"verdict"`
}

// TuneReport summarizes an autotune sweep.
type TuneReport struct {
	Strategy   string            `json:"strategy"`
	TrialsRun  int               `json:"trials_run"`
	BestParams map[string]string `json:"best_params,omitempty"`
	BestGain   float64           `json:"best_gain_pct"`
	Trials     []TuneTrial       `json:"trials"`
}

type TuneConfig struct {
	TemplatePath string
	ControlPath  string
	Cases        []int
	Space        TuneSpace
	Adapter      *adapter.Runner
	Verifier     *verify.Client
	MemoryStore  *memory.Store
	CacheFile    string
	OutputDir    string
	SkipT0       bool
	TimingMode   string
	FlushBytes   int64
	PairedProcs  int
	PairedSample int
	Monitor      string
}

func renderTemplate(tmpl string, params map[string]string) string {
	out := tmpl
	for k, v := range params {
		out = strings.ReplaceAll(out, "{{"+k+"}}", v)
	}
	return out
}

func orderedParamKeys(params map[string][]string) []string {
	keys := make([]string, 0, len(params))
	for k := range params {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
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

// RunAutotune decouples discrete parameter sweeps from LLM structural edits,
// screening every rendered candidate through the tiered funnel.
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

	rep := TuneReport{Strategy: strat}
	ext := filepath.Ext(cfg.TemplatePath)
	if ext == "" {
		ext = ".txt"
	}

	evalOne := func(idx int, params map[string]string) (TuneTrial, error) {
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
			Verifier:        cfg.Verifier,
			MemoryStore:     cfg.MemoryStore,
			Family:          "autotune",
			CacheFile:       cacheFile,
			OutputDir:       filepath.Join(outDir, fmt.Sprintf("out_%03d", idx)),
			SkipT0:          cfg.SkipT0,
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
		gain, verdict := meanVerdictGain(srep.Verdicts)
		if len(srep.Verdicts) == 0 {
			verdict = "REJECTED_" + srep.StageReached
		}
		tr := TuneTrial{
			Params:     params,
			Stage:      srep.StageReached,
			Passed:     srep.Passed,
			SpeedupPct: gain,
			Verdict:    verdict,
		}
		return tr, nil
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
		bestGain := -1e9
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
				tr, err := evalOne(idx, trialParams)
				if err != nil {
					return rep, err
				}
				idx++
				rep.TrialsRun++
				rep.Trials = append(rep.Trials, tr)
				if tr.Passed && tr.SpeedupPct > bestGain {
					bestGain = tr.SpeedupPct
					cur[k] = v
					rep.BestGain = tr.SpeedupPct
					rep.BestParams = trialParams
				}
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
	bestGain := -1e9
	for i, params := range cfgs {
		tr, err := evalOne(i, params)
		if err != nil {
			return rep, err
		}
		rep.TrialsRun++
		rep.Trials = append(rep.Trials, tr)
		if tr.Passed && tr.SpeedupPct > bestGain {
			bestGain = tr.SpeedupPct
			rep.BestGain = tr.SpeedupPct
			rep.BestParams = params
		}
	}
	return rep, nil
}
