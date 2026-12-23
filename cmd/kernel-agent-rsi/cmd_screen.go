package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func cmdScreen(args []string) error {
	fs := flag.NewFlagSet("screen", flag.ExitOnError)
	ctrl := fs.String("control", "", "control source file")
	cand := fs.String("candidate", "", "candidate source file")
	casesStr := fs.String("cases", "1", "comma-separated case IDs")
	adapterSpec := fs.String("adapter-spec", "", "JSON spec path for process-isolated adapter-cmd")
	adapterCmdJSON := fs.String("adapter-cmd", "", "optional JSON array custom adapter executable")
	cacheFile := fs.String("cache-file", "", "T1 baseline cache JSON path")
	outDir := fs.String("output-dir", "", "output directory")
	memRoot := fs.String("memory-root", "", "optional memory store to record L2 episode")
	skipT0 := fs.Bool("skip-t0", false, "skip T0 static lint")
	compileOnly := fs.Bool("compile-only", false, "run cheap preflight signature diff only (zero timing)")
	allowIdentStr := fs.String("allow-identical-cases", "", "comma-separated case IDs allowed to have identical native signatures")
	fwerM := fs.Int("fwer-comparisons", 0, "optional Bonferroni FWER comparison count")
	lam := fs.Float64("early-stop-lambda", 0.5, "ShapeEarlyStopper lambda")
	monitor := fs.String("monitor", "noop", "GPU monitor backend (noop|mock|nvidia-smi|rocm-smi|mx-smi)")
	devIdx := fs.Int("device-index", 0, "GPU device index")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "L2 flush bytes for cold timing")
	pairedProcs := fs.Int("paired-procs", 4, "T2 ABBA/BAAB pair count")
	pairedSamples := fs.Int("paired-samples", 10, "samples per T2 process")
	family := fs.String("family", "", "mechanism family tag for L2 episode")
	oracleVer := fs.String("oracle-version", "", "oracle version tag for L2 episode")
	caseSpecPath := fs.String("case-spec", "", "optional JSON map of case -> CasePhysicsSpec (ByteFloor/Roofline)")
	uqState := fs.String("uq-state", "", "optional UQ state JSON file for CRC + drift reset")
	residentCmdJSON := fs.String("resident-cmd", "", "optional JSON array persistent worker for T1 fast screening")
	sharedCacheDir := fs.String("shared-cache-dir", "", "optional shared cache root reused across screens")
	lintPolicyPath := fs.String("lint-policy", "", "optional JSON PreflightPolicy for T0 lint")
	seed := fs.Int("seed", 0, "adapter input seed base (0 = default 20260101)")
	caseWeightsStr := fs.String("case-weights", "", "optional case=weight list for the total-time objective, e.g. 1=2,3=1")
	promotionRule := fs.String("promotion-rule", "strict", "T2 acceptance rule: strict or guardrail")
	guardrailPct := fs.Float64("guardrail-pct", 3.0, "guardrail rule: largest slowdown % that every case must exclude")
	guardrailMaxPairs := fs.Int("guardrail-max-pairs", 16, "guardrail rule: max pairs per case after top-ups")
	recordFile := fs.String("record-file", "", "optional JSONL file that collects the raw samples for replay")
	resultCache := fs.String("result-cache", "", "optional JSON file to reuse T2 results of identical native binaries")
	_ = fs.Parse(args)
	policy, err := loadLintPolicy(*lintPolicyPath)
	if err != nil {
		return err
	}
	caseWeights, err := parseCaseWeights(*caseWeightsStr)
	if err != nil {
		return err
	}

	var cases []int
	for _, s := range strings.Split(*casesStr, ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			return err
		}
		cases = append(cases, n)
	}
	var allowIdent []any
	for _, s := range strings.Split(*allowIdentStr, ",") {
		s = strings.TrimSpace(s)
		if s == "" {
			continue
		}
		n, err := strconv.Atoi(s)
		if err != nil {
			return fmt.Errorf("invalid --allow-identical-cases entry %q: %w", s, err)
		}
		allowIdent = append(allowIdent, n)
	}

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var st *memory.Store
	if *memRoot != "" {
		st, err = memory.Open(*memRoot, c)
		if err != nil {
			return err
		}
		defer st.Close()
	}

	ar, err := resolveAdapterRunner(*adapterSpec, *adapterCmdJSON)
	if err != nil {
		return err
	}
	var caseSpecs map[int]funnel.CasePhysicsSpec
	if *caseSpecPath != "" {
		b, rerr := os.ReadFile(*caseSpecPath)
		if rerr != nil {
			return rerr
		}
		raw := map[string]funnel.CasePhysicsSpec{}
		if jerr := json.Unmarshal(b, &raw); jerr != nil {
			return fmt.Errorf("invalid --case-spec JSON: %w", jerr)
		}
		caseSpecs = make(map[int]funnel.CasePhysicsSpec, len(raw))
		for k, v := range raw {
			if cid, perr := strconv.Atoi(k); perr == nil {
				caseSpecs[cid] = v
			}
		}
	}
	var resWorker *adapter.ResidentWorker
	if *residentCmdJSON != "" {
		var rcmd []string
		if jerr := json.Unmarshal([]byte(*residentCmdJSON), &rcmd); jerr != nil || len(rcmd) == 0 {
			return fmt.Errorf("invalid --resident-cmd JSON array")
		}
		resWorker = &adapter.ResidentWorker{Cmd: rcmd}
		defer resWorker.Close()
	}
	lVal := *lam
	ctx, stop := interruptContext()
	defer stop()
	rep, err := funnel.RunScreen(funnel.ScreenConfig{
		Ctx:             ctx,
		ControlPath:     *ctrl,
		CandidatePath:   *cand,
		Cases:           cases,
		Adapter:         ar,
		T1Resident:      resWorker,
		Verifier:        c,
		MemoryStore:     st,
		Family:          *family,
		OracleVersion:   *oracleVer,
		CacheFile:       *cacheFile,
		UQStateFile:     *uqState,
		CaseSpecs:       caseSpecs,
		OutputDir:       *outDir,
		SharedCacheRoot: *sharedCacheDir,
		SkipT0:          *skipT0,
		CompileOnly:     *compileOnly,
		Monitor:         *monitor,
		DeviceIndex:     *devIdx,
		TimingMode:      *timingMode,
		FlushBytes:      *flushBytes,
		PairedProcs:     *pairedProcs,
		PairedSamples:   *pairedSamples,
		EarlyStopLambda: &lVal,
		VerdictOpts:     verify.VerdictOptions{FWERComparisons: *fwerM, AllowIdenticalCases: allowIdent},
		Policy:          policy,
		Seed:            *seed,
		CaseWeights:     caseWeights,

		PromotionRule:     *promotionRule,
		GuardrailPct:      *guardrailPct,
		GuardrailMaxPairs: *guardrailMaxPairs,
		RecordFile:        *recordFile,
		ResultCacheFile:   *resultCache,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func loadLintPolicy(path string) (*verify.PreflightPolicy, error) {
	if path == "" {
		return nil, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var p verify.PreflightPolicy
	if err := json.Unmarshal(b, &p); err != nil {
		return nil, fmt.Errorf("invalid --lint-policy JSON: %w", err)
	}
	return &p, nil
}

func parseCaseWeights(s string) (map[int]float64, error) {
	if strings.TrimSpace(s) == "" {
		return nil, nil
	}
	out := map[int]float64{}
	for _, kv := range strings.Split(s, ",") {
		parts := strings.SplitN(strings.TrimSpace(kv), "=", 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("invalid case weight %q (want case=weight)", kv)
		}
		cid, err := strconv.Atoi(parts[0])
		if err != nil {
			return nil, err
		}
		w, err := strconv.ParseFloat(parts[1], 64)
		if err != nil || w <= 0 {
			return nil, fmt.Errorf("invalid weight in %q", kv)
		}
		out[cid] = w
	}
	return out, nil
}

func cmdAutotune(args []string) error {
	fs := flag.NewFlagSet("autotune", flag.ExitOnError)
	tmpl := fs.String("template", "", "template kernel source with {{PARAM}} placeholders")
	spaceFile := fs.String("tune-space", "", "TuneSpace JSON path")
	ctrl := fs.String("control", "", "control source file")
	casesStr := fs.String("cases", "1", "comma-separated case IDs")
	adapterSpec := fs.String("adapter-spec", "", "JSON spec path for adapter-cmd")
	adapterCmdJSON := fs.String("adapter-cmd", "", "optional JSON array custom adapter")
	outDir := fs.String("output-dir", "", "output directory")
	memRoot := fs.String("memory-root", "", "optional memory store root")
	skipT0 := fs.Bool("skip-t0", false, "skip T0 lint")
	timingMode := fs.String("timing-mode", "cold", "cold|warm")
	flushBytes := fs.Int64("flush-bytes", 256<<20, "cold flush bytes")
	archSpecPath := fs.String("arch-spec", "", "optional external hardware ArchSpec JSON for static pruning")
	multiFidelity := fs.Bool("multi-fidelity", false, "screen all feasible configs with T1 then promote top-K to T2")
	promoteTopK := fs.Int("promote-top-k", 2, "top-K distinct configs promoted to fresh T2 in multi-fidelity mode")
	threadsParam := fs.String("threads-param", "", "override TuneSpace threads_param for static pruning")
	devicesStr := fs.String("devices", "", "comma-separated GPU device indices (e.g. 0,1,2)")
	parallelCompile := fs.Bool("parallel-compile", false, "share one compile cache between trials and compile them in parallel before the first one is timed (needs --output-dir)")
	_ = fs.Parse(args)

	sb, err := os.ReadFile(*spaceFile)
	if err != nil {
		return err
	}
	var space search.TuneSpace
	if err := json.Unmarshal(sb, &space); err != nil {
		return err
	}
	if *threadsParam != "" {
		space.ThreadsParam = *threadsParam
	}
	arch, err := profiler.LoadArchSpec(*archSpecPath)
	if err != nil {
		return err
	}
	cases, err := parseCaseList(*casesStr)
	if err != nil {
		return err
	}
	var devIndices []int
	if *devicesStr != "" {
		devIndices, err = parseCaseList(*devicesStr)
		if err != nil {
			return fmt.Errorf("invalid --devices: %w", err)
		}
	}
	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	var st *memory.Store
	if *memRoot != "" {
		st, err = memory.Open(*memRoot, c)
		if err != nil {
			return err
		}
		defer st.Close()
	}
	ar, err := resolveAdapterRunner(*adapterSpec, *adapterCmdJSON)
	if err != nil {
		return err
	}
	ctx, stop := interruptContext()
	defer stop()
	sharedCache, recordFile := "", ""
	if *outDir != "" {
		recordFile = filepath.Join(*outDir, "recording.jsonl")
	}
	var sched *scheduler.Scheduler
	if *parallelCompile {
		sched = scheduler.New(nil, nil, nil, nil)
		if *outDir != "" {
			sharedCache = filepath.Join(*outDir, "shared-caches")
		}
	}
	rep, err := search.RunAutotune(search.TuneConfig{
		Ctx:           ctx,
		TemplatePath:  *tmpl,
		ControlPath:   *ctrl,
		Cases:         cases,
		Space:         space,
		Adapter:       ar,
		Verifier:      c,
		MemoryStore:   st,
		ArchSpec:      arch,
		MultiFidelity: *multiFidelity,
		PromoteTopK:   *promoteTopK,
		OutputDir:     *outDir,
		SkipT0:        *skipT0,
		TimingMode:    *timingMode,
		FlushBytes:    *flushBytes,
		DeviceIndices: devIndices,

		SharedCacheRoot: sharedCache,
		RecordFile:      recordFile,
		Scheduler:       sched,
	})
	if err != nil {
		return err
	}
	return printJSON(rep)
}
