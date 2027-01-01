package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/bench"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// benchOptions holds the flags shared by all `bench` subcommands.
type benchOptions struct {
	file           string
	baselineFile   string
	passes         int
	baselinePasses int
	measuredUs     float64
	flops          float64
	bytesVal       float64
	peakGflops     float64
	bwGbps         float64
	launchUs       float64
	budget         int
	totalBudget    int
	topK           int
	archSpecPath   string
	emitHeader     string
	outDir         string
	archFilter     string
	query          string
}

func defineBenchFlags(fs *flag.FlagSet, o *benchOptions) {
	fs.StringVar(&o.file, "file", "", "input JSON/CSV file or SWE-kernel-bench path")
	fs.StringVar(&o.baselineFile, "baseline-file", "", "optional baseline trace JSON/CSV for bench amdahl per-pass comparison")
	fs.IntVar(&o.passes, "passes", 1, "number of forward passes captured in --file for bench amdahl per-pass normalization")
	fs.IntVar(&o.baselinePasses, "baseline-passes", 1, "number of forward passes captured in --baseline-file for bench amdahl comparison")
	fs.Float64Var(&o.measuredUs, "measured-us", 0, "measured latency in us")
	fs.Float64Var(&o.flops, "flops", 0, "FLOPs")
	fs.Float64Var(&o.bytesVal, "bytes", 0, "bytes transferred")
	fs.Float64Var(&o.peakGflops, "peak-gflops", 0, "peak GFLOPS")
	fs.Float64Var(&o.bwGbps, "bandwidth-gbps", 0, "bandwidth GB/s")
	fs.Float64Var(&o.launchUs, "launch-us", 0, "launch floor us")
	fs.IntVar(&o.budget, "budget", 2, "router fit budget")
	fs.IntVar(&o.totalBudget, "total-budget", 0, "optional total campaign submission budget for bench amdahl allocation")
	fs.IntVar(&o.topK, "top-k", 5, "number of top Amdahl operators for budget allocation")
	fs.StringVar(&o.archSpecPath, "arch-spec", "", "external hardware ArchSpec JSON for attention-roofline")
	fs.StringVar(&o.emitHeader, "emit-header", "", "optional output path for C/C++ dispatch_router.h")
	fs.StringVar(&o.outDir, "out-dir", "", "optional output directory for swe-kernel-import campaign bundles")
	fs.StringVar(&o.archFilter, "arch", "", "optional target GPU arch filter for swe-kernel-import (e.g. sm89, gfx1100, c600)")
	fs.StringVar(&o.query, "query", "", "optional substring filter for swe-kernel-import")
}

// benchFlags lists the flags that each bench subcommand reads.
var benchFlags = map[string]string{
	"amdahl":            "file baseline-file passes baseline-passes total-budget top-k",
	"roofline":          "file arch-spec measured-us flops bytes peak-gflops bandwidth-gbps launch-us",
	"router":            "file budget emit-header",
	"flashinfer-import": "file",
	"swe-kernel-import": "file out-dir arch query",
	"calibrate-proxy":   "file",
	"schedule-plan":     "file bandwidth-gbps",
	"suite":             "file out-dir arch query",
}

func cmdBench(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: bench <amdahl|roofline|router|flashinfer-import|swe-kernel-import|calibrate-proxy|schedule-plan|suite> [flags]")
	}
	sub := args[0]
	all := flag.NewFlagSet("bench "+sub, flag.ExitOnError)
	o := &benchOptions{}
	defineBenchFlags(all, o)
	fs, err := flagsFor(all, sub, benchFlags)
	if err != nil {
		return err
	}
	_ = fs.Parse(args[1:])

	c, err := verify.NewClient("")
	if err != nil {
		return err
	}
	defer c.Close()
	switch sub {
	case "amdahl":
		ops, err := bench.LoadAmdahlOps(o.file)
		if err != nil {
			return err
		}
		if o.passes > 1 {
			ops = bench.NormalizeAmdahlOpsPerPass(ops, o.passes)
		}
		rep, err := c.AmdahlRank(ops)
		if err != nil {
			return err
		}
		if strings.TrimSpace(o.baselineFile) != "" {
			baseOps, berr := bench.LoadAmdahlOps(o.baselineFile)
			if berr != nil {
				return berr
			}
			baseOps = bench.NormalizeAmdahlOpsPerPass(baseOps, o.baselinePasses)
			baseRep, rerr := c.AmdahlRank(baseOps)
			if rerr != nil {
				return rerr
			}
			cmp := bench.CompareAmdahlRanks(baseRep, rep, o.baselinePasses, o.passes)
			if o.totalBudget > 0 {
				plan := bench.AllocateAmdahlBudget(rep, o.totalBudget, o.topK)
				cmp.CampaignPlan = &plan
			}
			return printJSON(cmp)
		}
		if o.totalBudget > 0 {
			plan := bench.AllocateAmdahlBudget(rep, o.totalBudget, o.topK)
			return printJSON(map[string]any{
				"total_duration_us":       rep.TotalDurationUs,
				"patchable_share_pct":     rep.PatchableSharePct,
				"non_patchable_share_pct": rep.NonPatchableSharePct,
				"ranked":                  rep.Ranked,
				"campaign_plan":           plan,
			})
		}
		return printJSON(rep)
	case "roofline":
		return benchRoofline(c, o)
	case "router":
		return benchRouter(c, o)
	case "flashinfer-import":
		sum, err := bench.ImportFlashInferTrace(o.file)
		if err != nil {
			return err
		}
		return printJSON(sum)
	case "swe-kernel-import":
		sum, err := bench.ImportSWEKernelBench(bench.SWEKernelImportConfig{
			EntriesPath: o.file,
			OutDir:      o.outDir,
			TargetArch:  o.archFilter,
			Query:       o.query,
			PythonBin:   "python3",
		})
		if err != nil {
			return err
		}
		return printJSON(sum)
	case "calibrate-proxy":
		return benchCalibrateProxy(o)
	case "schedule-plan":
		return benchSchedulePlan(c, o)
	case "suite":
		return benchSuite(c, o)
	default:
		return fmt.Errorf("unknown bench subcommand %q", sub)
	}
}

func benchRoofline(c *verify.Client, o *benchOptions) error {
	if o.file != "" {
		raw, err := os.ReadFile(o.file)
		if err != nil {
			return err
		}
		trimmed := strings.TrimSpace(string(raw))
		if strings.HasPrefix(trimmed, "[") {
			var probe []map[string]any
			if jerr := json.Unmarshal([]byte(trimmed), &probe); jerr == nil && len(probe) > 0 {
				_, hasStep := probe[0]["step_ms"]
				_, hasRows := probe[0]["roofline_rows"]
				_, hasBlocks := probe[0]["profile_blocks"]
				if hasStep || hasRows || hasBlocks {
					var regimes []campaign.RegimeInput
					if err := json.Unmarshal([]byte(trimmed), &regimes); err != nil {
						return err
					}
					rep, err := campaign.ComputeHeadroom(regimes, nil)
					if err != nil {
						return err
					}
					return printJSON(rep)
				}
			}
		}
		return benchAttentionRoofline(c, o, trimmed)
	}
	if (o.flops > 0) != (o.peakGflops > 0) {
		return fmt.Errorf("--flops and --peak-gflops go together: give both for a roofline, or neither for the byte floor")
	}
	if o.flops > 0 {
		res, err := c.Roofline(o.measuredUs, o.flops, o.bytesVal, o.peakGflops, o.bwGbps, o.launchUs)
		if err != nil {
			return err
		}
		return printJSON(res)
	}
	res, err := c.ByteFloor(o.measuredUs, uint64(o.bytesVal), o.bwGbps, o.launchUs, 0.05)
	if err != nil {
		return err
	}
	return printJSON(res)
}

func benchRouter(c *verify.Client, o *benchOptions) error {
	if o.file == "" {
		return fmt.Errorf("--file <router.json> is required for bench router")
	}
	raw, err := os.ReadFile(o.file)
	if err != nil {
		return err
	}
	var probe struct {
		Router map[string]any `json:"router"`
	}
	if jerr := json.Unmarshal(raw, &probe); jerr == nil && probe.Router != nil {
		var inp struct {
			Router      map[string]any `json:"router"`
			Features    []float64      `json:"features"`
			Extrapolate bool           `json:"extrapolate"`
		}
		if err := json.Unmarshal(raw, &inp); err != nil {
			return fmt.Errorf("parse router select spec: %w", err)
		}
		selected, err := c.SelectRouter(inp.Router, inp.Features, inp.Extrapolate)
		if err != nil {
			return err
		}
		return printJSON(map[string]any{"selected": selected})
	}
	var inp struct {
		Features     [][]float64 `json:"features"`
		Latencies    [][]float64 `json:"latencies"`
		Fallback     int         `json:"fallback"`
		Strategy     string      `json:"strategy"`
		FeatureNames []string    `json:"feature_names"`
		VariantIDs   []string    `json:"variant_ids"`
	}
	if err := json.Unmarshal(raw, &inp); err != nil {
		return err
	}
	res, err := c.FitRouterReport(inp.Features, inp.Latencies, o.budget, inp.Fallback, inp.Strategy)
	if err != nil {
		return err
	}
	if o.emitHeader != "" {
		vids := inp.VariantIDs
		if len(vids) == 0 && len(inp.Latencies) > 0 {
			vids = make([]string, len(inp.Latencies[0]))
			for i := range vids {
				vids[i] = fmt.Sprintf("variant_%d", i)
			}
		}
		fnames := inp.FeatureNames
		if len(fnames) == 0 && len(inp.Features) > 0 {
			fnames = make([]string, len(inp.Features[0]))
			for i := range fnames {
				fnames[i] = fmt.Sprintf("f%d", i)
			}
		}
		hdr := search.RenderDispatchHeader(res, fnames, vids)
		if err := os.WriteFile(o.emitHeader, []byte(hdr), 0o644); err != nil {
			return err
		}
	}
	return printJSON(res)
}

func benchSchedulePlan(c *verify.Client, o *benchOptions) error {
	if o.file == "" {
		return fmt.Errorf("--file <schedule-spec.json> is required for bench schedule-plan")
	}
	raw, err := os.ReadFile(o.file)
	if err != nil {
		return err
	}
	var inp struct {
		Graph         verify.TaskGraphSpec    `json:"graph"`
		InitialQueues [][]int                 `json:"initial_queues,omitempty"`
		CostSpec      verify.CostTableSpec    `json:"cost_spec,omitempty"`
		OldGraph      *verify.TaskGraphSpec   `json:"old_graph,omitempty"`
		OldCostTable  *verify.ScalarCostTable `json:"old_cost_table,omitempty"`
		BandwidthGBPS *float64                `json:"bandwidth_gbps,omitempty"`
	}
	if err := json.Unmarshal(raw, &inp); err != nil {
		return fmt.Errorf("parse schedule-plan spec: %w", err)
	}
	bw := inp.BandwidthGBPS
	if o.bwGbps > 0 {
		v := o.bwGbps
		bw = &v
	}
	res, err := search.RunSchedulePlan(search.SchedulePlanConfig{
		Verifier:      c,
		Graph:         inp.Graph,
		InitialQueues: inp.InitialQueues,
		CostSpec:      inp.CostSpec,
		OldGraph:      inp.OldGraph,
		OldCostTable:  inp.OldCostTable,
		BandwidthGBPS: bw,
	})
	if err != nil {
		return err
	}
	return printJSON(res)
}

func benchAttentionRoofline(c *verify.Client, o *benchOptions, trimmed string) error {
	arch, err := profiler.LoadArchSpec(o.archSpecPath)
	if err != nil {
		return err
	}
	if arch == nil {
		return fmt.Errorf("--arch-spec is required for attention-roofline")
	}
	if strings.HasPrefix(trimmed, "[") {
		var items []struct {
			Name string `json:"name,omitempty"`
			verify.AttentionWorkloadSpec
		}
		if err := json.Unmarshal([]byte(trimmed), &items); err != nil {
			return err
		}
		type rankedItem struct {
			Name   string                         `json:"name,omitempty"`
			Report verify.AttentionRooflineReport `json:"report"`
		}
		results := make([]rankedItem, 0, len(items))
		for _, it := range items {
			rep, rerr := c.AttentionRoofline(it.AttentionWorkloadSpec, *arch)
			if rerr != nil {
				return fmt.Errorf("workload %q: %w", it.Name, rerr)
			}
			results = append(results, rankedItem{Name: it.Name, Report: rep})
		}
		sort.Slice(results, func(i, j int) bool {
			return results[i].Report.HeadroomUs > results[j].Report.HeadroomUs
		})
		return printJSON(results)
	}
	var w verify.AttentionWorkloadSpec
	if err := json.Unmarshal([]byte(trimmed), &w); err != nil {
		return err
	}
	rep, err := c.AttentionRoofline(w, *arch)
	if err != nil {
		return err
	}
	return printJSON(rep)
}

func benchCalibrateProxy(o *benchOptions) error {
	if o.file == "" {
		return fmt.Errorf("--file <anchors.json> is required for bench calibrate-proxy")
	}
	raw, err := os.ReadFile(o.file)
	if err != nil {
		return err
	}
	var anchors []bench.ProxyAnchor
	if err := json.Unmarshal(raw, &anchors); err != nil {
		return fmt.Errorf("parse calibrate-proxy anchors: %w", err)
	}
	rep, err := bench.CalibrateProxy(anchors)
	if err != nil {
		return err
	}
	if err := printJSON(rep); err != nil {
		return err
	}
	if rep.Verdict != "PASS" {
		os.Exit(1)
	}
	return nil
}

func benchSuite(c *verify.Client, o *benchOptions) error {
	datasetDir := strings.TrimSpace(o.file)
	if datasetDir == "" {
		datasetDir = store.DatasetDir("")
	}
	outDir := strings.TrimSpace(o.outDir)
	if outDir == "" {
		outDir = datasetDir + "/benchmarks"
	}
	// A harvest replaces the tables one by one, and this reads them all. A folder without the catalog of a harvest, such
	// as a clone of the public repository, has no writer, and the lock would leave a file in it.
	if _, err := os.Stat(filepath.Join(datasetDir, datarsi.CorpusCatalogFile)); err == nil {
		unlock, err := datarsi.LockDataset(context.Background(), datasetDir)
		if err != nil {
			return err
		}
		defer unlock()
	}
	manifest, err := bench.BuildBenchmarkSuite(bench.BenchmarkSuiteConfig{
		DatasetDir: datasetDir,
		OutDir:     outDir,
		ArchFilter: o.archFilter,
		Query:      o.query,
	})
	if err != nil {
		return err
	}
	verified, err := bench.VerifyBenchmarkSuite(outDir)
	if err != nil {
		return fmt.Errorf("verify benchmark suite: %w", err)
	}
	if c != nil {
		rep, lerr := c.LeakCheck(outDir, "", false)
		if lerr != nil {
			return fmt.Errorf("leak-check benchmark suite: %w", lerr)
		}
		if !rep.Passed {
			return fmt.Errorf("leak-check failed on benchmark suite %s (%d hits)", outDir, rep.HitCount)
		}
	}
	return printJSON(map[string]any{
		"out_dir":  outDir,
		"manifest": manifest,
		"verified": verified.Schema == bench.BenchSuiteSchemaV1,
	})
}
