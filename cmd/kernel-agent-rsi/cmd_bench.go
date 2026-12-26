package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/bench"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// benchOptions holds the flags shared by all `bench` subcommands.
type benchOptions struct {
	file         string
	measuredUs   float64
	flops        float64
	bytesVal     float64
	peakGflops   float64
	bwGbps       float64
	launchUs     float64
	tol          float64
	budget       int
	totalBudget  int
	topK         int
	archSpecPath string
	emitHeader   string
	planOut      string
	outDir       string
	archFilter   string
	sourceType   string
	targetType   string
	query        string
	pythonBin    string
}

func defineBenchFlags(fs *flag.FlagSet, o *benchOptions) {
	fs.StringVar(&o.file, "file", "", "input JSON/CSV file or SWE-kernel-bench path")
	fs.Float64Var(&o.measuredUs, "measured-us", 0, "measured latency in us")
	fs.Float64Var(&o.flops, "flops", 0, "FLOPs")
	fs.Float64Var(&o.bytesVal, "bytes", 0, "bytes transferred")
	fs.Float64Var(&o.peakGflops, "peak-gflops", 0, "peak GFLOPS")
	fs.Float64Var(&o.bwGbps, "bandwidth-gbps", 0, "bandwidth GB/s")
	fs.Float64Var(&o.launchUs, "launch-us", 0, "launch floor us")
	fs.Float64Var(&o.tol, "tolerance", 0.05, "byte-floor tolerance")
	fs.IntVar(&o.budget, "budget", 2, "router fit budget")
	fs.IntVar(&o.totalBudget, "total-budget", 0, "optional total campaign submission budget for bench amdahl allocation")
	fs.IntVar(&o.topK, "top-k", 5, "number of top Amdahl operators for budget allocation")
	fs.StringVar(&o.archSpecPath, "arch-spec", "", "external hardware ArchSpec JSON for attention-roofline")
	fs.StringVar(&o.emitHeader, "emit-header", "", "optional output path for C/C++ dispatch_router.h")
	fs.StringVar(&o.planOut, "plan-out", "", "optional output JSON path for selected worker FIFO schedule")
	fs.StringVar(&o.outDir, "out-dir", "", "optional output directory for swe-kernel-import campaign bundles")
	fs.StringVar(&o.archFilter, "arch", "", "optional target GPU arch filter for swe-kernel-import (e.g. sm89, gfx1100, c600)")
	fs.StringVar(&o.sourceType, "source-type", "", "optional source_type filter for swe-kernel-import")
	fs.StringVar(&o.targetType, "target-type", "", "optional target_type filter for swe-kernel-import")
	fs.StringVar(&o.query, "query", "", "optional substring filter for swe-kernel-import")
	fs.StringVar(&o.pythonBin, "python-bin", "python3", "Python executable for generated swe-kernel-import adapter specs")
}

func cmdBench(args []string) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: bench <amdahl|headroom|flashinfer-import|swe-kernel-import|byte-floor|roofline|router-fit|router-select|attention-roofline|calibrate-proxy|schedule-plan> [flags]")
	}
	sub := args[0]
	fs := flag.NewFlagSet("bench "+sub, flag.ExitOnError)
	o := &benchOptions{}
	defineBenchFlags(fs, o)
	_ = fs.Parse(args[1:])

	if sub == "headroom" {
		b, err := os.ReadFile(o.file)
		if err != nil {
			return err
		}
		var regimes []campaign.RegimeInput
		if err := json.Unmarshal(b, &regimes); err != nil {
			return err
		}
		rep, err := campaign.ComputeHeadroom(regimes, nil)
		if err != nil {
			return err
		}
		return printJSON(rep)
	}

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
		rep, err := c.AmdahlRank(ops)
		if err != nil {
			return err
		}
		if o.totalBudget > 0 {
			plan := bench.AllocateAmdahlBudget(rep, o.totalBudget, o.topK)
			return printJSON(map[string]any{
				"total_duration_us": rep.TotalDurationUs,
				"ranked":            rep.Ranked,
				"campaign_plan":     plan,
			})
		}
		return printJSON(rep)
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
			SourceType:  o.sourceType,
			TargetType:  o.targetType,
			Query:       o.query,
			PythonBin:   o.pythonBin,
		})
		if err != nil {
			return err
		}
		return printJSON(sum)
	case "byte-floor":
		res, err := c.ByteFloor(o.measuredUs, uint64(o.bytesVal), o.bwGbps, o.launchUs, o.tol)
		if err != nil {
			return err
		}
		return printJSON(res)
	case "roofline":
		res, err := c.Roofline(o.measuredUs, o.flops, o.bytesVal, o.peakGflops, o.bwGbps, o.launchUs)
		if err != nil {
			return err
		}
		return printJSON(res)
	case "router-fit":
		return benchRouterFit(c, o)
	case "router-select":
		return benchRouterSelect(c, o)
	case "attention-roofline":
		return benchAttentionRoofline(c, o)
	case "calibrate-proxy":
		return benchCalibrateProxy(o)
	case "schedule-plan":
		return benchSchedulePlan(c, o)
	default:
		return fmt.Errorf("unknown bench subcommand %q", sub)
	}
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
	if o.planOut != "" {
		planBytes, merr := json.MarshalIndent(map[string]any{
			"queue_hash": res.SelectedQueueHash,
			"queues":     res.SelectedQueues,
		}, "", "  ")
		if merr != nil {
			return merr
		}
		if err := os.WriteFile(o.planOut, append(planBytes, '\n'), 0o644); err != nil {
			return err
		}
	}
	return printJSON(res)
}

func benchRouterFit(c *verify.Client, o *benchOptions) error {
	raw, err := os.ReadFile(o.file)
	if err != nil {
		return err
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

func benchRouterSelect(c *verify.Client, o *benchOptions) error {
	if o.file == "" {
		return fmt.Errorf("--file <router-select.json> is required for bench router-select")
	}
	raw, err := os.ReadFile(o.file)
	if err != nil {
		return err
	}
	var inp struct {
		Router      map[string]any `json:"router"`
		Features    []float64      `json:"features"`
		Extrapolate bool           `json:"extrapolate"`
	}
	if err := json.Unmarshal(raw, &inp); err != nil {
		return fmt.Errorf("parse router-select spec: %w", err)
	}
	selected, err := c.SelectRouter(inp.Router, inp.Features, inp.Extrapolate)
	if err != nil {
		return err
	}
	return printJSON(map[string]any{"selected": selected})
}

func benchAttentionRoofline(c *verify.Client, o *benchOptions) error {
	raw, err := os.ReadFile(o.file)
	if err != nil {
		return err
	}
	arch, err := profiler.LoadArchSpec(o.archSpecPath)
	if err != nil {
		return err
	}
	if arch == nil {
		return fmt.Errorf("--arch-spec is required for attention-roofline")
	}
	trimmed := strings.TrimSpace(string(raw))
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
