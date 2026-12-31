package search

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// BucketPerf summarizes performance and SOL score on one physical shape bucket.
type BucketPerf struct {
	Bucket              string  `json:"bucket"` // B0_TINY | B1_SMALL | B2_MEDIUM | B3_LARGE
	Cases               []int   `json:"cases"`
	SpeedupVsRoot       float64 `json:"speedup_vs_root"`
	SpeedupVsParent     float64 `json:"speedup_vs_parent,omitempty"`
	WeightedSOL         float64 `json:"weighted_sol"`
	SOLPct              float64 `json:"sol_pct"`
	PhysicalRooflinePct float64 `json:"physical_roofline_pct,omitempty"`
}

// HunkAttribution prices one independent diff hunk during Optimization Dropout ablation.
type HunkAttribution struct {
	HunkIndex       int      `json:"hunk_index"`
	ParentLines     [2]int   `json:"parent_lines"`
	CandidateLines  [2]int   `json:"candidate_lines"`
	Excerpt         string   `json:"excerpt,omitempty"`
	MarginalGainPct *float64 `json:"marginal_gain_pct"`    // null when the ablation has no measurement
	Unmeasured      string   `json:"unmeasured,omitempty"` // why there is no measurement
	Kept            bool     `json:"kept"`
}

// AttributionRecord is one white-box causal ledger entry persisted to attribution.jsonl.
type AttributionRecord struct {
	Kind      string `json:"kind"` // quick_eval | screen | dropout | confirm | epoch_reset
	Timestamp string `json:"timestamp"`
	StepID    string `json:"step_id"`
	Iteration int    `json:"iteration"`
	Epoch     int    `json:"epoch,omitempty"`

	// 1. Causal intent triple (pre-execution).
	ParentID     string   `json:"parent_id"`
	MechanismTag string   `json:"mechanism_tag,omitempty"`
	Hypothesis   string   `json:"hypothesis,omitempty"`
	EvidenceRefs []string `json:"evidence_refs,omitempty"`

	// 2. Code & static hardware diff.
	CanonicalCodeHash string `json:"canonical_code_hash,omitempty"`
	HunkCount         int    `json:"hunk_count,omitempty"`
	LinesAdded        int    `json:"lines_added,omitempty"`
	LinesRemoved      int    `json:"lines_removed,omitempty"`
	ISACanonicalHash  string `json:"isa_canonical_hash,omitempty"`
	ISANoOp           bool   `json:"isa_noop,omitempty"`
	DeltaVGPR         int    `json:"delta_vgpr,omitempty"`
	DeltaLDSBytes     int64  `json:"delta_lds_bytes,omitempty"`
	DeltaSpillBytes   int64  `json:"delta_spill_bytes,omitempty"`
	AutofixCount      int    `json:"autofix_count,omitempty"`

	// 3. Bucketed performance & SOL diff.
	Verdict             string       `json:"verdict"`
	Valid               bool         `json:"valid"`
	GainVsRootPct       float64      `json:"gain_vs_root_pct,omitempty"`
	DeltaVsParentPct    float64      `json:"delta_vs_parent_pct,omitempty"`
	SpeedupVsRoot       float64      `json:"speedup_vs_root,omitempty"`
	SpeedupVsParent     float64      `json:"speedup_vs_parent,omitempty"`
	WeightedSOL         float64      `json:"weighted_sol,omitempty"`
	Buckets             []BucketPerf `json:"buckets,omitempty"`
	TailRegressionCases []int        `json:"tail_regression_cases,omitempty"`

	// 4. Cost, gating & post-ablation hunk pricing.
	LLMThinkMs      int64             `json:"llm_think_ms,omitempty"`
	GPUEvalMs       int64             `json:"gpu_eval_ms,omitempty"`
	InputTokens     int               `json:"input_tokens,omitempty"`
	OutputTokens    int               `json:"output_tokens,omitempty"`
	ReasoningTokens int               `json:"reasoning_tokens,omitempty"`
	GateBlockedBy   string            `json:"gate_blocked_by,omitempty"`
	Hunks           []HunkAttribution `json:"hunks,omitempty"`
}

func (r *optimizeRun) attributionFile() string {
	return filepath.Join(r.outDir, "attribution.jsonl")
}

func (r *optimizeRun) appendAttribution(ctx context.Context, rec AttributionRecord) {
	if rec.Timestamp == "" {
		rec.Timestamp = time.Now().UTC().Format(time.RFC3339)
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return
	}
	r.mu.Lock()
	path := r.attributionFile()
	err = proc.AppendLine(path, b, 0o644)
	if err == nil {
		r.sum.AttributionPath = path
		r.sum.Telemetry.AttributionSteps++
	}
	r.mu.Unlock()
	recordEngineRSIFailure(ctx, r.cfg.Store, r.campaignID, "attribution:append_failed", err)
}

// ComputeBucketPerf partitions cases into up to 4 physical scale buckets (B0_TINY..B3_LARGE),
// evaluates traffic-weighted SOL score via campaign.ComputeWeightedSOL, and lists tail regressions.
func ComputeBucketPerf(
	cases []int,
	rootUs, parentUs, candUs, solFloorUs map[int]float64,
	weights map[int]float64,
) (buckets []BucketPerf, overallSOL float64, tailRegCases []int) {
	if len(cases) == 0 || len(candUs) == 0 {
		return nil, 0, nil
	}
	ordered := slices.Clone(cases)
	sort.SliceStable(ordered, func(i, j int) bool {
		bi, bj := rootUs[ordered[i]], rootUs[ordered[j]]
		if bi > 0 && bj > 0 && bi != bj {
			return bi < bj
		}
		return ordered[i] < ordered[j]
	})

	names := []string{"B0_TINY", "B1_SMALL", "B2_MEDIUM", "B3_LARGE"}
	numBuckets := min(4, len(ordered))
	var allSOL []campaign.SOLCase

	for bIdx := 0; bIdx < numBuckets; bIdx++ {
		lo := (bIdx * len(ordered)) / numBuckets
		hi := ((bIdx + 1) * len(ordered)) / numBuckets
		if lo >= hi {
			continue
		}
		slice := ordered[lo:hi]
		var bSOL []campaign.SOLCase
		var logRoot, logParent, wSum, wParentSum, physSum, physWSum float64
		var validCases []int

		for _, cid := range slice {
			cu := candUs[cid]
			if cu <= 0 {
				continue
			}
			validCases = append(validCases, cid)
			w := 1.0
			if weights != nil && weights[cid] > 0 {
				w = weights[cid]
			}
			ru := rootUs[cid]
			if ru > 0 {
				logRoot += w * math.Log(ru/cu)
				wSum += w
			}
			pu := parentUs[cid]
			if pu > 0 {
				logParent += w * math.Log(pu/cu)
				wParentSum += w
				if cu > pu*1.01 {
					tailRegCases = append(tailRegCases, cid)
				}
			} else if ru > 0 && cu > ru*1.01 {
				tailRegCases = append(tailRegCases, cid)
			}
			floorMs := 0.0
			if solFloorUs != nil && solFloorUs[cid] > 0 {
				floorMs = solFloorUs[cid] / 1000.0
				physPct := math.Min(100.0, 100.0*solFloorUs[cid]/cu)
				physSum += w * physPct
				physWSum += w
			}
			baseMs := ru / 1000.0
			if baseMs <= 0 {
				baseMs = cu / 1000.0
			}
			sc := campaign.SOLCase{
				Name:       strconv.Itoa(cid),
				Weight:     w,
				CandMs:     cu / 1000.0,
				BaseMs:     baseMs,
				SOLFloorMs: floorMs,
				Valid:      true,
			}
			bSOL = append(bSOL, sc)
			allSOL = append(allSOL, sc)
		}
		if len(validCases) == 0 {
			continue
		}
		wsol := round3(campaign.ComputeWeightedSOL(bSOL).WeightedSOL)
		bp := BucketPerf{
			Bucket:      names[bIdx],
			Cases:       validCases,
			WeightedSOL: wsol,
			SOLPct:      math.Round(wsol*10000) / 100,
		}
		if physWSum > 0 {
			bp.PhysicalRooflinePct = math.Round((physSum/physWSum)*100) / 100
		}
		if wSum > 0 {
			bp.SpeedupVsRoot = round3(math.Exp(logRoot / wSum))
		}
		if wParentSum > 0 {
			bp.SpeedupVsParent = round3(math.Exp(logParent / wParentSum))
		}
		buckets = append(buckets, bp)
	}
	if len(allSOL) > 0 {
		overallSOL = round3(campaign.ComputeWeightedSOL(allSOL).WeightedSOL)
	}
	sort.Ints(tailRegCases)
	return buckets, overallSOL, tailRegCases
}

func countSourceDiffStats(parentSrc, candSrc string) (hunks, added, removed int) {
	_, _, hs := computeDiffHunks(parentSrc, candSrc)
	hunks = len(hs)
	for _, h := range hs {
		removed += max(0, h.BaseEnd-h.BaseStart)
		added += max(0, h.CandEnd-h.CandStart)
	}
	return hunks, added, removed
}

func (r *optimizeRun) solFloorsUs() map[int]float64 {
	r.mu.Lock()
	out := make(map[int]float64, len(r.baselineUs))
	for cid, base := range r.baselineUs {
		if base <= 0 {
			continue
		}
		if hr, ok := r.headroomUs[cid]; ok && hr > 0 && base > hr {
			out[cid] = base - hr
		}
	}
	outDir := r.outDir
	ctrlPath := r.cfg.ControlPath
	cases := slices.Clone(r.cfg.Cases)
	arch := r.cfg.ArchSpec
	r.mu.Unlock()

	if arch != nil && arch.CopyBandwidthGBPS != nil && *arch.CopyBandwidthGBPS > 0 {
		bw := *arch.CopyBandwidthGBPS
		peakGFLOPS := 0.0
		if arch.PeakGFLOPS != nil && *arch.PeakGFLOPS > 0 {
			peakGFLOPS = *arch.PeakGFLOPS
		}
		// 1. Prefer operator roofline.json (exact semantic Q_read + Q_write bytes AND W_flops) when present.
		if ctrlPath != "" {
			if rb, rerr := os.ReadFile(filepath.Join(filepath.Dir(ctrlPath), "roofline.json")); rerr == nil {
				var roof struct {
					Shapes map[string]struct {
						ReadBytes  float64         `json:"semantic_Q_read_bytes"`
						WriteBytes float64         `json:"semantic_Q_write_bytes"`
						Flops      json.RawMessage `json:"semantic_W_flops"`
					} `json:"shapes"`
				}
				if json.Unmarshal(rb, &roof) == nil && len(roof.Shapes) > 0 {
					sids := make([]string, 0, len(roof.Shapes))
					for k := range roof.Shapes {
						sids = append(sids, k)
					}
					slices.SortFunc(sids, func(a, b string) int {
						ai, aerr := strconv.Atoi(a)
						bi, berr := strconv.Atoi(b)
						if aerr == nil && berr == nil {
							return ai - bi
						}
						return strings.Compare(a, b)
					})
					for _, cid := range cases {
						if out[cid] > 0 || cid < 1 || cid > len(sids) {
							continue
						}
						sh := roof.Shapes[sids[cid-1]]
						nbytes := sh.ReadBytes + sh.WriteBytes
						flops := sumRooflineFlops(sh.Flops)
						tMemUs := 0.0
						if nbytes > 0 {
							tMemUs = nbytes / (bw * 1e3)
						}
						tCmpUs := 0.0
						if flops > 0 && peakGFLOPS > 0 {
							tCmpUs = flops / (peakGFLOPS * 1e3)
						}
						if floor := math.Max(tMemUs, tCmpUs); floor > 0 {
							out[cid] = floor
						}
					}
				}
			}
		}
	}

	if arch != nil && arch.CopyBandwidthGBPS != nil && *arch.CopyBandwidthGBPS > 0 && outDir != "" {
		bw := *arch.CopyBandwidthGBPS
		for _, wp := range []string{
			filepath.Join(filepath.Dir(outDir), "workloads.json"),
			filepath.Join(outDir, "workloads.json"),
		} {
			b, err := os.ReadFile(wp)
			if err != nil {
				continue
			}
			var wl struct {
				Cases []struct {
					Case    int            `json:"case"`
					Axes    map[string]any `json:"axes"`
					Tensors []struct {
						Name          string   `json:"name"`
						Shape         []int64  `json:"shape"`
						DType         string   `json:"dtype"`
						NumEl         int64    `json:"numel"`
						ValidFraction *float64 `json:"valid_fraction"`
						ValidRule     string   `json:"valid_rule"`
					} `json:"tensors"`
				} `json:"cases"`
			}
			if json.Unmarshal(b, &wl) != nil || len(wl.Cases) == 0 {
				continue
			}
			for _, wc := range wl.Cases {
				if out[wc.Case] > 0 {
					continue
				}
				attendedTokens := attendedKVTokensFromAxes(wc.Axes)
				for _, t := range wc.Tensors {
					low := strings.ToLower(t.Name)
					if t.NumEl > 0 && t.ValidFraction != nil && strings.Contains(t.ValidRule, ">= 0") &&
						(strings.Contains(low, "indices") || strings.Contains(low, "table")) {
						validIdx := int64(math.Ceil(float64(t.NumEl) * (*t.ValidFraction)))
						if strings.Contains(low, "table") {
							ps := max(int64(1), axisInt64(wc.Axes, "page_size"))
							validIdx *= ps
						}
						if validIdx > 0 && (attendedTokens <= 0 || validIdx < attendedTokens) {
							attendedTokens = validIdx
						}
					}
				}
				var readBytes int64
				for _, t := range wc.Tensors {
					if t.NumEl <= 0 {
						continue
					}
					effEl := t.NumEl
					if attendedTokens > 0 && strings.Contains(strings.ToLower(t.Name), "cache") && len(t.Shape) >= 2 && t.Shape[0] > 0 {
						headDim := t.Shape[len(t.Shape)-1]
						if headDim > 0 && attendedTokens*headDim < effEl {
							effEl = attendedTokens * headDim
						}
					}
					readBytes += effEl * workloadDTypeBytes(t.DType)
				}
				if readBytes > 0 {
					// Minimum read traffic / peak DRAM bandwidth gives a strict physical lower bound in us.
					out[wc.Case] = float64(readBytes) / (bw * 1e3)
				}
			}
			break
		}
	}
	return out
}

func sumRooflineFlops(raw json.RawMessage) float64 {
	if len(raw) == 0 {
		return 0
	}
	var f float64
	if json.Unmarshal(raw, &f) == nil {
		return f
	}
	var m map[string]float64
	if json.Unmarshal(raw, &m) == nil {
		var s float64
		for _, v := range m {
			s += v
		}
		return s
	}
	return 0
}

func axisInt64(axes map[string]any, k string) int64 {
	if len(axes) == 0 {
		return 0
	}
	v, ok := axes[k]
	if !ok {
		return 0
	}
	switch x := v.(type) {
	case float64:
		return int64(x)
	case int64:
		return x
	case int:
		return int64(x)
	default:
		return 0
	}
}

func attendedKVTokensFromAxes(axes map[string]any) int64 {
	if len(axes) == 0 {
		return 0
	}
	ps := max(int64(1), axisInt64(axes, "page_size"))
	if nkv := axisInt64(axes, "num_kv_indices"); nkv > 0 {
		return nkv * ps
	}
	if nt, tk := axisInt64(axes, "num_tokens"), axisInt64(axes, "topk"); nt > 0 && tk > 0 {
		return nt * tk
	}
	if bs, mnp := axisInt64(axes, "batch_size"), axisInt64(axes, "max_num_pages"); bs > 0 && mnp > 0 {
		return bs * mnp * ps
	}
	return 0
}

func workloadDTypeBytes(dt string) int64 {
	s := strings.ToLower(strings.TrimSpace(dt))
	switch {
	case strings.Contains(s, "64") || s == "double" || s == "long":
		return 8
	case strings.Contains(s, "32") || s == "float" || s == "int":
		return 4
	case strings.Contains(s, "16") || s == "half" || s == "bf16" || s == "fp16":
		return 2
	case strings.Contains(s, "8") || s == "bool":
		return 1
	default:
		return 2
	}
}

// LoadAttributionLedger reads every JSONL entry from attribution.jsonl.
func LoadAttributionLedger(path string) ([]AttributionRecord, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	var out []AttributionRecord
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec AttributionRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return out, err
		}
		out = append(out, rec)
	}
	return out, sc.Err()
}

// EvidenceAttribution summarizes causal effectiveness of one cited KB card, profiler stall, or bullet.
type EvidenceAttribution struct {
	Ref             string  `json:"ref"`
	Uses            int     `json:"uses"`
	Wins            int     `json:"wins"`
	Regressions     int     `json:"regressions"`
	MeanParentDelta float64 `json:"mean_parent_delta_pct"`
}

// ExplainReport is the white-box causal waterfall view rendered by `kernel-agent-rsi explain`.
type ExplainReport struct {
	RunDir           string                `json:"run_dir"`
	Mode             string                `json:"mode,omitempty"`
	StopReason       string                `json:"stop_reason,omitempty"`
	BestID           string                `json:"best_id,omitempty"`
	BestSpeedupPct   float64               `json:"best_speedup_pct,omitempty"`
	Confirmed        bool                  `json:"confirmed"`
	TotalSteps       int                   `json:"total_steps"`
	TotalLLMThinkMs  int64                 `json:"total_llm_think_ms"`
	TotalGPUEvalMs   int64                 `json:"total_gpu_eval_ms"`
	TotalInputTok    int                   `json:"total_input_tokens"`
	TotalOutputTok   int                   `json:"total_output_tokens"`
	TotalReasonTok   int                   `json:"total_reasoning_tokens"`
	EpochResets      int                   `json:"epoch_resets"`
	GateRejectCounts map[string]int        `json:"gate_reject_counts,omitempty"`
	LineageSteps     []AttributionRecord   `json:"lineage_steps"`
	EvidenceStats    []EvidenceAttribution `json:"evidence_stats,omitempty"`
	DropoutHunks     []HunkAttribution     `json:"dropout_hunks,omitempty"`
}

// ExplainRunDir builds a complete white-box causal attribution report from a run output directory.
func ExplainRunDir(runDir string) (ExplainReport, error) {
	rep := ExplainReport{
		RunDir:           runDir,
		GateRejectCounts: make(map[string]int),
	}
	sumPath := filepath.Join(runDir, "optimize-summary.json")
	if sb, err := os.ReadFile(sumPath); err == nil {
		var sum OptimizeSummary
		if json.Unmarshal(sb, &sum) == nil {
			rep.Mode = sum.Telemetry.OrchestratorMode
			rep.StopReason = sum.StopReason
			rep.Confirmed = sum.Telemetry.ChampionConfirmed
			rep.TotalLLMThinkMs = sum.Telemetry.TotalLLMMs
			rep.TotalGPUEvalMs = sum.Telemetry.TotalEvalMs
			rep.TotalInputTok = sum.Telemetry.TotalInputTokens
			rep.TotalOutputTok = sum.Telemetry.TotalOutputTokens
			rep.TotalReasonTok = sum.Telemetry.TotalReasoningTokens
			if sum.Best != nil {
				rep.BestID = sum.Best.ID
				rep.BestSpeedupPct = sum.Best.SpeedupPct
			}
			if len(sum.DropoutHunks) > 0 {
				rep.DropoutHunks = sum.DropoutHunks
			}
		}
	}
	attrPath := filepath.Join(runDir, "attribution.jsonl")
	recs, err := LoadAttributionLedger(attrPath)
	if err != nil {
		return rep, err
	}
	type evAcc struct {
		uses, wins, regs int
		sumDelta         float64
	}
	evMap := map[string]*evAcc{}
	var thinkSum, evalSum int64
	var inSum, outSum, reasonSum int

	for _, r := range recs {
		rep.TotalSteps++
		thinkSum += r.LLMThinkMs
		evalSum += r.GPUEvalMs
		inSum += r.InputTokens
		outSum += r.OutputTokens
		reasonSum += r.ReasoningTokens
		if r.GateBlockedBy != "" {
			rep.GateRejectCounts[r.GateBlockedBy]++
		}
		switch r.Kind {
		case "epoch_reset":
			rep.EpochResets++
		case "dropout":
			if len(r.Hunks) > 0 {
				rep.DropoutHunks = r.Hunks
			}
		case "screen", "confirm", "quick_eval":
			rep.LineageSteps = append(rep.LineageSteps, r)
		}
		if r.Kind == "screen" {
			for _, ref := range r.EvidenceRefs {
				ref = strings.TrimSpace(ref)
				if ref == "" {
					continue
				}
				a := evMap[ref]
				if a == nil {
					a = &evAcc{}
					evMap[ref] = a
				}
				a.uses++
				a.sumDelta += r.DeltaVsParentPct
				if r.Valid && (r.DeltaVsParentPct > 0 || (r.ParentID == "root" && r.GainVsRootPct > 0)) {
					a.wins++
				} else if !r.Valid || r.DeltaVsParentPct < 0 {
					a.regs++
				}
			}
		}
	}
	if rep.TotalLLMThinkMs == 0 {
		rep.TotalLLMThinkMs = thinkSum
	}
	if evalSum > rep.TotalGPUEvalMs {
		rep.TotalGPUEvalMs = evalSum
	}
	if rep.TotalInputTok == 0 {
		rep.TotalInputTok = inSum
	}
	if rep.TotalOutputTok == 0 {
		rep.TotalOutputTok = outSum
	}
	if rep.TotalReasonTok == 0 {
		rep.TotalReasonTok = reasonSum
	}
	for ref, a := range evMap {
		rep.EvidenceStats = append(rep.EvidenceStats, EvidenceAttribution{
			Ref:             ref,
			Uses:            a.uses,
			Wins:            a.wins,
			Regressions:     a.regs,
			MeanParentDelta: math.Round((a.sumDelta/float64(a.uses))*100) / 100,
		})
	}
	sort.Slice(rep.EvidenceStats, func(i, j int) bool {
		if rep.EvidenceStats[i].Wins != rep.EvidenceStats[j].Wins {
			return rep.EvidenceStats[i].Wins > rep.EvidenceStats[j].Wins
		}
		return rep.EvidenceStats[i].Ref < rep.EvidenceStats[j].Ref
	})
	return rep, nil
}

// Markdown renders a self-explanatory white-box causal waterfall report.
func (rep ExplainReport) Markdown() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "# Causal Attribution Report (`%s`)\n\n", rep.RunDir)
	fmt.Fprintf(&sb, "- **Best**: `%s` (`%+.2f%%` vs root, confirmed=`%v`) | **Mode**: `%s` | **Steps**: `%d` (epoch resets=`%d`)\n",
		rep.BestID, rep.BestSpeedupPct, rep.Confirmed, rep.Mode, rep.TotalSteps, rep.EpochResets)
	reasonPct := 0.0
	if rep.TotalOutputTok > 0 {
		reasonPct = 100.0 * float64(rep.TotalReasonTok) / float64(rep.TotalOutputTok)
	}
	fmt.Fprintf(&sb, "- **Budget Breakdown**: LLM=`%dms` | GPU Eval=`%dms` | Input=`%d` tok | Output=`%d` tok (reasoning=`%.1f%%`)\n",
		rep.TotalLLMThinkMs, rep.TotalGPUEvalMs, rep.TotalInputTok, rep.TotalOutputTok, reasonPct)
	if rep.StopReason != "" {
		fmt.Fprintf(&sb, "- **Stop Reason**: `%s`\n", rep.StopReason)
	}

	if len(rep.LineageSteps) > 0 {
		sb.WriteString("\n## 1. Lineage & Bucket Waterfall\n\n")
		sb.WriteString("| Kind | Step | Parent -> Mechanism | Verdict | vs Parent | vs Root | SOL | Static Diff | Blocked/Hypothesis |\n")
		sb.WriteString("| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |\n")
		for _, s := range rep.LineageSteps {
			st := fmt.Sprintf("hunks=%d +%d/-%d", s.HunkCount, s.LinesAdded, s.LinesRemoved)
			if s.DeltaVGPR != 0 || s.DeltaLDSBytes != 0 || s.DeltaSpillBytes != 0 {
				st += fmt.Sprintf(" vgpr=%+d lds=%+dB spill=%+dB", s.DeltaVGPR, s.DeltaLDSBytes, s.DeltaSpillBytes)
			}
			if s.ISANoOp {
				st += " [ISA_NOOP]"
			}
			note := s.Hypothesis
			if s.GateBlockedBy != "" {
				note = "[" + s.GateBlockedBy + "] " + note
			}
			if len(note) > 64 {
				note = verify.ClipHead(note, 61) + "..."
			}
			fmt.Fprintf(&sb, "| %s | `%s` | `%s` -> `%s` | `%s` | %+.2f%% | %.3fx | %.3f | %s | %s |\n",
				s.Kind, s.StepID, s.ParentID, s.MechanismTag, s.Verdict,
				s.DeltaVsParentPct, s.SpeedupVsRoot, s.WeightedSOL, st, strings.ReplaceAll(note, "|", "/"))
		}
	}

	if len(rep.EvidenceStats) > 0 {
		sb.WriteString("\n## 2. Evidence & Knowledge Card Attribution\n\n")
		sb.WriteString("| Cited Evidence / Card ID | Uses | Wins | Regressions | Mean vs Parent |\n")
		sb.WriteString("| --- | ---: | ---: | ---: | ---: |\n")
		for _, ev := range rep.EvidenceStats {
			fmt.Fprintf(&sb, "| `%s` | %d | %d | %d | %+.2f%% |\n",
				ev.Ref, ev.Uses, ev.Wins, ev.Regressions, ev.MeanParentDelta)
		}
	}

	if len(rep.DropoutHunks) > 0 {
		sb.WriteString("\n## 3. Hunk-Level Ablation Net Contribution (Optimization Dropout)\n\n")
		sb.WriteString("| Hunk | Candidate Lines | Marginal Net Gain | Decision | Excerpt |\n")
		sb.WriteString("| ---: | --- | ---: | --- | --- |\n")
		for _, h := range rep.DropoutHunks {
			gain, dec := "not measured", "KEPT (not measured: "+h.Unmeasured+")"
			if h.MarginalGainPct != nil {
				gain = fmt.Sprintf("%+.2f%%", *h.MarginalGainPct)
				switch {
				case !h.Kept:
					dec = "DROPPED (0/negative gain)"
				case *h.MarginalGainPct > dropoutTolerancePct:
					dec = "KEPT (essential)"
				default:
					dec = "KEPT (no clear effect)"
				}
			}
			fmt.Fprintf(&sb, "| #%d | L%d..L%d | %s | %s | `%s` |\n",
				h.HunkIndex, h.CandidateLines[0]+1, h.CandidateLines[1], gain, strings.ReplaceAll(dec, "|", "/"), strings.ReplaceAll(h.Excerpt, "|", "/"))
		}
	}

	if len(rep.GateRejectCounts) > 0 {
		sb.WriteString("\n## 4. Gate & Guardrail Intercept Breakdown\n\n")
		keys := make([]string, 0, len(rep.GateRejectCounts))
		for k := range rep.GateRejectCounts {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&sb, "- `%s`: %d\n", k, rep.GateRejectCounts[k])
		}
	}
	return sb.String()
}
