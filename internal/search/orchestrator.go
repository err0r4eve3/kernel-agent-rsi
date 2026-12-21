package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/brief"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// OptimizeConfig configures the autonomous kopt search loop around the deterministic funnel.
// v0.6 adds slow-LLM features: single-turn compressed brief, surgical edits/param_overrides,
// batch proposals, async producer-consumer prefetch, bandit scheduling, in-loop multi-fidelity
// autotune, periodic RSI dream->gate->apply, checkpoint resume, and dispatch router codegen.
type OptimizeConfig struct {
	ControlPath       string                   `json:"control_path,omitempty"`
	Cases             []int                    `json:"cases,omitempty"`
	CaseFeatures      [][]float64              `json:"case_features,omitempty"`
	Strategy          Strategy                 `json:"strategy,omitempty"`
	BeamWidth         int                      `json:"beam_width,omitempty"`
	NumIslands        int                      `json:"num_islands,omitempty"`
	MigrationInterval int                      `json:"migration_interval,omitempty"`
	Budget            int                      `json:"budget,omitempty"`
	BatchSize         int                      `json:"batch_size,omitempty"`
	PrefetchDepth     int                      `json:"prefetch_depth,omitempty"` // >= 1 overlaps slow LLM generation N+1 with GPU evaluation N
	MaxRepairAttempts int                      `json:"max_repair_attempts,omitempty"`
	MaxBriefBytes     int                      `json:"max_brief_bytes,omitempty"`
	AvailableFamilies []string                 `json:"available_families,omitempty"`
	Proposer          Proposer                 `json:"-"`
	Adapter           *adapter.Runner          `json:"-"`
	T1Resident        *adapter.ResidentWorker  `json:"-"`
	Verifier          *verify.Client           `json:"-"`
	MemoryStore       *memory.Store            `json:"-"`
	KBStore           *kb.Store                `json:"-"`
	ArchSpec          *verify.ArchSpec         `json:"arch_spec,omitempty"`
	HostGuard         *adapter.HostGuardConfig `json:"host_guard,omitempty"`
	TuneSpace         *TuneSpace               `json:"tune_space,omitempty"`
	MultiFidelityTune bool                     `json:"multi_fidelity_tune,omitempty"`
	PromoteTopK       int                      `json:"promote_top_k,omitempty"`
	RSIDreamInterval  int                      `json:"rsi_dream_interval,omitempty"`
	EnableAutoRouter  bool                     `json:"enable_auto_router,omitempty"`
	StateFile         string                   `json:"state_file,omitempty"`
	OutputDir         string                   `json:"output_dir,omitempty"`
	CacheFile         string                   `json:"cache_file,omitempty"`
	SkipT0            bool                     `json:"skip_t0,omitempty"`
	TimingMode        string                   `json:"timing_mode,omitempty"`
	FlushBytes        int64                    `json:"flush_bytes,omitempty"`
	PairedProcs       int                      `json:"paired_procs,omitempty"`
	PairedSamples     int                      `json:"paired_samples,omitempty"`
	Monitor           string                   `json:"monitor,omitempty"`
	GPUCostPerSecUSD  float64                  `json:"gpu_cost_per_sec_usd,omitempty"`
	ProfileSummary    string                   `json:"profile_summary,omitempty"`
}

// SlowLLMTelemetry tracks sample-efficiency and async overlap metrics for slow self-hosted LLMs.
type SlowLLMTelemetry struct {
	LLMCalls              int     `json:"llm_calls"`
	CandidatesEvaluated   int     `json:"candidates_evaluated"`
	EvaluationsPerLLMCall float64 `json:"evaluations_per_llm_call"`
	MeanTokensPerSec      float64 `json:"mean_tokens_per_sec"`
	OverlapSavedMs        int64   `json:"overlap_saved_ms"`
	PortfolioSpeedup      float64 `json:"portfolio_speedup"`
	RouterSynthesized     bool    `json:"router_synthesized"`
	RouterHeaderPath      string  `json:"router_header_path,omitempty"`
	RSIGatesPassed        int     `json:"rsi_gates_passed"`
}

// OptimizeSummary is persisted to output_dir/optimize-summary.json.
type OptimizeSummary struct {
	Strategy      Strategy          `json:"strategy"`
	IterationsRun int               `json:"iterations_run"`
	RepairTries   int               `json:"repair_tries"`
	Duplicates    int               `json:"duplicates_skipped"`
	Best          *Candidate        `json:"best,omitempty"`
	Portfolio     PortfolioSummary  `json:"portfolio"`
	Telemetry     SlowLLMTelemetry  `json:"telemetry"`
	GridOccupied  int               `json:"grid_occupied"`
	Pareto        ParetoReport      `json:"pareto"`
	Candidates    []*Candidate      `json:"candidates"`
	TuneReport    *TuneReport       `json:"tune_report,omitempty"`
	Dispatch      *DispatchArtifact `json:"dispatch,omitempty"`
}

type loopSnapshot struct {
	iter         int
	parentID     string
	parentSource string
	briefText    string
	rec          ActionRecommendation
}

type prefetchedItem struct {
	snap loopSnapshot
	prop ProposalResponse
	err  error
	dur  time.Duration
}

func extractCaseMetrics(verdicts []verify.VerdictResult) (lats map[int]float64, vmap map[int]string, base map[int]float64) {
	lats = make(map[int]float64)
	vmap = make(map[int]string)
	base = make(map[int]float64)
	for _, v := range verdicts {
		var cid int
		switch cv := v.Case.(type) {
		case float64:
			cid = int(cv)
		case int:
			cid = cv
		case json.Number:
			n, _ := cv.Int64()
			cid = int(n)
		default:
			if _, err := fmt.Sscanf(fmt.Sprintf("%v", cv), "%d", &cid); err != nil {
				continue
			}
		}
		vmap[cid] = v.Verdict
		if v.CandidateUs != nil && *v.CandidateUs > 0 {
			lats[cid] = *v.CandidateUs
		}
		if v.ControlUs != nil && *v.ControlUs > 0 {
			base[cid] = *v.ControlUs
		}
	}
	return lats, vmap, base
}

func materializeProposal(parentSource string, prop ProposalResponse) (string, error) {
	if strings.TrimSpace(prop.CandidateSource) != "" {
		return prop.CandidateSource, nil
	}
	cur := parentSource
	var err error
	if len(prop.Edits) > 0 {
		cur, err = patch.ApplyEdits(cur, prop.Edits)
		if err != nil {
			return "", fmt.Errorf("patch apply failed: %w", err)
		}
	}
	if len(prop.ParamOverrides) > 0 {
		cur, _, err = patch.ApplyParamOverrides(cur, prop.ParamOverrides)
		if err != nil {
			return "", fmt.Errorf("param override failed: %w", err)
		}
	}
	if strings.TrimSpace(cur) == "" {
		return "", fmt.Errorf("proposal produced empty source")
	}
	return cur, nil
}

// RunOptimize executes the autonomous search loop (kopt) strictly decoupled from the judge (funnel).
// When PrefetchDepth >= 1, LLM generation overlaps with single-GPU evaluation in a safe producer-consumer pipeline.
func RunOptimize(ctx context.Context, cfg OptimizeConfig) (OptimizeSummary, error) {
	if cfg.Proposer == nil {
		return OptimizeSummary{}, fmt.Errorf("OptimizeConfig.Proposer is required")
	}
	if cfg.Budget <= 0 {
		cfg.Budget = 3
	}
	if cfg.MaxRepairAttempts <= 0 {
		cfg.MaxRepairAttempts = 3
	}
	if cfg.MaxBriefBytes <= 0 {
		cfg.MaxBriefBytes = brief.DefaultMaxBytes
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 1
	}
	outDir := cfg.OutputDir
	if outDir == "" {
		var err error
		outDir, err = os.MkdirTemp("", "karsi-opt-*")
		if err != nil {
			return OptimizeSummary{}, err
		}
	}
	_ = os.MkdirAll(outDir, 0o755)
	cacheFile := cfg.CacheFile
	if cacheFile == "" {
		cacheFile = filepath.Join(outDir, "t1-cache.json")
	}

	ctrlRaw, err := os.ReadFile(cfg.ControlPath)
	if err != nil {
		return OptimizeSummary{}, err
	}
	ext := filepath.Ext(cfg.ControlPath)
	if ext == "" {
		ext = ".txt"
	}

	archPath := cfg.StateFile
	banditPath := ""
	if archPath != "" {
		banditPath = archPath + ".bandit.json"
	}

	var arch *Archive
	var bandit *Bandit
	if archPath != "" {
		if loaded, lerr := LoadArchive(archPath); lerr == nil {
			arch = loaded
		}
		if loadedB, berr := LoadBandit(banditPath); berr == nil {
			bandit = loadedB
		}
	}
	if arch == nil {
		arch = NewArchive(cfg.Strategy, cfg.BeamWidth, cfg.NumIslands, cfg.MigrationInterval)
		arch.Record(Candidate{
			ID:         "root",
			Family:     "baseline",
			SourcePath: cfg.ControlPath,
			Verdict:    "CONTROL_ONLY",
			SpeedupPct: 0.0,
			Island:     0,
			Valid:      true,
		}, string(ctrlRaw))
	}
	if bandit == nil {
		bandit = NewBandit()
	}

	var mu sync.Mutex
	baselineUs := make(map[int]float64)
	var failureDigests []string
	var points []CostPoint
	sum := OptimizeSummary{Strategy: arch.Strategy}
	var tpsSum float64
	var tpsCnt int
	episodesSinceDream := 0

	buildSnapshotLocked := func(iter int) loopSnapshot {
		var closed *memory.ClosedIndexReport
		var mixed []memory.MixedEffectHit
		if cfg.MemoryStore != nil {
			if c, err := cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{ClosedOnly: true}); err == nil {
				closed = &c
			}
			if m, err := cfg.MemoryStore.FindMixedEffects(); err == nil {
				mixed = m
			}
		}
		rec := bandit.RecommendNext(arch, cfg.Cases, closed, mixed, nil, cfg.AvailableFamilies)
		parentID := rec.ParentID
		parentNode := arch.byID[parentID]
		if parentNode == nil {
			parentNode = arch.SelectParent(iter)
		}
		parentBytes := ctrlRaw
		if parentNode != nil {
			if b, rerr := os.ReadFile(parentNode.SourcePath); rerr == nil {
				parentBytes = b
			}
			parentID = parentNode.ID
		}
		ps := arch.PortfolioSummary(baselineUs)
		var pv *brief.PortfolioView
		if ps.PortfolioTotalUs > 0 {
			pv = &brief.PortfolioView{
				BaselineTotalUs:   ps.BaselineTotalUs,
				BestSingleTotalUs: ps.BestSingleTotalUs,
				PortfolioTotalUs:  ps.PortfolioTotalUs,
				PortfolioSpeedup:  ps.PortfolioSpeedup,
				LaggingCases:      ps.LaggingCases,
				PerCaseBestUs:     ps.PerCaseBestUs,
			}
		}
		bRep, _ := brief.Build(brief.Config{
			MemoryStore:    cfg.MemoryStore,
			KBStore:        cfg.KBStore,
			Portfolio:      pv,
			Directive:      &brief.Directive{ParentID: parentID, TargetCases: rec.TargetCases, Family: rec.Family, Rationale: rec.Rationale},
			ProfileSummary: cfg.ProfileSummary,
			FailureDigests: append([]string{}, failureDigests...),
			Query:          rec.Family + " " + cfg.ProfileSummary,
			MaxBytes:       cfg.MaxBriefBytes,
			AllowBatch:     cfg.BatchSize,
			AllowTuneSpace: true,
		})
		return loopSnapshot{
			iter:         iter,
			parentID:     parentID,
			parentSource: string(parentBytes),
			briefText:    bRep.Markdown,
			rec:          rec,
		}
	}

	compressDiag := func(rawTrace string) string {
		if cfg.Verifier == nil || rawTrace == "" {
			return rawTrace
		}
		if diag, derr := cfg.Verifier.ParseCompilerDiag(rawTrace, 8); derr == nil && diag.CompressedDigest != "" {
			return diag.CompressedDigest
		}
		return rawTrace
	}

	recordFailureDigest := func(msg string) {
		mu.Lock()
		defer mu.Unlock()
		if len(msg) > 200 {
			msg = msg[:200]
		}
		failureDigests = append([]string{msg}, failureDigests...)
		if len(failureDigests) > 3 {
			failureDigests = failureDigests[:3]
		}
	}

	evalProposal := func(snap loopSnapshot, subIdx int, prop ProposalResponse) error {
		items := []ProposalResponse{prop}
		if len(prop.Batch) > 0 {
			items = prop.Batch
		}
		for bIdx, item := range items {
			candTag := fmt.Sprintf("it%02d", snap.iter)
			if len(prop.Batch) > 0 {
				candTag = fmt.Sprintf("it%02d-b%d", snap.iter, subIdx+bIdx)
			}
			fam := item.Family
			if fam == "" {
				fam = snap.rec.Family
			}
			diagTrace := ""
			curProp := item
			for repair := 0; repair <= cfg.MaxRepairAttempts; repair++ {
				if repair > 0 {
					sum.RepairTries++
					sum.Telemetry.LLMCalls++
					rReq := ProposalRequest{
						Iteration:       snap.iter,
						RepairAttempt:   repair,
						ParentID:        snap.parentID,
						ParentSource:    snap.parentSource,
						DiagnosticTrace: diagTrace,
						Brief:           snap.briefText,
						TargetCases:     curProp.TargetCases,
						RecommendedFamily: fam,
						AllowPatch:      true,
					}
					repaired, rerr := cfg.Proposer.Propose(ctx, rReq)
					if rerr != nil {
						recordFailureDigest("repair proposer error: " + rerr.Error())
						break
					}
					if repaired.TokensPerSec > 0 {
						tpsSum += repaired.TokensPerSec
						tpsCnt++
					}
					curProp = repaired
				}

				candSrc, merr := materializeProposal(snap.parentSource, curProp)
				if merr != nil {
					diagTrace = merr.Error()
					recordFailureDigest(diagTrace)
					continue
				}
				if ext != ".json" && ext != ".md" && ext != ".txt" {
					if berr := patch.CheckDelimiterBalance(candSrc); berr != nil {
						diagTrace = berr.Error()
						recordFailureDigest("syntax: " + diagTrace)
						continue
					}
				}
				if repair == 0 {
					mu.Lock()
					dup := arch.Seen(candSrc)
					mu.Unlock()
					if dup {
						sum.Duplicates++
						break
					}
				}

				if cfg.HostGuard != nil && (cfg.HostGuard.MinFreeMemMB > 0 || cfg.HostGuard.MaxRunnableProcs > 0) {
					if grep := adapter.CheckHostGuard(*cfg.HostGuard); !grep.Passed {
						return fmt.Errorf("host guard blocked GPU eval: %v", grep.Reasons)
					}
				}

				candID := fmt.Sprintf("%s-r%d", candTag, repair)
				candPath := filepath.Join(outDir, candID+ext)
				if err := os.WriteFile(candPath, []byte(candSrc), 0o644); err != nil {
					return err
				}

				// If proposal carries a TuneSpace, run zero-LLM-turn multi-fidelity autotune first!
				if curProp.TuneSpace != nil && len(curProp.TuneSpace.Params) > 0 {
					tr, terr := RunAutotune(TuneConfig{
						TemplatePath:  candPath,
						ControlPath:   cfg.ControlPath,
						Cases:         cfg.Cases,
						Space:         *curProp.TuneSpace,
						Adapter:       cfg.Adapter,
						T1Resident:    cfg.T1Resident,
						Verifier:      cfg.Verifier,
						MemoryStore:   cfg.MemoryStore,
						ArchSpec:      cfg.ArchSpec,
						MultiFidelity: true,
						PromoteTopK:   maxInt(1, cfg.PromoteTopK),
						CacheFile:     cacheFile,
						OutputDir:     filepath.Join(outDir, "tune-"+candID),
						SkipT0:        cfg.SkipT0,
						TimingMode:    cfg.TimingMode,
						FlushBytes:    cfg.FlushBytes,
						PairedProcs:   cfg.PairedProcs,
						PairedSample:  cfg.PairedSamples,
						Monitor:       cfg.Monitor,
					})
					if terr == nil {
						sum.TuneReport = &tr
						sum.Telemetry.CandidatesEvaluated += tr.TrialsRun
						if tr.BestCandPath != "" {
							candPath = tr.BestCandPath
							if bb, rerr := os.ReadFile(candPath); rerr == nil {
								candSrc = string(bb)
							}
						}
					}
				}

				t0 := time.Now()
				var earlyLam *float64
				if len(curProp.TargetCases) == 0 && len(prop.Batch) == 0 {
					lv := 0.5
					earlyLam = &lv
				}
				srep, serr := funnel.RunScreen(funnel.ScreenConfig{
					ControlPath:     cfg.ControlPath,
					CandidatePath:   candPath,
					Cases:           cfg.Cases,
					Adapter:         cfg.Adapter,
					T1Resident:      cfg.T1Resident,
					Verifier:        cfg.Verifier,
					MemoryStore:     cfg.MemoryStore,
					EpisodeID:       "opt-" + candID,
					Family:          fam,
					CacheFile:       cacheFile,
					OutputDir:       filepath.Join(outDir, "screen-"+candID),
					SkipT0:          cfg.SkipT0,
					TimingMode:      cfg.TimingMode,
					FlushBytes:      cfg.FlushBytes,
					PairedProcs:     cfg.PairedProcs,
					PairedSamples:   cfg.PairedSamples,
					Monitor:         cfg.Monitor,
					EarlyStopLambda: earlyLam,
				})
				wall := time.Since(t0).Seconds()
				if serr != nil {
					diagTrace = compressDiag(serr.Error())
					recordFailureDigest(diagTrace)
					continue
				}

				sum.Telemetry.CandidatesEvaluated++
				gainPct, verdict := meanVerdictGain(srep.Verdicts)
				caseLats, caseVerds, caseBases := extractCaseMetrics(srep.Verdicts)
				if len(srep.Verdicts) == 0 {
					switch srep.ErrorStage {
					case "compile":
						verdict = "COMPILE_ERROR"
					case "sanitizer":
						verdict = "SANITIZER_ERROR"
					case "check":
						verdict = "INCORRECT"
					default:
						verdict = "REJECTED_" + srep.StageReached
					}
				}
				valid := srep.Passed
				speedupRatio := 1.0
				if valid && gainPct < 100.0 {
					speedupRatio = 100.0 / (100.0 - gainPct)
				}

				mu.Lock()
				for cid, bu := range caseBases {
					if _, exists := baselineUs[cid]; !exists && bu > 0 {
						baselineUs[cid] = bu
					}
				}
				arch.Record(Candidate{
					ID:              candID,
					ParentID:        snap.parentID,
					Family:          fam,
					EpisodeID:       srep.EpisodeRecorded,
					SourcePath:      candPath,
					Verdict:         verdict,
					SpeedupPct:      gainPct,
					CaseLatenciesUs: caseLats,
					CaseVerdicts:    caseVerds,
					FeatureX:        curProp.FeatureX,
					FeatureY:        curProp.FeatureY,
					Island:          snap.iter % maxInt(1, arch.NumIslands),
					Valid:           valid,
				}, candSrc)
				bandit.Observe(fam, gainPct, valid && gainPct > 0)
				if archPath != "" {
					_ = arch.Save(archPath)
					_ = bandit.Save(banditPath)
				}
				mu.Unlock()

				points = append(points, CostPoint{
					ID:           candID,
					Speedup:      speedupRatio,
					TotalCostUSD: curProp.CostUSD + wall*cfg.GPUCostPerSecUSD,
					GPUSec:       wall,
					WallSec:      wall,
					InputTokens:  curProp.InputTokens,
					OutputTokens: curProp.OutputTokens,
					Valid:        valid,
				})

				// Periodic RSI self-evolution: dream -> gate (outside $HOME) -> apply.
				episodesSinceDream++
				if cfg.MemoryStore != nil && cfg.RSIDreamInterval > 0 && episodesSinceDream >= cfg.RSIDreamInterval {
					episodesSinceDream = 0
					runID := fmt.Sprintf("auto-%d", time.Now().UTC().UnixNano())
					if dr, derr := rsi.Dream(cfg.MemoryStore, runID, rsi.DeterministicSynthesizer); derr == nil {
						if gr, gerr := rsi.RunGate(cfg.MemoryStore, rsi.GateConfig{
							RunID:      runID,
							StagingDir: dr.StagingDir,
						}); gerr == nil && gr.Passed {
							if aerr := rsi.Apply(cfg.MemoryStore, runID); aerr == nil {
								sum.Telemetry.RSIGatesPassed++
							}
						}
					}
				}

				if srep.ErrorStage == "compile" || srep.ErrorStage == "sanitizer" || srep.ErrorStage == "check" {
					raw := srep.DiagnosticTrace
					if raw == "" {
						raw = srep.Reason
					}
					diagTrace = compressDiag(raw)
					recordFailureDigest(srep.ErrorStage + ": " + diagTrace)
					continue
				}
				break
			}
		}
		return nil
	}

	// Execute either async pipelined producer-consumer (PrefetchDepth >= 1) or sequential loop.
	if cfg.PrefetchDepth >= 1 && cfg.Budget > 1 {
		ch := make(chan prefetchedItem, cfg.PrefetchDepth)
		pctx, pcancel := context.WithCancel(ctx)
		defer pcancel()
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer close(ch)
			for iter := 0; iter < cfg.Budget; iter++ {
				if pctx.Err() != nil {
					return
				}
				mu.Lock()
				snap := buildSnapshotLocked(iter)
				mu.Unlock()
				req := ProposalRequest{
					Iteration:         iter,
					ParentID:          snap.parentID,
					ParentSource:      snap.parentSource,
					Brief:             snap.briefText,
					TargetCases:       snap.rec.TargetCases,
					RecommendedFamily: snap.rec.Family,
					AllowPatch:        true,
					AllowBatch:        cfg.BatchSize,
					AllowTuneSpace:    true,
				}
				t0 := time.Now()
				prop, perr := cfg.Proposer.Propose(pctx, req)
				dur := time.Since(t0)
				select {
				case ch <- prefetchedItem{snap: snap, prop: prop, err: perr, dur: dur}:
				case <-pctx.Done():
					return
				}
			}
		}()

		prevEvalDone := false
		for {
			waitStart := time.Now()
			item, ok := <-ch
			waited := time.Since(waitStart)
			if !ok {
				break
			}
			sum.Telemetry.LLMCalls++
			if item.err != nil {
				recordFailureDigest("proposer error: " + item.err.Error())
				continue
			}
			if item.prop.TokensPerSec > 0 {
				tpsSum += item.prop.TokensPerSec
				tpsCnt++
			}
			if prevEvalDone && item.dur > waited {
				sum.Telemetry.OverlapSavedMs += (item.dur - waited).Milliseconds()
			}
			if err := evalProposal(item.snap, 0, item.prop); err != nil {
				pcancel()
				wg.Wait()
				return sum, err
			}
			prevEvalDone = true
			sum.IterationsRun++
		}
		wg.Wait()
	} else {
		for iter := 0; iter < cfg.Budget; iter++ {
			mu.Lock()
			snap := buildSnapshotLocked(iter)
			mu.Unlock()
			req := ProposalRequest{
				Iteration:         iter,
				ParentID:          snap.parentID,
				ParentSource:      snap.parentSource,
				Brief:             snap.briefText,
				TargetCases:       snap.rec.TargetCases,
				RecommendedFamily: snap.rec.Family,
				AllowPatch:        true,
				AllowBatch:        cfg.BatchSize,
				AllowTuneSpace:    true,
			}
			sum.Telemetry.LLMCalls++
			prop, perr := cfg.Proposer.Propose(ctx, req)
			if perr != nil {
				recordFailureDigest("proposer error: " + perr.Error())
				continue
			}
			if prop.TokensPerSec > 0 {
				tpsSum += prop.TokensPerSec
				tpsCnt++
			}
			if err := evalProposal(snap, 0, prop); err != nil {
				return sum, err
			}
			sum.IterationsRun++
		}
	}

	// Post-loop optional autotune if user provided a global TuneSpace.
	sum.Best = arch.Best()
	if cfg.TuneSpace != nil && sum.Best != nil && sum.Best.ID != "root" && sum.TuneReport == nil {
		if tr, terr := RunAutotune(TuneConfig{
			TemplatePath:  sum.Best.SourcePath,
			ControlPath:   cfg.ControlPath,
			Cases:         cfg.Cases,
			Space:         *cfg.TuneSpace,
			Adapter:       cfg.Adapter,
			T1Resident:    cfg.T1Resident,
			Verifier:      cfg.Verifier,
			MemoryStore:   cfg.MemoryStore,
			ArchSpec:      cfg.ArchSpec,
			MultiFidelity: cfg.MultiFidelityTune,
			PromoteTopK:   cfg.PromoteTopK,
			CacheFile:     cacheFile,
			OutputDir:     filepath.Join(outDir, "autotune"),
			SkipT0:        cfg.SkipT0,
			TimingMode:    cfg.TimingMode,
			FlushBytes:    cfg.FlushBytes,
			PairedProcs:   cfg.PairedProcs,
			PairedSample:  cfg.PairedSamples,
			Monitor:       cfg.Monitor,
		}); terr == nil {
			sum.TuneReport = &tr
		}
	}

	sum.Portfolio = arch.PortfolioSummary(baselineUs)
	sum.GridOccupied = arch.GridSize()
	sum.Candidates = arch.All
	sum.Pareto = ComputePareto(points)
	sum.Telemetry.PortfolioSpeedup = sum.Portfolio.PortfolioSpeedup
	if sum.Telemetry.LLMCalls > 0 {
		sum.Telemetry.EvaluationsPerLLMCall = float64(sum.Telemetry.CandidatesEvaluated) / float64(sum.Telemetry.LLMCalls)
	}
	if tpsCnt > 0 {
		sum.Telemetry.MeanTokensPerSec = tpsSum / float64(tpsCnt)
	}

	// Optional shape dispatch router synthesis + C/C++ header generation.
	if cfg.EnableAutoRouter && cfg.Verifier != nil && len(cfg.CaseFeatures) == len(cfg.Cases) && len(cfg.Cases) > 0 {
		if art, rerr := SynthesizeDispatchRouter(cfg.Verifier, arch, cfg.Cases, cfg.CaseFeatures, baselineUs, len(cfg.Cases)*2, "interpolate"); rerr == nil {
			hdrPath := filepath.Join(outDir, "dispatch_router.h")
			_ = os.WriteFile(hdrPath, []byte(art.HeaderCode), 0o644)
			if rb, jerr := json.MarshalIndent(art, "", "  "); jerr == nil {
				_ = os.WriteFile(filepath.Join(outDir, "dispatch_router.json"), append(rb, '\n'), 0o644)
			}
			sum.Dispatch = &art
			sum.Telemetry.RouterSynthesized = true
			sum.Telemetry.RouterHeaderPath = hdrPath
		}
	}

	if b, err := json.MarshalIndent(sum, "", "  "); err == nil {
		_ = os.WriteFile(filepath.Join(outDir, "optimize-summary.json"), append(b, '\n'), 0o644)
	}
	return sum, nil
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
