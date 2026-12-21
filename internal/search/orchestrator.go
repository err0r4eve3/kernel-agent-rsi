package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// OptimizeConfig configures the autonomous kopt search loop around the deterministic funnel.
type OptimizeConfig struct {
	ControlPath       string
	Cases             []int
	Strategy          Strategy
	BeamWidth         int
	NumIslands        int
	MigrationInterval int
	Budget            int
	MaxRepairAttempts int
	Proposer          Proposer
	Adapter           *adapter.Runner
	T1Resident        *adapter.ResidentWorker
	Verifier          *verify.Client
	MemoryStore       *memory.Store
	KBStore           *kb.Store
	TuneSpace         *TuneSpace
	OutputDir         string
	CacheFile         string
	SkipT0            bool
	TimingMode        string
	FlushBytes        int64
	PairedProcs       int
	PairedSamples     int
	Monitor           string
	GPUCostPerSecUSD  float64
	ProfileSummary    string
}

// OptimizeSummary is persisted to output_dir/optimize-summary.json.
type OptimizeSummary struct {
	Strategy      Strategy     `json:"strategy"`
	IterationsRun int          `json:"iterations_run"`
	RepairTries   int          `json:"repair_tries"`
	Duplicates    int          `json:"duplicates_skipped"`
	Best          *Candidate   `json:"best,omitempty"`
	GridOccupied  int          `json:"grid_occupied"`
	Pareto        ParetoReport `json:"pareto"`
	Candidates    []*Candidate `json:"candidates"`
	TuneReport    *TuneReport  `json:"tune_report,omitempty"`
}

// RunOptimize executes the autonomous search loop (kopt) strictly decoupled from the judge (funnel):
// select parent -> gather low-entropy context (L0/KB/closed-index) -> propose -> screen
// -> bounded reflector repair (<= MaxRepairAttempts) -> archive update -> Pareto summary.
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

	arch := NewArchive(cfg.Strategy, cfg.BeamWidth, cfg.NumIslands, cfg.MigrationInterval)
	arch.Record(Candidate{
		ID:         "root",
		Family:     "baseline",
		SourcePath: cfg.ControlPath,
		Verdict:    "CONTROL_ONLY",
		SpeedupPct: 0.0,
		Island:     0,
		Valid:      true,
	}, string(ctrlRaw))

	var points []CostPoint
	sum := OptimizeSummary{Strategy: arch.Strategy}

	for iter := 0; iter < cfg.Budget; iter++ {
		parent := arch.SelectParent(iter)
		if parent == nil {
			break
		}
		parentBytes, rerr := os.ReadFile(parent.SourcePath)
		if rerr != nil {
			parentBytes = ctrlRaw
		}

		// Build compact low-entropy context.
		var memCtx, closedCtx, kbCtx string
		if cfg.MemoryStore != nil {
			if hits, herr := cfg.MemoryStore.Recall(parent.Family, 3); herr == nil && len(hits) > 0 {
				b, _ := json.Marshal(hits)
				memCtx = string(b)
			}
			if cov, cerr := cfg.MemoryStore.ClosedIndex(memory.ClosedIndexOptions{ClosedOnly: true}); cerr == nil && len(cov.Entries) > 0 {
				b, _ := json.Marshal(cov.Entries)
				closedCtx = string(b)
			}
		}
		if cfg.KBStore != nil {
			q := parent.Family + " " + cfg.ProfileSummary
			if hits := cfg.KBStore.Search(q, 3); len(hits) > 0 {
				b, _ := json.Marshal(hits)
				kbCtx = string(b)
			}
		}

		diagTrace := ""
		for repair := 0; repair <= cfg.MaxRepairAttempts; repair++ {
			if repair > 0 {
				sum.RepairTries++
			}
			req := ProposalRequest{
				Iteration:       iter,
				RepairAttempt:   repair,
				ParentID:        parent.ID,
				ParentSource:    string(parentBytes),
				DiagnosticTrace: diagTrace,
				ClosedFamilies:  closedCtx,
				KBContext:       kbCtx,
				MemoryContext:   memCtx,
				ProfileSummary:  cfg.ProfileSummary,
			}
			prop, perr := cfg.Proposer.Propose(ctx, req)
			if perr != nil {
				break
			}
			if arch.Seen(prop.CandidateSource) && repair == 0 {
				sum.Duplicates++
				break
			}

			candID := fmt.Sprintf("it%02d-r%d", iter, repair)
			candPath := filepath.Join(outDir, candID+ext)
			if err := os.WriteFile(candPath, []byte(prop.CandidateSource), 0o644); err != nil {
				return sum, err
			}

			t0 := time.Now()
			lam := 0.5
			srep, serr := funnel.RunScreen(funnel.ScreenConfig{
				ControlPath:     cfg.ControlPath,
				CandidatePath:   candPath,
				Cases:           cfg.Cases,
				Adapter:         cfg.Adapter,
				T1Resident:      cfg.T1Resident,
				Verifier:        cfg.Verifier,
				MemoryStore:     cfg.MemoryStore,
				EpisodeID:       "opt-" + candID,
				Family:          prop.Family,
				CacheFile:       cacheFile,
				OutputDir:       filepath.Join(outDir, "screen-"+candID),
				SkipT0:          cfg.SkipT0,
				TimingMode:      cfg.TimingMode,
				FlushBytes:      cfg.FlushBytes,
				PairedProcs:     cfg.PairedProcs,
				PairedSamples:   cfg.PairedSamples,
				Monitor:         cfg.Monitor,
				EarlyStopLambda: &lam,
			})
			wall := time.Since(t0).Seconds()
			if serr != nil {
				diagTrace = serr.Error()
				continue
			}

			gainPct, verdict := meanVerdictGain(srep.Verdicts)
			if len(srep.Verdicts) == 0 {
				if srep.ErrorStage == "compile" {
					verdict = "COMPILE_ERROR"
				} else if srep.ErrorStage == "sanitizer" {
					verdict = "SANITIZER_ERROR"
				} else if srep.ErrorStage == "check" {
					verdict = "INCORRECT"
				} else {
					verdict = "REJECTED_" + srep.StageReached
				}
			}

			valid := srep.Passed
			speedupRatio := 1.0
			if valid && gainPct < 100.0 {
				speedupRatio = 100.0 / (100.0 - gainPct)
			}
			arch.Record(Candidate{
				ID:         candID,
				ParentID:   parent.ID,
				Family:     prop.Family,
				SourcePath: candPath,
				Verdict:    verdict,
				SpeedupPct: gainPct,
				FeatureX:   prop.FeatureX,
				FeatureY:   prop.FeatureY,
				Island:     iter % maxInt(1, arch.NumIslands),
				Valid:      valid,
			}, prop.CandidateSource)

			points = append(points, CostPoint{
				ID:           candID,
				Speedup:      speedupRatio,
				TotalCostUSD: prop.CostUSD + wall*cfg.GPUCostPerSecUSD,
				GPUSec:       wall,
				WallSec:      wall,
				InputTokens:  prop.InputTokens,
				OutputTokens: prop.OutputTokens,
				Valid:        valid,
			})

			// Bounded Reflector: retry only on repairable compile/sanitizer/check failures.
			if srep.ErrorStage == "compile" || srep.ErrorStage == "sanitizer" || srep.ErrorStage == "check" {
				diagTrace = srep.DiagnosticTrace
				if diagTrace == "" {
					diagTrace = srep.Reason
				}
				continue
			}
			break
		}
		sum.IterationsRun++
	}

	sum.Best = arch.Best()
	sum.GridOccupied = arch.GridSize()
	sum.Candidates = arch.All
	sum.Pareto = ComputePareto(points)

	if cfg.TuneSpace != nil && sum.Best != nil && sum.Best.ID != "root" {
		if tr, terr := RunAutotune(TuneConfig{
			TemplatePath: sum.Best.SourcePath,
			ControlPath:  cfg.ControlPath,
			Cases:        cfg.Cases,
			Space:        *cfg.TuneSpace,
			Adapter:      cfg.Adapter,
			Verifier:     cfg.Verifier,
			MemoryStore:  cfg.MemoryStore,
			CacheFile:    cacheFile,
			OutputDir:    filepath.Join(outDir, "autotune"),
			SkipT0:       cfg.SkipT0,
			TimingMode:   cfg.TimingMode,
			FlushBytes:   cfg.FlushBytes,
			PairedProcs:  cfg.PairedProcs,
			PairedSample: cfg.PairedSamples,
			Monitor:      cfg.Monitor,
		}); terr == nil {
			sum.TuneReport = &tr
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
