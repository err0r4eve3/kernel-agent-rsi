package funnel

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// BalancedOrder generates an ABBA/BAAB schedule for `procs` pairs (0=control, 1=candidate).
func BalancedOrder(procs int) []int {
	if procs < 2 {
		procs = 2
	}
	pat := []int{0, 1, 1, 0, 1, 0, 0, 1}
	out := make([]int, 0, 2*procs)
	for len(out) < 2*procs {
		out = append(out, pat...)
	}
	return out[:2*procs]
}

// BaselineEntry caches a T1 fast-screen control measurement ONLY (never used for T2).
type BaselineEntry struct {
	MedianUs        float64 `json:"median_us"`
	NativeSignature *string `json:"native_signature,omitempty"`
	Correct         bool    `json:"correct"`
	Timestamp       string  `json:"timestamp"`
}

// BaselineCache persists T1 baseline timings keyed by source, case, protocol, and env fingerprint.
type BaselineCache struct {
	path    string
	Entries map[string]BaselineEntry `json:"entries"`
}

func LoadBaselineCache(path string) (*BaselineCache, error) {
	c := &BaselineCache{
		path:    path,
		Entries: make(map[string]BaselineEntry),
	}
	if path == "" {
		return c, nil
	}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &c.Entries)
	}
	return c, nil
}

func (c *BaselineCache) Save() error {
	if c.path == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(c.path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(c.Entries, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(c.path, append(b, '\n'), 0o644)
}

func CacheKey(sourceSHA string, caseID int, mode string, seed int, timingMode string, flushBytes int64, envFP string) string {
	raw := fmt.Sprintf("%s|%d|%s|%d|%s|%d|%s", sourceSHA, caseID, mode, seed, timingMode, flushBytes, envFP)
	sum := sha256.Sum256([]byte(raw))
	return hex.EncodeToString(sum[:])
}

// CasePhysicsSpec supplies optional theoretical hardware/workload bounds per case
// so T2 verdicts are automatically cross-checked against ByteFloor and Roofline.
type CasePhysicsSpec struct {
	Flops         float64 `json:"flops,omitempty"`
	Bytes         float64 `json:"bytes,omitempty"`
	PeakGflops    float64 `json:"peak_gflops,omitempty"`
	BandwidthGbps float64 `json:"bandwidth_gbps,omitempty"`
	LaunchUs      float64 `json:"launch_us,omitempty"`
	Tolerance     float64 `json:"tolerance,omitempty"`
}

// UQState persists online CRC calibration history and BettingEProcessMonitor losses
// across screens, resetting the sliding window whenever drift alarms fire.
type UQState struct {
	Alpha       float64     `json:"alpha"`
	Delta       float64     `json:"delta"`
	CRCLosses   [][]float64 `json:"crc_losses,omitempty"`
	AuditLosses []float64   `json:"audit_losses,omitempty"`
	ResetCount  int         `json:"reset_count,omitempty"`
	LastK       int         `json:"last_k,omitempty"`
}

func loadUQState(path string) UQState {
	st := UQState{Alpha: 0.10, Delta: 0.05}
	if path == "" {
		return st
	}
	if b, err := os.ReadFile(path); err == nil {
		_ = json.Unmarshal(b, &st)
	}
	if st.Alpha <= 0 {
		st.Alpha = 0.10
	}
	if st.Delta <= 0 {
		st.Delta = 0.05
	}
	return st
}

func saveUQState(path string, st UQState) {
	if path == "" {
		return
	}
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	if b, err := json.MarshalIndent(st, "", "  "); err == nil {
		_ = os.WriteFile(path, append(b, '\n'), 0o644)
	}
}

type ScreenConfig struct {
	ControlPath      string
	CandidatePath    string
	Cases            []int
	Adapter          *adapter.Runner
	T1Resident       *adapter.ResidentWorker // optional persistent T1 worker; T2 ALWAYS uses Adapter
	Verifier         *verify.Client
	MemoryStore      *memory.Store
	EpisodeID        string
	Family           string
	OracleVersion    string
	Policy           *verify.PreflightPolicy
	SkipT0           bool
	CompileOnly      bool
	T1Only           bool
	CacheFile        string
	UQStateFile      string
	CaseSpecs        map[int]CasePhysicsSpec
	ArchSpec         *verify.ArchSpec
	EnvFingerprint   string
	OutputDir        string
	// SharedCacheRoot reuses compile artifacts, references, and check stamps across screens
	// (isolated by source SHA, case, mode, seed, and harness SHA under flock).
	SharedCacheRoot string
	Mode            string
	Seed             int
	TimingMode       string
	FlushBytes       int64
	Monitor          string
	DeviceIndex      int
	ScreenSamples    int
	PairedProcs      int
	PairedSamples    int
	EarlyStopLambda  *float64
	EarlyStopKMin    int
	EarlyStopDelta   float64
	AuditAllRejected bool
	AuditLosses      []float64
	DriftAlpha       float64
	DriftDelta       float64
	VerdictOpts      verify.VerdictOptions
	// CaseWeights weights each case's latency in the objective (default 1 = total time).
	CaseWeights map[int]float64
	// DisableIdenticalBinaryShortCircuit keeps timing candidates whose native binary
	// equals the control's (for adapters whose signature does not cover the whole binary).
	DisableIdenticalBinaryShortCircuit bool
	// OracleConfig overrides the harness-provided tolerance for oracle samples.
	OracleConfig map[string]any
	// T1PruneMaxRegressionPct prunes candidates at T1 when weighted T1 gain % is below this
	// negative threshold (e.g. -2.0). Zero disables regression pruning (legacy behavior).
	T1PruneMaxRegressionPct float64
	// T1PruneAuditRate is the deterministic fraction [0,1] of T1-pruned candidates still
	// promoted to T2 as CRC/BettingEProcess audit checks.
	T1PruneAuditRate float64
	// AdaptiveT2 escalates small (<2%) T1 gains to >=8 T2 pairs and starts huge (>=20%)
	// gains with 3 pairs (topping up automatically if INCONCLUSIVE/NOISY).
	AdaptiveT2 bool
}

// verdictSeverity orders verdicts from best to worst for aggregation across cases.
var verdictSeverity = map[string]int{
	"GAIN":              0,
	"CONTROL_ONLY":      1,
	"INCONCLUSIVE":      2,
	"NOISY":             3,
	"REGRESSION":        4,
	"CHECK_MEASUREMENT": 5,
	"INCORRECT":         6,
}

// Aggregate summarizes per-case verdicts into the selection objective.
type Aggregate struct {
	TotalControlUs   float64 `json:"total_control_us"`
	TotalCandidateUs float64 `json:"total_candidate_us"`
	// GainPct is the weighted total-time reduction: 100*(1 - sum w*cand / sum w*ctrl).
	GainPct       float64 `json:"gain_pct"`
	WorstVerdict  string  `json:"worst_verdict"`
	HasGain       bool    `json:"has_gain"`
	HasRegression bool    `json:"has_regression"`
	HasBad        bool    `json:"has_bad"`
	CasesTimed    int     `json:"cases_timed"`
}

// Pass is the promotion rule: at least one significant GAIN, no case REGRESSION, no
// INCORRECT/CHECK_MEASUREMENT, and a positive weighted total-time reduction.
func (a Aggregate) Pass() bool {
	return a.HasGain && !a.HasRegression && !a.HasBad && a.GainPct > 0
}

func caseIDOf(v any) (int, bool) {
	switch cv := v.(type) {
	case float64:
		return int(cv), true
	case int:
		return cv, true
	case json.Number:
		n, err := cv.Int64()
		return int(n), err == nil
	default:
		id, err := strconv.Atoi(fmt.Sprintf("%v", cv))
		return id, err == nil
	}
}

// AggregateVerdicts computes the weighted total-time objective and the worst verdict.
func AggregateVerdicts(verdicts []verify.VerdictResult, weights map[int]float64) Aggregate {
	agg := Aggregate{WorstVerdict: "UNKNOWN"}
	worstSev := -1
	var wCtrl, wCand float64
	for _, v := range verdicts {
		if sev, ok := verdictSeverity[v.Verdict]; ok && sev > worstSev {
			worstSev = sev
			agg.WorstVerdict = v.Verdict
		}
		switch v.Verdict {
		case "GAIN":
			agg.HasGain = true
		case "REGRESSION":
			agg.HasRegression = true
		case "INCORRECT", "CHECK_MEASUREMENT":
			agg.HasBad = true
		}
		if v.ControlUs == nil || v.CandidateUs == nil || *v.ControlUs <= 0 || *v.CandidateUs <= 0 {
			continue
		}
		w := 1.0
		if cid, ok := caseIDOf(v.Case); ok && weights != nil {
			if cw, ok := weights[cid]; ok && cw > 0 {
				w = cw
			}
		}
		agg.TotalControlUs += *v.ControlUs
		agg.TotalCandidateUs += *v.CandidateUs
		wCtrl += w * *v.ControlUs
		wCand += w * *v.CandidateUs
		agg.CasesTimed++
	}
	if wCtrl > 0 {
		agg.GainPct = 100.0 * (1.0 - wCand/wCtrl)
	}
	return agg
}

type PromotionStats struct {
	Screened            int `json:"screened"`
	CacheHits           int `json:"cache_hits"`
	CacheMisses         int `json:"cache_misses"`
	T0Rejected          int `json:"t0_rejected"`
	T1Incorrect         int `json:"t1_incorrect"`
	T1EarlyStopped      int  `json:"t1_early_stopped"`
	T1MultiBatches      int  `json:"t1_multi_batches,omitempty"`
	T1RegressionPruned  int  `json:"t1_regression_pruned,omitempty"`
	T2Promoted          int  `json:"t2_promoted"`
	T2ProcsExecuted     int  `json:"t2_procs_executed,omitempty"`
	T2ProcsSaved        int  `json:"t2_procs_saved,omitempty"`
	T2AdaptiveEscalated bool `json:"t2_adaptive_escalated,omitempty"`
	AuditPromoted       int  `json:"audit_promoted"`
	AuditFalseNegatives int  `json:"audit_false_negatives"`
}

type CompileImpactRow struct {
	Case               int     `json:"case"`
	Status             string  `json:"status"` // CHANGED | UNCHANGED | MISSING_SIGNATURE | BUILD_OR_CHECK_FAILED
	ControlNativeSig   *string `json:"control_native_signature,omitempty"`
	CandidateNativeSig *string `json:"candidate_native_signature,omitempty"`
	ControlCorrect     bool    `json:"control_correct"`
	CandidateCorrect   bool    `json:"candidate_correct"`
}

type ScreenReport struct {
	StageReached        string                         `json:"stage_reached"` // T0 | COMPILE_ONLY | T1 | T2
	Passed              bool                           `json:"passed"`
	T0Lint              *verify.LintReport             `json:"t0_lint,omitempty"`
	CompileImpact       []CompileImpactRow             `json:"compile_impact,omitempty"`
	T1Summary           []T1CaseResult                 `json:"t1_summary,omitempty"`
	T1StoppedAt         *int                           `json:"t1_stopped_at,omitempty"`
	T2Rows              []map[string]any               `json:"t2_rows,omitempty"`
	Verdicts            []verify.VerdictResult         `json:"verdicts,omitempty"`
	VerdictMarkdownPath string                         `json:"verdict_markdown_path,omitempty"`
	ByteFloorReports    map[int]verify.ByteFloorResult `json:"byte_floor_reports,omitempty"`
	RooflineReports     map[int]verify.RooflineResult  `json:"roofline_reports,omitempty"`
	PtxasReport         *verify.PtxasReport            `json:"ptxas_report,omitempty"`
	CompilerDiag        *verify.CompilerDiagReport     `json:"compiler_diag,omitempty"`
	ResourceDiff        *verify.ResourceDiffReport     `json:"resource_diff,omitempty"`
	NumericalDiag       *verify.NumericalDiagReport    `json:"numerical_diag,omitempty"`
	DiagnosticTrace     string                         `json:"diagnostic_trace,omitempty"`
	ErrorStage          string                         `json:"error_stage,omitempty"`
	UQResetTriggered    bool                           `json:"uq_reset_triggered,omitempty"`
	PromotionStats      PromotionStats                 `json:"promotion_stats"`
	AdapterCalls        int                            `json:"adapter_calls"`
	DriftAlarmed        bool                           `json:"drift_alarmed,omitempty"`
	EpisodeRecorded     string                         `json:"episode_recorded,omitempty"`
	Reason              string                         `json:"reason,omitempty"`
	Aggregate           *Aggregate                     `json:"aggregate,omitempty"`
	OracleAudits        map[int]OracleAuditResult      `json:"oracle_audits,omitempty"`
}

type T1CaseResult struct {
	Case         int     `json:"case"`
	ControlUs    float64 `json:"control_us"`
	CandidateUs  float64 `json:"candidate_us"`
	ControlCache bool    `json:"control_cache_hit"`
	Correct      bool    `json:"correct"`
	LogSpeedup   float64 `json:"log_speedup"`
}

// RunScreen executes the T0 -> T1 (cached + UQ early-stop) -> T2 (fresh ABBA/BAAB) funnel.
func RunScreen(cfg ScreenConfig) (ScreenReport, error) {
	if cfg.Mode == "" {
		cfg.Mode = "public"
	}
	if cfg.Seed == 0 {
		cfg.Seed = 20260101
	}
	if cfg.TimingMode == "" {
		cfg.TimingMode = "cold"
	}
	if cfg.FlushBytes <= 0 {
		cfg.FlushBytes = 256 << 20
	}
	if cfg.Monitor == "" {
		cfg.Monitor = "noop"
	}
	if cfg.ScreenSamples <= 0 {
		cfg.ScreenSamples = 4
	}
	if cfg.PairedProcs < 2 {
		cfg.PairedProcs = 4
	}
	if cfg.PairedSamples <= 0 {
		cfg.PairedSamples = 10
	}
	if cfg.EarlyStopKMin < 2 {
		cfg.EarlyStopKMin = 3
	}
	if cfg.EarlyStopDelta <= 0 {
		cfg.EarlyStopDelta = 0.05
	}
	if cfg.OutputDir == "" {
		dir, err := os.MkdirTemp("", "karsi-screen-*")
		if err != nil {
			return ScreenReport{}, err
		}
		cfg.OutputDir = dir
	}
	cacheRoot := cfg.SharedCacheRoot
	if cacheRoot == "" {
		cacheRoot = filepath.Join(cfg.OutputDir, "caches")
	}
	if err := os.MkdirAll(cacheRoot, 0o755); err != nil {
		return ScreenReport{}, err
	}

	rep := ScreenReport{
		PromotionStats: PromotionStats{Screened: 1},
	}

	ctrlBytes, err := os.ReadFile(cfg.ControlPath)
	if err != nil {
		return rep, err
	}
	candBytes, err := os.ReadFile(cfg.CandidatePath)
	if err != nil {
		return rep, err
	}

	// --- T0: Rust static preflight ---
	if !cfg.SkipT0 {
		lintRep, err := cfg.Verifier.LintKernel(string(candBytes), cfg.Policy)
		if err != nil {
			return rep, err
		}
		rep.T0Lint = &lintRep
		if !lintRep.Passed {
			rep.StageReached = "T0"
			rep.PromotionStats.T0Rejected = 1
			rep.Reason = fmt.Sprintf("T0 preflight rejected candidate (%d error(s))", lintRep.ErrorCount)
			recordEpisodeIfEnabled(&cfg, &rep, string(ctrlBytes), string(candBytes), nil)
			return rep, nil
		}
	}

	// --- Optional cheap compile-only impact-radius screen (zero GPU timing) ---
	if cfg.CompileOnly {
		sources := [2]string{cfg.ControlPath, cfg.CandidatePath}
		mdLines := []string{
			"# COMPILE_IMPACT",
			"",
			"| Case | Status | Control Correct | Candidate Correct | Control Sig | Candidate Sig |",
			"|---:|---|---|---|---|---|",
		}
		allOK := true
		for _, caseID := range cfg.Cases {
			var pre [2]adapter.MeasureResult
			for side := 0; side < 2; side++ {
				rep.AdapterCalls++
				r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
					SourcePath: sources[side],
					Case:       caseID,
					Mode:       cfg.Mode,
					Seed:       cfg.Seed + caseID,
					CacheRoot:  cacheRoot,
				})
				if err != nil {
					return rep, err
				}
				pre[side] = r
			}
			status := "CHANGED"
			switch {
			case !pre[0].Correct || !pre[1].Correct:
				status = "BUILD_OR_CHECK_FAILED"
				allOK = false
			case pre[0].NativeSignature == nil || *pre[0].NativeSignature == "" || pre[1].NativeSignature == nil || *pre[1].NativeSignature == "":
				status = "MISSING_SIGNATURE"
				allOK = false
			case *pre[0].NativeSignature == *pre[1].NativeSignature:
				status = "UNCHANGED"
			}
			rep.CompileImpact = append(rep.CompileImpact, CompileImpactRow{
				Case:               caseID,
				Status:             status,
				ControlNativeSig:   pre[0].NativeSignature,
				CandidateNativeSig: pre[1].NativeSignature,
				ControlCorrect:     pre[0].Correct,
				CandidateCorrect:   pre[1].Correct,
			})
			shortSig := func(p *string) string {
				if p == nil || *p == "" {
					return "MISSING"
				}
				if len(*p) > 12 {
					return (*p)[:12]
				}
				return *p
			}
			mdLines = append(mdLines, fmt.Sprintf("| %d | `%s` | %t | %t | `%s` | `%s` |",
				caseID, status, pre[0].Correct, pre[1].Correct, shortSig(pre[0].NativeSignature), shortSig(pre[1].NativeSignature)))
		}
		impactJSON, _ := json.MarshalIndent(rep.CompileImpact, "", "  ")
		_ = os.WriteFile(filepath.Join(cfg.OutputDir, "compile_impact.json"), append(impactJSON, '\n'), 0o644)
		mdPath := filepath.Join(cfg.OutputDir, "COMPILE_IMPACT.md")
		_ = os.WriteFile(mdPath, []byte(strings.Join(mdLines, "\n")+"\n"), 0o644)
		rep.StageReached = "COMPILE_ONLY"
		rep.Passed = allOK
		rep.VerdictMarkdownPath = mdPath
		recordEpisodeIfEnabled(&cfg, &rep, string(ctrlBytes), string(candBytes), nil)
		return rep, nil
	}

	// --- Load T1 BaselineCache early so preflight & T1 batching can skip cached controls ---
	cache, err := LoadBaselineCache(cfg.CacheFile)
	if err != nil {
		return rep, err
	}
	ctrlSHA, err := adapter.SHA256File(cfg.ControlPath)
	if err != nil {
		return rep, err
	}
	envFP := cfg.EnvFingerprint
	if envFP == "" {
		envFP = cfg.Monitor + ":" + strconv.Itoa(cfg.DeviceIndex)
	}

	// --- Identical-binary short-circuit (zero GPU timing) ---
	// A candidate whose native binary equals the control's cannot change latency; timing it
	// only produces noise and a CHECK_MEASUREMENT verdict 2*paired_procs processes later.
	if !cfg.DisableIdenticalBinaryShortCircuit && cfg.T1Resident == nil {
		ds, _ := adapter.SHA256File(cfg.CandidatePath)
		if ctrlSHA != "" && ctrlSHA != ds {
			allSame := len(cfg.Cases) > 0
			var sig string
			if cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1 {
				var uncachedCtrl []int
				ctrlSigs := make(map[int]*string, len(cfg.Cases))
				for _, cid := range cfg.Cases {
					key := CacheKey(ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, envFP)
					if ent, ok := cache.Entries[key]; ok && ent.NativeSignature != nil && *ent.NativeSignature != "" {
						s := *ent.NativeSignature
						ctrlSigs[cid] = &s
					} else {
						uncachedCtrl = append(uncachedCtrl, cid)
					}
				}
				if len(uncachedCtrl) > 0 {
					rep.AdapterCalls++
					rep.PromotionStats.T1MultiBatches++
					cRes, cerr := cfg.Adapter.PreflightMulti(adapter.MultiMeasureRequest{
						SourcePath: cfg.ControlPath,
						Cases:      uncachedCtrl,
						Mode:       cfg.Mode,
						Seed:       cfg.Seed,
						CacheRoot:  cacheRoot,
					})
					if cerr != nil {
						return rep, cerr
					}
					for cid, r := range cRes {
						ctrlSigs[cid] = r.NativeSignature
					}
				}
				rep.AdapterCalls++
				rep.PromotionStats.T1MultiBatches++
				dRes, derr := cfg.Adapter.PreflightMulti(adapter.MultiMeasureRequest{
					SourcePath: cfg.CandidatePath,
					Cases:      cfg.Cases,
					Mode:       cfg.Mode,
					Seed:       cfg.Seed,
					CacheRoot:  cacheRoot,
				})
				if derr != nil {
					return rep, derr
				}
				for _, cid := range cfg.Cases {
					a := ctrlSigs[cid]
					b := dRes[cid].NativeSignature
					if a == nil || b == nil || *a == "" || *a != *b {
						allSame = false
						break
					}
					sig = *a
				}
			} else {
				for _, caseID := range cfg.Cases {
					var a, b *string
					key := CacheKey(ctrlSHA, caseID, cfg.Mode, cfg.Seed+caseID, cfg.TimingMode, cfg.FlushBytes, envFP)
					if ent, ok := cache.Entries[key]; ok && ent.NativeSignature != nil && *ent.NativeSignature != "" {
						s := *ent.NativeSignature
						a = &s
					} else {
						rep.AdapterCalls++
						r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
							SourcePath: cfg.ControlPath,
							Case:       caseID,
							Mode:       cfg.Mode,
							Seed:       cfg.Seed + caseID,
							CacheRoot:  cacheRoot,
						})
						if err != nil {
							return rep, err
						}
						a = r.NativeSignature
					}
					rep.AdapterCalls++
					r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
						SourcePath: cfg.CandidatePath,
						Case:       caseID,
						Mode:       cfg.Mode,
						Seed:       cfg.Seed + caseID,
						CacheRoot:  cacheRoot,
					})
					if err != nil {
						return rep, err
					}
					b = r.NativeSignature
					if a == nil || b == nil || *a == "" || *a != *b {
						allSame = false
						break
					}
					sig = *a
				}
			}
			if allSame {
				if len(sig) > 12 {
					sig = sig[:12]
				}
				rep.StageReached = "PREFLIGHT"
				rep.ErrorStage = "identical_binary"
				rep.Reason = fmt.Sprintf("candidate source differs but compiles to the same native binary as control (sig %s) on all %d case(s); timing skipped", sig, len(cfg.Cases))
				rep.DiagnosticTrace = "identical native binary: the edit did not change generated code (comment, dead code, or a no-op parameter). Change the kernel's actual instructions."
				recordEpisodeIfEnabled(&cfg, &rep, string(ctrlBytes), string(candBytes), nil)
				return rep, nil
			}
		}
	}

	// --- T1: Fast screening with baseline memoization + multi-case batching + UQ ShapeEarlyStopper ---

	measureT1 := func(req adapter.MeasureRequest) (adapter.MeasureResult, error) {
		if cfg.T1Resident != nil {
			if r, rerr := cfg.T1Resident.Measure(req); rerr == nil {
				return r, nil
			}
			// Graceful fallback to isolated Runner if resident worker crashes.
		}
		return cfg.Adapter.Measure(req)
	}

	t1Rejected := false
	t1RejectReason := ""
	var pairs [][2]*float64
	ctrlCompileLog := ""
	allSameNativeSig := !cfg.DisableIdenticalBinaryShortCircuit && cfg.T1Resident != nil && len(cfg.Cases) > 0
	var lastIdenticalSig string

	// Build case chunks for T1 multi-case batching when supported by the adapter.
	useT1Multi := len(cfg.Cases) > 1 && (cfg.Adapter.SupportsMultiCase || cfg.T1Resident != nil)
	chunkSize := len(cfg.Cases)
	if useT1Multi && cfg.EarlyStopLambda != nil && len(cfg.Cases) > 8 {
		chunkSize = cfg.EarlyStopKMin
		if chunkSize < 4 {
			chunkSize = 4
		}
	}
	if chunkSize <= 0 {
		chunkSize = 1
	}

	for startIdx := 0; startIdx < len(cfg.Cases) && !t1Rejected; startIdx += chunkSize {
		endIdx := startIdx + chunkSize
		if endIdx > len(cfg.Cases) {
			endIdx = len(cfg.Cases)
		}
		chunk := cfg.Cases[startIdx:endIdx]

		var ctrlBatch map[int]adapter.MeasureResult
		var candBatch map[int]adapter.MeasureResult

		if useT1Multi && len(chunk) > 1 {
			var uncachedCtrl []int
			for _, cid := range chunk {
				key := CacheKey(ctrlSHA, cid, cfg.Mode, cfg.Seed+cid, cfg.TimingMode, cfg.FlushBytes, envFP)
				if _, ok := cache.Entries[key]; !ok {
					uncachedCtrl = append(uncachedCtrl, cid)
				}
			}
			if len(uncachedCtrl) > 0 {
				if cfg.T1Resident != nil {
					if mres, merr := cfg.T1Resident.MeasureMulti(adapter.MultiMeasureRequest{
						SourcePath:  cfg.ControlPath,
						Cases:       uncachedCtrl,
						Mode:        cfg.Mode,
						Seed:        cfg.Seed,
						Samples:     cfg.ScreenSamples,
						TimingMode:  cfg.TimingMode,
						FlushBytes:  cfg.FlushBytes,
						Monitor:     cfg.Monitor,
						DeviceIndex: cfg.DeviceIndex,
						CacheRoot:   cacheRoot,
					}); merr == nil {
						ctrlBatch = mres
						rep.AdapterCalls++
						rep.PromotionStats.T1MultiBatches++
					}
				} else if cfg.Adapter.SupportsMultiCase {
					mres, merr := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
						SourcePath:  cfg.ControlPath,
						Cases:       uncachedCtrl,
						Mode:        cfg.Mode,
						Seed:        cfg.Seed,
						Samples:     cfg.ScreenSamples,
						TimingMode:  cfg.TimingMode,
						FlushBytes:  cfg.FlushBytes,
						Monitor:     cfg.Monitor,
						DeviceIndex: cfg.DeviceIndex,
						CacheRoot:   cacheRoot,
					})
					if merr != nil {
						return rep, merr
					}
					ctrlBatch = mres
					rep.AdapterCalls++
					rep.PromotionStats.T1MultiBatches++
				}
			}
			// Only run candidate batch if control cases succeeded or were cached.
			if cfg.T1Resident != nil {
				if mres, merr := cfg.T1Resident.MeasureMulti(adapter.MultiMeasureRequest{
					SourcePath:  cfg.CandidatePath,
					Cases:       chunk,
					Mode:        cfg.Mode,
					Seed:        cfg.Seed,
					Samples:     cfg.ScreenSamples,
					TimingMode:  cfg.TimingMode,
					FlushBytes:  cfg.FlushBytes,
					Monitor:     cfg.Monitor,
					DeviceIndex: cfg.DeviceIndex,
					CacheRoot:   cacheRoot,
				}); merr == nil {
					candBatch = mres
					rep.AdapterCalls++
					rep.PromotionStats.T1MultiBatches++
				}
			} else if cfg.Adapter.SupportsMultiCase {
				mres, merr := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
					SourcePath:  cfg.CandidatePath,
					Cases:       chunk,
					Mode:        cfg.Mode,
					Seed:        cfg.Seed,
					Samples:     cfg.ScreenSamples,
					TimingMode:  cfg.TimingMode,
					FlushBytes:  cfg.FlushBytes,
					Monitor:     cfg.Monitor,
					DeviceIndex: cfg.DeviceIndex,
					CacheRoot:   cacheRoot,
				})
				if merr != nil {
					return rep, merr
				}
				candBatch = mres
				rep.AdapterCalls++
				rep.PromotionStats.T1MultiBatches++
			}
		}

		for _, caseID := range chunk {
			key := CacheKey(ctrlSHA, caseID, cfg.Mode, cfg.Seed+caseID, cfg.TimingMode, cfg.FlushBytes, envFP)
			var ctrlUs float64
			var ctrlNativeSig *string
			hit := false
			if ent, ok := cache.Entries[key]; ok {
				ctrlUs = ent.MedianUs
				ctrlNativeSig = ent.NativeSignature
				hit = true
				rep.PromotionStats.CacheHits++
			} else {
				rep.PromotionStats.CacheMisses++
				var res adapter.MeasureResult
				if br, ok := ctrlBatch[caseID]; ok {
					res = br
				} else {
					rep.AdapterCalls++
					var rerr error
					res, rerr = measureT1(adapter.MeasureRequest{
						SourcePath:  cfg.ControlPath,
						Case:        caseID,
						Mode:        cfg.Mode,
						Seed:        cfg.Seed + caseID,
						Samples:     cfg.ScreenSamples,
						TimingMode:  cfg.TimingMode,
						FlushBytes:  cfg.FlushBytes,
						Monitor:     cfg.Monitor,
						DeviceIndex: cfg.DeviceIndex,
						CacheRoot:   cacheRoot,
					})
					if rerr != nil {
						return rep, rerr
					}
				}
				if res.PtxasRaw != "" {
					ctrlCompileLog = res.PtxasRaw
				} else if res.CompileStderr != "" {
					ctrlCompileLog = res.CompileStderr
				}
				if res.CompileOK != nil && !*res.CompileOK {
					rep.StageReached = "T1"
					rep.ErrorStage = "compile"
					rep.DiagnosticTrace = res.CompileStderr
					rep.Reason = fmt.Sprintf("T1 control compile failed on case=%d", caseID)
					if res.PtxasRaw != "" {
						if pr, perr := cfg.Verifier.ParsePtxas(res.PtxasRaw); perr == nil {
							rep.PtxasReport = &pr
						}
					}
					recordEpisodeIfEnabled(&cfg, &rep, string(ctrlBytes), string(candBytes), nil)
					return rep, nil
				}
				if res.MedianUs == nil || *res.MedianUs <= 0 {
					return rep, fmt.Errorf("T1 control returned invalid median_us for case=%d", caseID)
				}
				ctrlUs = *res.MedianUs
				ctrlNativeSig = res.NativeSignature
				cache.Entries[key] = BaselineEntry{
					MedianUs:        ctrlUs,
					NativeSignature: res.NativeSignature,
					Correct:         res.Correct,
					Timestamp:       time.Now().UTC().Format(time.RFC3339),
				}
			}

			var candRes adapter.MeasureResult
			if br, ok := candBatch[caseID]; ok {
				candRes = br
			} else {
				rep.AdapterCalls++
				var rerr error
				candRes, rerr = measureT1(adapter.MeasureRequest{
					SourcePath:  cfg.CandidatePath,
					Case:        caseID,
					Mode:        cfg.Mode,
					Seed:        cfg.Seed + caseID,
					Samples:     cfg.ScreenSamples,
					TimingMode:  cfg.TimingMode,
					FlushBytes:  cfg.FlushBytes,
					Monitor:     cfg.Monitor,
					DeviceIndex: cfg.DeviceIndex,
					CacheRoot:   cacheRoot,
				})
				if rerr != nil {
					return rep, rerr
				}
			}
			if candRes.PtxasRaw != "" {
				if pr, perr := cfg.Verifier.ParsePtxas(candRes.PtxasRaw); perr == nil {
					rep.PtxasReport = &pr
				}
			}
			candCompileLog := candRes.PtxasRaw
			if candCompileLog == "" {
				candCompileLog = candRes.CompileStderr
			}
			if candCompileLog != "" {
				if cd, derr := cfg.Verifier.ParseCompilerDiag(candCompileLog, 8); derr == nil {
					rep.CompilerDiag = &cd
				}
				if ctrlCompileLog != "" {
					if rd, rerr := cfg.Verifier.DiffCompilerResources(ctrlCompileLog, candCompileLog, cfg.ArchSpec, nil, nil); rerr == nil {
						rep.ResourceDiff = &rd
					}
				}
			}
			if candRes.CompileOK != nil && !*candRes.CompileOK {
				t1Rejected = true
				rep.ErrorStage = "compile"
				rep.DiagnosticTrace = candRes.CompileStderr
				rep.PromotionStats.T1Incorrect = 1
				t1RejectReason = fmt.Sprintf("T1 compile failed on case=%d", caseID)
				break
			}
			if candRes.SanitizerPassed != nil && !*candRes.SanitizerPassed {
				t1Rejected = true
				rep.ErrorStage = "sanitizer"
				rep.DiagnosticTrace = candRes.SanitizerStderr
				rep.PromotionStats.T1Incorrect = 1
				t1RejectReason = fmt.Sprintf("T1 sanitizer failed on case=%d", caseID)
				break
			}
			if !candRes.Correct {
				t1Rejected = true
				rep.ErrorStage = "check"
				rep.DiagnosticTrace = candRes.CheckStderr
				if candRes.CheckStderr != "" {
					var warpPtr *uint64
					if cfg.ArchSpec != nil && cfg.ArchSpec.WarpSize != nil && *cfg.ArchSpec.WarpSize > 0 {
						w := *cfg.ArchSpec.WarpSize
						warpPtr = &w
					}
					if nd, nerr := cfg.Verifier.DiagnoseNumerical(verify.NumericalDiagRequest{
						CheckStderr:    candRes.CheckStderr,
						TargetWarpSize: warpPtr,
					}); nerr == nil {
						rep.NumericalDiag = &nd
					}
				}
				rep.PromotionStats.T1Incorrect = 1
				t1RejectReason = fmt.Sprintf("T1 correctness failed on case=%d", caseID)
				break
			}
			if candRes.OracleOutPath != "" && cfg.Verifier != nil {
				oa, oerr := AuditOracleSample(cfg.Verifier, candRes.OracleOutPath, cfg.OracleConfig)
				if oerr != nil {
					oa = OracleAuditResult{Reasons: []string{"oracle sample unreadable: " + oerr.Error()}}
				}
				if rep.OracleAudits == nil {
					rep.OracleAudits = map[int]OracleAuditResult{}
				}
				rep.OracleAudits[caseID] = oa
				if !oa.Passed {
					t1Rejected = true
					rep.ErrorStage = "oracle"
					rep.DiagnosticTrace = joinReasons(oa.Reasons)
					rep.PromotionStats.T1Incorrect = 1
					t1RejectReason = fmt.Sprintf("T1 framework oracle rejected case=%d: %s", caseID, joinReasons(oa.Reasons))
					break
				}
			}
			if candRes.MedianUs == nil || *candRes.MedianUs <= 0 {
				return rep, fmt.Errorf("T1 candidate returned invalid median_us for case=%d", caseID)
			}
			candUs := *candRes.MedianUs
			if allSameNativeSig {
				if candRes.SourceSHA256 == ctrlSHA || ctrlNativeSig == nil || candRes.NativeSignature == nil || *ctrlNativeSig == "" || *ctrlNativeSig != *candRes.NativeSignature {
					allSameNativeSig = false
				} else {
					lastIdenticalSig = *ctrlNativeSig
				}
			}
			logSp := math.Log(ctrlUs / candUs)
			rep.T1Summary = append(rep.T1Summary, T1CaseResult{
				Case:         caseID,
				ControlUs:    ctrlUs,
				CandidateUs:  candUs,
				ControlCache: hit,
				Correct:      candRes.Correct,
				LogSpeedup:   logSp,
			})

			zero := 0.0
			pairs = append(pairs, [2]*float64{&logSp, &zero})
			if cfg.EarlyStopLambda != nil {
				es, err := cfg.Verifier.EarlyStop(cfg.EarlyStopLambda, cfg.EarlyStopKMin, cfg.EarlyStopDelta, "t", nil, pairs)
				if err != nil {
					return rep, err
				}
				if es.Stopped {
					t1Rejected = true
					rep.T1StoppedAt = es.StopAt
					rep.PromotionStats.T1EarlyStopped = 1
					t1RejectReason = fmt.Sprintf("T1 early-stopped at shape %d", *es.StopAt)
					break
				}
			}
		}
	}

	if err := cache.Save(); err != nil {
		return rep, err
	}

	if allSameNativeSig && !t1Rejected && len(rep.T1Summary) == len(cfg.Cases) {
		sig := lastIdenticalSig
		if len(sig) > 12 {
			sig = sig[:12]
		}
		rep.StageReached = "PREFLIGHT"
		rep.ErrorStage = "identical_binary"
		rep.Reason = fmt.Sprintf("candidate source differs but compiles to the same native binary as control (sig %s) on all %d case(s); T2 timing skipped", sig, len(cfg.Cases))
		rep.DiagnosticTrace = "identical native binary: the edit did not change generated code (comment, dead code, or a no-op parameter). Change the kernel's actual instructions."
		recordEpisodeIfEnabled(&cfg, &rep, string(ctrlBytes), string(candBytes), nil)
		return rep, nil
	}

	// --- Optional T1 regression pruning gate with deterministic UQ audit sampling ---
	prunedAuditSample := false
	if !t1Rejected && !cfg.T1Only && cfg.T1PruneMaxRegressionPct < 0 && len(rep.T1Summary) > 0 {
		t1Gain := weightedT1GainPct(rep.T1Summary, cfg.CaseWeights)
		if t1Gain < cfg.T1PruneMaxRegressionPct {
			t1Rejected = true
			rep.PromotionStats.T1RegressionPruned = 1
			t1RejectReason = fmt.Sprintf("T1 regression gate pruned (weighted T1 gain %.2f%% < %.2f%%)", t1Gain, cfg.T1PruneMaxRegressionPct)
			if cfg.T1PruneAuditRate > 0 && deterministicSample(candBytes, cfg.T1PruneAuditRate) {
				prunedAuditSample = true
			}
		}
	}

	if t1Rejected && !cfg.AuditAllRejected && !prunedAuditSample {
		rep.StageReached = "T1"
		rep.Reason = t1RejectReason
		if rep.PromotionStats.T1RegressionPruned > 0 {
			rep.PromotionStats.T2ProcsSaved += 2 * cfg.PairedProcs
		}
		recordEpisodeIfEnabled(&cfg, &rep, string(ctrlBytes), string(candBytes), nil)
		return rep, nil
	}
	if cfg.T1Only {
		rep.StageReached = "T1"
		rep.Passed = !t1Rejected
		return rep, nil
	}

	// --- T2: Fresh process-isolated ABBA/BAAB paired benchmark (NO cached baseline!) ---
	if t1Rejected {
		rep.PromotionStats.AuditPromoted = 1
	} else {
		rep.PromotionStats.T2Promoted = 1
	}
	effectiveProcs := cfg.PairedProcs
	fastPathHuge := false
	if cfg.AdaptiveT2 && !t1Rejected && len(rep.T1Summary) > 0 {
		t1Gain := weightedT1GainPct(rep.T1Summary, cfg.CaseWeights)
		if math.Abs(t1Gain) < 2.0 && effectiveProcs < 8 {
			effectiveProcs = 8
			rep.PromotionStats.T2AdaptiveEscalated = true
		} else if t1Gain >= 20.0 && effectiveProcs > 3 {
			rep.PromotionStats.T2ProcsSaved += 2 * (effectiveProcs - 3)
			effectiveProcs = 3
			fastPathHuge = true
		}
	}
	schedule := BalancedOrder(effectiveProcs)
	rep.PromotionStats.T2ProcsExecuted = len(schedule)
	sources := [2]string{cfg.ControlPath, cfg.CandidatePath}
	var rows []map[string]any

	if cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1 {
		var preMulti [2]map[int]adapter.MeasureResult
		for side := 0; side < 2; side++ {
			rep.AdapterCalls++
			mres, err := cfg.Adapter.PreflightMulti(adapter.MultiMeasureRequest{
				SourcePath: sources[side],
				Cases:      cfg.Cases,
				Mode:       cfg.Mode,
				Seed:       cfg.Seed,
				CacheRoot:  cacheRoot,
			})
			if err != nil {
				return rep, err
			}
			preMulti[side] = mres
		}
		runsMulti := make([][]map[int]adapter.MeasureResult, 2)
		for _, side := range schedule {
			rep.AdapterCalls++
			mres, err := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
				SourcePath:  sources[side],
				Cases:       cfg.Cases,
				Mode:        cfg.Mode,
				Seed:        cfg.Seed,
				Samples:     cfg.PairedSamples,
				TimingMode:  cfg.TimingMode,
				FlushBytes:  cfg.FlushBytes,
				Monitor:     cfg.Monitor,
				DeviceIndex: cfg.DeviceIndex,
				CacheRoot:   cacheRoot,
			})
			if err != nil {
				return rep, err
			}
			runsMulti[side] = append(runsMulti[side], mres)
		}
		for _, caseID := range cfg.Cases {
			pre0 := preMulti[0][caseID]
			pre1 := preMulti[1][caseID]
			nativeDrifted := false
			allCorrect := pre0.Correct && pre1.Correct
			var r0, r1 []adapter.MeasureResult
			for _, m := range runsMulti[0] {
				r := m[caseID]
				r0 = append(r0, r)
				if !r.Correct {
					allCorrect = false
				}
				if !strPtrEq(r.NativeSignature, pre0.NativeSignature) {
					nativeDrifted = true
				}
			}
			for _, m := range runsMulti[1] {
				r := m[caseID]
				r1 = append(r1, r)
				if !r.Correct {
					allCorrect = false
				}
				if !strPtrEq(r.NativeSignature, pre1.NativeSignature) {
					nativeDrifted = true
				}
			}
			pairsUs := make([][]float64, 0, cfg.PairedProcs)
			for i := 0; i < len(r0) && i < len(r1); i++ {
				if r0[i].MedianUs != nil && r1[i].MedianUs != nil {
					pairsUs = append(pairsUs, []float64{*r0[i].MedianUs, *r1[i].MedianUs})
				}
			}
			coldCtrl := make([]any, 0, len(r0))
			coldCand := make([]any, 0, len(r1))
			envCtrl := make([]any, 0, len(r0))
			envCand := make([]any, 0, len(r1))
			for _, r := range r0 {
				coldCtrl = append(coldCtrl, r.ColdProtocol)
				envCtrl = append(envCtrl, r.EnvironmentProtocol)
			}
			for _, r := range r1 {
				coldCand = append(coldCand, r.ColdProtocol)
				envCand = append(envCand, r.EnvironmentProtocol)
			}
			rows = append(rows, map[string]any{
				"case":                       caseID,
				"mode":                       cfg.Mode,
				"timing_mode":                cfg.TimingMode,
				"evidence_schema":            "kernel-agent-rsi-paired/v1",
				"control_source_sha256":      pre0.SourceSHA256,
				"candidate_source_sha256":    pre1.SourceSHA256,
				"control_cache_dir":          pre0.CacheDir,
				"candidate_cache_dir":        pre1.CacheDir,
				"control_native_signature":   pre0.NativeSignature,
				"candidate_native_signature": pre1.NativeSignature,
				"native_changed_between_preflight_and_timing": nativeDrifted,
				"native_preflight_passed":                     true,
				"correct":                                     allCorrect,
				"schedule":                                    schedule,
				"pairs_us":                                    pairsUs,
				"cold_protocols":                              map[string]any{"control": coldCtrl, "candidate": coldCand},
				"environment_protocols":                       map[string]any{"control": envCtrl, "candidate": envCand},
			})
		}
	} else {
		for _, caseID := range cfg.Cases {
			var pre [2]adapter.MeasureResult
			for side := 0; side < 2; side++ {
				rep.AdapterCalls++
				r, err := cfg.Adapter.Preflight(adapter.MeasureRequest{
					SourcePath: sources[side],
					Case:       caseID,
					Mode:       cfg.Mode,
					Seed:       cfg.Seed + caseID,
					CacheRoot:  cacheRoot,
				})
				if err != nil {
					return rep, err
				}
				pre[side] = r
			}

			var runs [2][]adapter.MeasureResult
			for _, side := range schedule {
				rep.AdapterCalls++
				r, err := cfg.Adapter.Measure(adapter.MeasureRequest{
					SourcePath:  sources[side],
					Case:        caseID,
					Mode:        cfg.Mode,
					Seed:        cfg.Seed + caseID,
					Samples:     cfg.PairedSamples,
					TimingMode:  cfg.TimingMode,
					FlushBytes:  cfg.FlushBytes,
					Monitor:     cfg.Monitor,
					DeviceIndex: cfg.DeviceIndex,
					CacheRoot:   cacheRoot,
				})
				if err != nil {
					return rep, err
				}
				runs[side] = append(runs[side], r)
			}

			nativeDrifted := false
			allCorrect := pre[0].Correct && pre[1].Correct
			for side := 0; side < 2; side++ {
				for _, r := range runs[side] {
					if !r.Correct {
						allCorrect = false
					}
					if !strPtrEq(r.NativeSignature, pre[side].NativeSignature) {
						nativeDrifted = true
					}
				}
			}

			pairsUs := make([][]float64, 0, cfg.PairedProcs)
			for i := 0; i < len(runs[0]) && i < len(runs[1]); i++ {
				if runs[0][i].MedianUs != nil && runs[1][i].MedianUs != nil {
					pairsUs = append(pairsUs, []float64{*runs[0][i].MedianUs, *runs[1][i].MedianUs})
				}
			}

			coldCtrl := make([]any, 0, len(runs[0]))
			coldCand := make([]any, 0, len(runs[1]))
			envCtrl := make([]any, 0, len(runs[0]))
			envCand := make([]any, 0, len(runs[1]))
			for _, r := range runs[0] {
				coldCtrl = append(coldCtrl, r.ColdProtocol)
				envCtrl = append(envCtrl, r.EnvironmentProtocol)
			}
			for _, r := range runs[1] {
				coldCand = append(coldCand, r.ColdProtocol)
				envCand = append(envCand, r.EnvironmentProtocol)
			}

			rows = append(rows, map[string]any{
				"case":                       caseID,
				"mode":                       cfg.Mode,
				"timing_mode":                cfg.TimingMode,
				"evidence_schema":            "kernel-agent-rsi-paired/v1",
				"control_source_sha256":      pre[0].SourceSHA256,
				"candidate_source_sha256":    pre[1].SourceSHA256,
				"control_cache_dir":          pre[0].CacheDir,
				"candidate_cache_dir":        pre[1].CacheDir,
				"control_native_signature":   pre[0].NativeSignature,
				"candidate_native_signature": pre[1].NativeSignature,
				"native_changed_between_preflight_and_timing": nativeDrifted,
				"native_preflight_passed":                     true,
				"correct":                                     allCorrect,
				"schedule":                                    schedule,
				"pairs_us":                                    pairsUs,
				"cold_protocols":                              map[string]any{"control": coldCtrl, "candidate": coldCand},
				"environment_protocols":                       map[string]any{"control": envCtrl, "candidate": envCand},
			})
		}
	}

	opts := cfg.VerdictOpts
	if opts.FloorPct <= 0 {
		opts.FloorPct = 0.5
	}
	if opts.MinPairs <= 0 {
		opts.MinPairs = 3
	}
	// Bonferroni across the cases of one candidate is on by default (review P1-statistics).
	// A negative value disables it explicitly.
	if opts.FWERComparisons == 0 && len(cfg.Cases) > 1 {
		opts.FWERComparisons = len(cfg.Cases)
	} else if opts.FWERComparisons < 0 {
		opts.FWERComparisons = 0
	}
	if cfg.TimingMode == "cold" && opts.ExpectedFlushBytes == nil {
		fb := cfg.FlushBytes
		opts.ExpectedFlushBytes = &fb
	}

	vres, err := cfg.Verifier.Verdict(rows, opts)
	if err != nil {
		return rep, err
	}
	rep.StageReached = "T2"
	rep.T2Rows = rows
	rep.Verdicts = vres.Verdicts

	hasGain := false
	hasBad := false
	agg := AggregateVerdicts(vres.Verdicts, cfg.CaseWeights)
	// Adaptive T2 top-up: if huge-gain fast path returned INCONCLUSIVE/NOISY, run extra pairs up to max(PairedProcs, 8).
	if fastPathHuge && (agg.WorstVerdict == "INCONCLUSIVE" || agg.WorstVerdict == "NOISY") {
		targetProcs := cfg.PairedProcs
		if targetProcs < 8 {
			targetProcs = 8
		}
		if targetProcs > effectiveProcs {
			extraProcs := targetProcs - effectiveProcs
			extraSched := BalancedOrder(extraProcs)
			rep.PromotionStats.T2ProcsSaved = 0
			rep.PromotionStats.T2ProcsExecuted += len(extraSched)
			rep.PromotionStats.T2AdaptiveEscalated = true
			if cfg.Adapter.SupportsMultiCase && len(cfg.Cases) > 1 {
				var extraMulti [2][]map[int]adapter.MeasureResult
				for _, side := range extraSched {
					rep.AdapterCalls++
					mres, merr := cfg.Adapter.MeasureMulti(adapter.MultiMeasureRequest{
						SourcePath:  sources[side],
						Cases:       cfg.Cases,
						Mode:        cfg.Mode,
						Seed:        cfg.Seed,
						Samples:     cfg.PairedSamples,
						TimingMode:  cfg.TimingMode,
						FlushBytes:  cfg.FlushBytes,
						Monitor:     cfg.Monitor,
						DeviceIndex: cfg.DeviceIndex,
						CacheRoot:   cacheRoot,
					})
					if merr != nil {
						return rep, merr
					}
					extraMulti[side] = append(extraMulti[side], mres)
				}
				for i, row := range rows {
					cid, _ := caseIDOf(row["case"])
					prevPairs, _ := row["pairs_us"].([][]float64)
					for j := 0; j < len(extraMulti[0]) && j < len(extraMulti[1]); j++ {
						r0, r1 := extraMulti[0][j][cid], extraMulti[1][j][cid]
						if r0.MedianUs != nil && r1.MedianUs != nil {
							prevPairs = append(prevPairs, []float64{*r0.MedianUs, *r1.MedianUs})
						}
					}
					rows[i]["pairs_us"] = prevPairs
					if prevSched, ok := row["schedule"].([]int); ok {
						rows[i]["schedule"] = append(prevSched, extraSched...)
					}
				}
			} else {
				for i, row := range rows {
					cid, _ := caseIDOf(row["case"])
					var extraRuns [2][]adapter.MeasureResult
					for _, side := range extraSched {
						rep.AdapterCalls++
						r, rerr := cfg.Adapter.Measure(adapter.MeasureRequest{
							SourcePath:  sources[side],
							Case:        cid,
							Mode:        cfg.Mode,
							Seed:        cfg.Seed + cid,
							Samples:     cfg.PairedSamples,
							TimingMode:  cfg.TimingMode,
							FlushBytes:  cfg.FlushBytes,
							Monitor:     cfg.Monitor,
							DeviceIndex: cfg.DeviceIndex,
							CacheRoot:   cacheRoot,
						})
						if rerr != nil {
							return rep, rerr
						}
						extraRuns[side] = append(extraRuns[side], r)
					}
					prevPairs, _ := row["pairs_us"].([][]float64)
					for j := 0; j < len(extraRuns[0]) && j < len(extraRuns[1]); j++ {
						if extraRuns[0][j].MedianUs != nil && extraRuns[1][j].MedianUs != nil {
							prevPairs = append(prevPairs, []float64{*extraRuns[0][j].MedianUs, *extraRuns[1][j].MedianUs})
						}
					}
					rows[i]["pairs_us"] = prevPairs
					if prevSched, ok := row["schedule"].([]int); ok {
						rows[i]["schedule"] = append(prevSched, extraSched...)
					}
				}
			}
			vres, err = cfg.Verifier.Verdict(rows, opts)
			if err != nil {
				return rep, err
			}
			rep.Verdicts = vres.Verdicts
			agg = AggregateVerdicts(vres.Verdicts, cfg.CaseWeights)
		}
	}
	rep.Aggregate = &agg
	hasGain = agg.HasGain
	hasBad = agg.HasBad || agg.HasRegression || agg.GainPct <= 0
	rep.Passed = agg.Pass()
	if !rep.Passed && agg.HasGain {
		switch {
		case agg.HasBad:
			rep.Reason = "GAIN on some case but another case is INCORRECT or CHECK_MEASUREMENT"
		case agg.HasRegression:
			rep.Reason = "GAIN on some case but another case REGRESSED"
		default:
			rep.Reason = fmt.Sprintf("GAIN on some case but weighted total time did not improve (%.2f%%)", agg.GainPct)
		}
	}
	if t1Rejected && hasGain && !hasBad {
		rep.PromotionStats.AuditFalseNegatives = 1
	}

	// Automatic ByteFloor / Roofline physical sanity check for cases with CaseSpecs.
	if len(cfg.CaseSpecs) > 0 {
		for _, v := range vres.Verdicts {
			cid, cerr := strconv.Atoi(fmt.Sprintf("%v", v.Case))
			if cerr != nil {
				continue
			}
			spec, ok := cfg.CaseSpecs[cid]
			if !ok || v.CandidateUs == nil || *v.CandidateUs <= 0 {
				continue
			}
			tol := spec.Tolerance
			if tol <= 0 {
				tol = 0.05
			}
			if spec.Bytes > 0 && spec.BandwidthGbps > 0 {
				if bf, berr := cfg.Verifier.ByteFloor(*v.CandidateUs, uint64(spec.Bytes), spec.BandwidthGbps, spec.LaunchUs, tol); berr == nil {
					if rep.ByteFloorReports == nil {
						rep.ByteFloorReports = make(map[int]verify.ByteFloorResult)
					}
					rep.ByteFloorReports[cid] = bf
					if bf.Suspicious {
						rep.Passed = false
						rep.Reason = fmt.Sprintf("case %d flagged SUSPICIOUS_TOO_FAST by byte_floor (%.2fus < floor %.2fus)", cid, bf.MeasuredUs, bf.ThresholdUs)
					}
				}
			}
			if spec.Bytes > 0 && spec.BandwidthGbps > 0 && spec.PeakGflops > 0 {
				if rf, rerr := cfg.Verifier.Roofline(*v.CandidateUs, spec.Flops, spec.Bytes, spec.PeakGflops, spec.BandwidthGbps, spec.LaunchUs); rerr == nil {
					if rep.RooflineReports == nil {
						rep.RooflineReports = make(map[int]verify.RooflineResult)
					}
					rep.RooflineReports[cid] = rf
					if rf.Suspicious {
						rep.Passed = false
						if rep.Reason == "" {
							rep.Reason = fmt.Sprintf("case %d flagged SUSPICIOUS_TOO_FAST by roofline (%.2fus < 95%% of ideal %.2fus, bound=%s)", cid, rf.MeasuredUs, rf.IdealUs, rf.Bound)
						}
					}
				}
			}
		}
	}

	losses := cfg.AuditLosses
	if cfg.UQStateFile != "" {
		ust := loadUQState(cfg.UQStateFile)
		if t1Rejected {
			fnLoss := 0.0
			if hasGain && !hasBad {
				fnLoss = 1.0
			}
			ust.AuditLosses = append(ust.AuditLosses, fnLoss)
			ust.CRCLosses = append(ust.CRCLosses, []float64{fnLoss})
		}
		if len(cfg.AuditLosses) > 0 {
			ust.AuditLosses = append(ust.AuditLosses, cfg.AuditLosses...)
		}
		losses = ust.AuditLosses
		if len(ust.CRCLosses) > 0 {
			if crcRes, cerr := cfg.Verifier.CalibrateCRC(ust.CRCLosses, ust.Alpha, false, 42); cerr == nil {
				if kv, ok := crcRes["k"].(float64); ok {
					ust.LastK = int(kv)
				}
			}
		}
		if len(losses) > 0 {
			if mon, merr := cfg.Verifier.MonitorLoss(losses, ust.Alpha, ust.Delta); merr == nil && mon.Alarmed {
				rep.DriftAlarmed = true
				rep.UQResetTriggered = true
				ust.ResetCount++
				ust.AuditLosses = nil
				ust.CRCLosses = nil
				ust.LastK = 0
			}
		}
		saveUQState(cfg.UQStateFile, ust)
	} else if len(losses) > 0 {
		alpha := cfg.DriftAlpha
		if alpha <= 0 {
			alpha = 0.10
		}
		delta := cfg.DriftDelta
		if delta <= 0 {
			delta = 0.05
		}
		if mon, merr := cfg.Verifier.MonitorLoss(losses, alpha, delta); merr == nil {
			rep.DriftAlarmed = mon.Alarmed
		}
	}

	pairedDoc, _ := json.MarshalIndent(map[string]any{"rows": rows, "verdicts": vres.Verdicts}, "", "  ")
	_ = os.WriteFile(filepath.Join(cfg.OutputDir, "paired.json"), append(pairedDoc, '\n'), 0o644)
	if vres.Markdown != "" {
		mdPath := filepath.Join(cfg.OutputDir, "VERDICT.md")
		if err := os.WriteFile(mdPath, []byte(vres.Markdown), 0o644); err == nil {
			rep.VerdictMarkdownPath = mdPath
		}
	}
	recordEpisodeIfEnabled(&cfg, &rep, string(ctrlBytes), string(candBytes), pairedDoc)
	return rep, nil
}

func recordEpisodeIfEnabled(cfg *ScreenConfig, rep *ScreenReport, ctrlSrc, candSrc string, pairedJSON []byte) {
	if cfg.MemoryStore == nil {
		return
	}
	id := cfg.EpisodeID
	if id == "" {
		id = fmt.Sprintf("scr-%d", time.Now().UTC().UnixNano())
	}
	verdict := "REJECTED_" + rep.StageReached
	if rep.StageReached == "COMPILE_ONLY" {
		if rep.Passed {
			verdict = "COMPILE_ONLY_OK"
		} else {
			verdict = "COMPILE_ONLY_FAILED"
		}
	} else if rep.ErrorStage == "compile" {
		verdict = "COMPILE_ERROR"
	} else if rep.ErrorStage == "sanitizer" {
		verdict = "SANITIZER_ERROR"
	} else if rep.ErrorStage == "check" {
		verdict = "INCORRECT"
	}
	if len(rep.Verdicts) > 0 {
		verdict = rep.Verdicts[0].Verdict
		hasGain := false
		hasReg := false
		for _, v := range rep.Verdicts {
			if v.Verdict == "CHECK_MEASUREMENT" || v.Verdict == "INCORRECT" {
				verdict = v.Verdict
				hasGain, hasReg = false, false
				break
			}
			if v.Verdict == "GAIN" {
				hasGain = true
			}
			if v.Verdict == "REGRESSION" {
				hasReg = true
			}
		}
		if hasGain && hasReg {
			verdict = "MIXED"
		} else if hasReg && verdict != "CHECK_MEASUREMENT" && verdict != "INCORRECT" {
			verdict = "REGRESSION"
		}
	}
	cases := make([]string, 0, len(cfg.Cases))
	for _, c := range cfg.Cases {
		cases = append(cases, strconv.Itoa(c))
	}
	summary := fmt.Sprintf("screen %s stage=%s verdict=%s", filepath.Base(cfg.CandidatePath), rep.StageReached, verdict)
	if rep.Reason != "" {
		summary += " (" + rep.Reason + ")"
	}
	ep, err := cfg.MemoryStore.AppendEpisode(memory.EpisodeInput{
		ID:            id,
		Kind:          "experiment",
		Parent:        filepath.Base(cfg.ControlPath),
		Cases:         cases,
		Family:        cfg.Family,
		Verdict:       verdict,
		OracleVersion: cfg.OracleVersion,
		Summary:       summary,
		ControlSrc:    ctrlSrc,
		CandidateSrc:  candSrc,
		Trace:         rep.DiagnosticTrace,
		PairedJSON:    pairedJSON,
	})
	if err == nil {
		rep.EpisodeRecorded = ep.ID
	}
}

func strPtrEq(a, b *string) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	return *a == *b
}

func weightedT1GainPct(summary []T1CaseResult, weights map[int]float64) float64 {
	var wCtrl, wCand float64
	for _, s := range summary {
		if s.ControlUs <= 0 || s.CandidateUs <= 0 {
			continue
		}
		w := 1.0
		if weights != nil {
			if cw, ok := weights[s.Case]; ok && cw > 0 {
				w = cw
			}
		}
		wCtrl += w * s.ControlUs
		wCand += w * s.CandidateUs
	}
	if wCtrl <= 0 {
		return 0
	}
	return 100.0 * (1.0 - wCand/wCtrl)
}

func deterministicSample(data []byte, rate float64) bool {
	if rate <= 0 {
		return false
	}
	if rate >= 1 {
		return true
	}
	sum := sha256.Sum256(data)
	u := float64(binary.BigEndian.Uint32(sum[:4])) / float64(math.MaxUint32)
	return u < rate
}
