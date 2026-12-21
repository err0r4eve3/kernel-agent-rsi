package funnel

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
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

type ScreenConfig struct {
	ControlPath      string
	CandidatePath    string
	Cases            []int
	Adapter          *adapter.Runner
	Verifier         *verify.Client
	MemoryStore      *memory.Store
	EpisodeID        string
	Family           string
	OracleVersion    string
	Policy           *verify.PreflightPolicy
	SkipT0           bool
	CacheFile        string
	EnvFingerprint   string
	OutputDir        string
	Mode             string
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
}

type PromotionStats struct {
	Screened            int `json:"screened"`
	CacheHits           int `json:"cache_hits"`
	CacheMisses         int `json:"cache_misses"`
	T0Rejected          int `json:"t0_rejected"`
	T1Incorrect         int `json:"t1_incorrect"`
	T1EarlyStopped      int `json:"t1_early_stopped"`
	T2Promoted          int `json:"t2_promoted"`
	AuditPromoted       int `json:"audit_promoted"`
	AuditFalseNegatives int `json:"audit_false_negatives"`
}

type ScreenReport struct {
	StageReached    string                 `json:"stage_reached"` // T0 | T1 | T2
	Passed          bool                   `json:"passed"`
	T0Lint          *verify.LintReport     `json:"t0_lint,omitempty"`
	T1Summary       []T1CaseResult         `json:"t1_summary,omitempty"`
	T1StoppedAt     *int                   `json:"t1_stopped_at,omitempty"`
	T2Rows          []map[string]any       `json:"t2_rows,omitempty"`
	Verdicts        []verify.VerdictResult `json:"verdicts,omitempty"`
	PromotionStats  PromotionStats         `json:"promotion_stats"`
	AdapterCalls    int                    `json:"adapter_calls"`
	DriftAlarmed    bool                   `json:"drift_alarmed,omitempty"`
	EpisodeRecorded string                 `json:"episode_recorded,omitempty"`
	Reason          string                 `json:"reason,omitempty"`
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
	cacheRoot := filepath.Join(cfg.OutputDir, "caches")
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

	// --- T1: Fast screening with baseline memoization + UQ ShapeEarlyStopper ---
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

	t1Rejected := false
	t1RejectReason := ""
	var pairs [][2]*float64

	for _, caseID := range cfg.Cases {
		key := CacheKey(ctrlSHA, caseID, cfg.Mode, cfg.Seed+caseID, cfg.TimingMode, cfg.FlushBytes, envFP)
		var ctrlUs float64
		hit := false
		if ent, ok := cache.Entries[key]; ok {
			ctrlUs = ent.MedianUs
			hit = true
			rep.PromotionStats.CacheHits++
		} else {
			rep.PromotionStats.CacheMisses++
			rep.AdapterCalls++
			res, err := cfg.Adapter.Measure(adapter.MeasureRequest{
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
			if err != nil {
				return rep, err
			}
			if res.MedianUs == nil || *res.MedianUs <= 0 {
				return rep, fmt.Errorf("T1 control returned invalid median_us for case=%d", caseID)
			}
			ctrlUs = *res.MedianUs
			cache.Entries[key] = BaselineEntry{
				MedianUs:        ctrlUs,
				NativeSignature: res.NativeSignature,
				Correct:         res.Correct,
				Timestamp:       time.Now().UTC().Format(time.RFC3339),
			}
		}

		rep.AdapterCalls++
		candRes, err := cfg.Adapter.Measure(adapter.MeasureRequest{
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
		if err != nil {
			return rep, err
		}
		if candRes.MedianUs == nil || *candRes.MedianUs <= 0 {
			return rep, fmt.Errorf("T1 candidate returned invalid median_us for case=%d", caseID)
		}
		candUs := *candRes.MedianUs
		logSp := math.Log(ctrlUs / candUs)
		rep.T1Summary = append(rep.T1Summary, T1CaseResult{
			Case:         caseID,
			ControlUs:    ctrlUs,
			CandidateUs:  candUs,
			ControlCache: hit,
			Correct:      candRes.Correct,
			LogSpeedup:   logSp,
		})

		if !candRes.Correct {
			t1Rejected = true
			rep.PromotionStats.T1Incorrect = 1
			t1RejectReason = fmt.Sprintf("T1 correctness failed on case=%d", caseID)
			break
		}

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

	if err := cache.Save(); err != nil {
		return rep, err
	}

	if t1Rejected && !cfg.AuditAllRejected {
		rep.StageReached = "T1"
		rep.Reason = t1RejectReason
		recordEpisodeIfEnabled(&cfg, &rep, string(ctrlBytes), string(candBytes), nil)
		return rep, nil
	}

	// --- T2: Fresh process-isolated ABBA/BAAB paired benchmark (NO cached baseline!) ---
	if t1Rejected {
		rep.PromotionStats.AuditPromoted = 1
	} else {
		rep.PromotionStats.T2Promoted = 1
	}
	schedule := BalancedOrder(cfg.PairedProcs)
	sources := [2]string{cfg.ControlPath, cfg.CandidatePath}
	var rows []map[string]any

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
			"case":                   caseID,
			"mode":                   cfg.Mode,
			"timing_mode":            cfg.TimingMode,
			"evidence_schema":        "kernel-agent-rsi-paired/v1",
			"control_source_sha256":  pre[0].SourceSHA256,
			"candidate_source_sha256": pre[1].SourceSHA256,
			"control_cache_dir":      pre[0].CacheDir,
			"candidate_cache_dir":    pre[1].CacheDir,
			"control_native_signature":   pre[0].NativeSignature,
			"candidate_native_signature": pre[1].NativeSignature,
			"native_changed_between_preflight_and_timing": nativeDrifted,
			"native_preflight_passed": true,
			"correct":                 allCorrect,
			"schedule":                schedule,
			"pairs_us":                pairsUs,
			"cold_protocols":          map[string]any{"control": coldCtrl, "candidate": coldCand},
			"environment_protocols":   map[string]any{"control": envCtrl, "candidate": envCand},
		})
	}

	opts := cfg.VerdictOpts
	if opts.FloorPct <= 0 {
		opts.FloorPct = 0.5
	}
	if opts.MinPairs <= 0 {
		opts.MinPairs = 3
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
	for _, v := range vres.Verdicts {
		if v.Verdict == "GAIN" {
			hasGain = true
		}
		if v.Verdict == "INCORRECT" || v.Verdict == "CHECK_MEASUREMENT" {
			hasBad = true
		}
	}
	rep.Passed = hasGain && !hasBad
	if t1Rejected && hasGain && !hasBad {
		rep.PromotionStats.AuditFalseNegatives = 1
	}
	if len(cfg.AuditLosses) > 0 {
		alpha := cfg.DriftAlpha
		if alpha <= 0 {
			alpha = 0.10
		}
		delta := cfg.DriftDelta
		if delta <= 0 {
			delta = 0.05
		}
		if mon, merr := cfg.Verifier.MonitorLoss(cfg.AuditLosses, alpha, delta); merr == nil {
			rep.DriftAlarmed = mon.Alarmed
		}
	}

	pairedDoc, _ := json.MarshalIndent(map[string]any{"rows": rows, "verdicts": vres.Verdicts}, "", "  ")
	_ = os.WriteFile(filepath.Join(cfg.OutputDir, "paired.json"), append(pairedDoc, '\n'), 0o644)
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
	if len(rep.Verdicts) > 0 {
		verdict = rep.Verdicts[0].Verdict
		for _, v := range rep.Verdicts[1:] {
			if v.Verdict == "CHECK_MEASUREMENT" || v.Verdict == "INCORRECT" {
				verdict = v.Verdict
				break
			}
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
