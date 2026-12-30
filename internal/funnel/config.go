package funnel

import (
	"context"
	"fmt"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// CasePhysicsSpec aliases verify.CasePhysicsSpec so L0/L1/L3/L4 share one physics contract type.
type CasePhysicsSpec = verify.CasePhysicsSpec

// NewScreenConfig is the canonical constructor for ScreenConfig across all production entries.
func NewScreenConfig(ctx context.Context, controlPath, candidatePath string, cases []int) ScreenConfig {
	cfg := ScreenConfig{Ctx: ctx, ControlPath: controlPath, CandidatePath: candidatePath, Cases: cases}
	contract, _, err := harness.DiscoverOperatorContract("", controlPath, "")
	if err != nil {
		cfg.ContractProblem = fmt.Sprintf("the operator contract was not enforced: %v", err)
	}
	cfg.OperatorContract = contract
	return cfg
}

type ScreenConfig struct {
	// Ctx cancels the screen and every process it started; nil means context.Background().
	Ctx            context.Context
	ControlPath    string
	CandidatePath  string
	Cases          []int
	Adapter        *adapter.Runner
	T1Resident     *adapter.ResidentWorker // optional persistent T1 worker; T2 uses Adapter unless ResidentT2 is true
	ResidentT2     bool                    // allow search-phase T2 to reuse T1Resident (confirmChampion always sets false)
	ObjectiveMode  string                  // "total_time" (default) | "geomean"
	Verifier       *verify.Client
	MemoryStore    *memory.Store
	EpisodeID      string
	SubmissionID   string // candidate or submission that the episode belongs to
	CampaignID     string // owning campaign ID when recorded inside a campaign
	Task           string // operator task name for same-task holdout
	Hypothesis     string // agent hypothesis persisted into L2 episode content
	Confirmed      bool   // true after fresh-seed confirm or standalone endorsement
	Family         string
	Parent         *EpisodeParent // candidate that this one was edited from; nil means the control
	OracleVersion  string
	Policy         *verify.PreflightPolicy
	SkipT0         bool
	CompileOnly    bool
	T1Only         bool
	CacheFile      string
	UQStateFile    string
	CaseSpecs      map[int]CasePhysicsSpec
	ArchSpec       *verify.ArchSpec
	EnvFingerprint string
	OutputDir      string
	// SharedCacheRoot reuses compile artifacts, references, and check stamps across screens
	// (isolated by source SHA, case, mode, seed, and harness SHA under flock).
	SharedCacheRoot  string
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
	// CaseWeights weights each case's latency in the objective (default 1 = total time).
	CaseWeights map[int]float64
	// DisableIdenticalBinaryShortCircuit keeps timing candidates whose native binary
	// equals the control's (for adapters whose signature does not cover the whole binary).
	DisableIdenticalBinaryShortCircuit bool
	// DisableISAGate skips post-compile canonical ISA no-op and resource-cliff pre-gating.
	DisableISAGate bool
	// ISAGate configures spill-explosion and shared/LDS residency-cliff thresholds.
	ISAGate ISAGateConfig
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
	// EvolvedRules carries promoted declarative verifier rules (verifier_rules.json) enforced at T0.
	EvolvedRules []harness.VerifierRule
	// OperatorContract carries formal preconditions and micro-counterexample probes enforced at T1-micro.
	OperatorContract *harness.OperatorContract
	ContractProblem  string // why a contract file that exists is not in OperatorContract
	// PromotionRule is RuleStrict (default) or RuleGuardrail. GuardrailPct is the slowdown that a case
	// must exclude; GuardrailMaxPairs caps the pairs per case after top-ups.
	PromotionRule     string
	GuardrailPct      float64
	GuardrailMaxPairs int
	// RecordFile appends every finished screen with its raw samples to a JSONL recording.
	RecordFile string
	// Confirmation marks the independent re-test of a champion in the recording.
	Confirmation bool
	// ResultCacheFile reuses the T2 result of an earlier candidate with the same native binary.
	// Leave it empty for measurements that must be fresh.
	ResultCacheFile string
}

const (
	minAdaptiveFlushBytes     int64 = 8 << 20
	defaultFallbackFlushBytes int64 = 256 << 20
)

// RecommendedFlushBytes sizes software cold-flush buffers to 4× the probed L2 cache capacity,
// clamped to [8 MiB, 256 MiB], or falls back to 256 MiB when L2 capacity is unknown.
func RecommendedFlushBytes(arch *verify.ArchSpec) int64 {
	if arch == nil || arch.L2CacheBytes == nil || *arch.L2CacheBytes == 0 {
		return defaultFallbackFlushBytes
	}
	l2 := *arch.L2CacheBytes
	if l2 > uint64(defaultFallbackFlushBytes/4) {
		return defaultFallbackFlushBytes
	}
	scaled := int64(l2) * 4
	if scaled < minAdaptiveFlushBytes {
		return minAdaptiveFlushBytes
	}
	return scaled
}

// withDefaults fills zero-valued knobs; OutputDir is created on demand.
func (cfg *ScreenConfig) withDefaults() error {
	if err := CheckPromotionRule(cfg.PromotionRule); err != nil {
		return err
	}
	if cfg.PromotionRule == "" {
		cfg.PromotionRule = RuleStrict
	}
	if cfg.GuardrailPct <= 0 {
		cfg.GuardrailPct = defaultGuardrailPct
	}
	if cfg.GuardrailMaxPairs <= 0 {
		cfg.GuardrailMaxPairs = defaultGuardrailMaxPairs
	}
	if cfg.Ctx == nil {
		cfg.Ctx = context.Background()
	}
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
		cfg.FlushBytes = RecommendedFlushBytes(cfg.ArchSpec)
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
			return err
		}
		cfg.OutputDir = dir
	}
	return nil
}
