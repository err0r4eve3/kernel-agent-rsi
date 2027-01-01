package rsi

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"unicode"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// GateVerdict classifies the deterministic admission outcome for one candidate KB card.
type GateVerdict string

const (
	VerdictInsert GateVerdict = "insert"
	VerdictReject GateVerdict = "reject"
)

// CandidateCard is the structured representation evaluated by the decoupled 4-track gate.
type CandidateCard struct {
	ID               string             `json:"id,omitempty"`
	Source           string             `json:"source"`
	SchemaVersion    string             `json:"schema_version,omitempty"`
	Type             string             `json:"type"`   // technique-card | anti-strategy | symptom-card | doc
	Status           string             `json:"status"` // validated | reference_only_needs_revalidation | stale_pending_probe_reverify
	Vendor           string             `json:"vendor,omitempty"`
	Arch             []string           `json:"arch"`
	PortableScope    string             `json:"portable_scope,omitempty"`
	WaveMode         string             `json:"wave_mode,omitempty"`
	DSL              []string           `json:"dsl,omitempty"`
	Operators        []string           `json:"operators,omitempty"`
	WhenNarrow       string             `json:"when_narrow,omitempty"`
	WhenBroad        string             `json:"when_broad,omitempty"`
	Boundary         string             `json:"boundary,omitempty"`
	WhenGuard        string             `json:"when_guard,omitempty"`
	BoundaryGuard    string             `json:"boundary_guard,omitempty"`
	ActionKey        string             `json:"action_key,omitempty"`
	IndexSummary     string             `json:"index_summary,omitempty"`
	FailureCategory  string             `json:"failure_category,omitempty"` // hardware_limit | toolchain_bug | perf_regression
	SymptomOrWhen    string             `json:"symptom_or_when_to_use,omitempty"`
	Mechanism        string             `json:"mechanism"`
	Procedure        string             `json:"procedure_or_alternative,omitempty"`
	DoNoHarm         string             `json:"memory_and_do_no_harm_contract,omitempty"`
	Compiler         string             `json:"compiler,omitempty"`
	SDKVersion       string             `json:"sdk_version,omitempty"`
	MeasuredEvidence map[string]float64 `json:"measured_evidence,omitempty"`
}

// ExtractedEvidence holds objective measurements extracted deterministically from a run.
type ExtractedEvidence struct {
	CorrectnessPass          bool               `json:"correctness_pass"`
	ErrRatio                 *float64           `json:"err_ratio,omitempty"` // nil: not measured
	EngagementVerified       bool               `json:"engagement_verified"`
	OOMViolated              bool               `json:"oom_contract_violated"`
	SpeedupMedian            float64            `json:"speedup_median"`
	SpreadPct                *float64           `json:"spread_pct,omitempty"` // nil: not measured
	DeterministicCompileFail bool               `json:"deterministic_compile_fail"`
	ScratchBytes             int64              `json:"scratch_bytes"`
	LDSBytes                 int64              `json:"lds_bytes"`
	VGPRPerThread            int64              `json:"vgpr_per_thread"`
	IsSyntaxOrNameTypo       bool               `json:"is_syntax_or_name_typo"`
	HasResourceOrCounterDrop bool               `json:"has_resource_or_counter_drop"`
	IsKnobSweepLongtail      bool               `json:"is_knob_sweep_longtail"`
	HasQuantifiedProfiler    bool               `json:"has_quantified_profiler_signature"`
	BottleneckRelieved       bool               `json:"counter_bottleneck_relieved"`
	IRRealizationChecked     bool               `json:"ir_realization_checked,omitempty"`
	IRNoOp                   bool               `json:"ir_noop,omitempty"`
	IRTransformationRealized bool               `json:"ir_transformation_realized,omitempty"`
	PostRAFalseDepBlocked    bool               `json:"post_ra_false_dep_blocked,omitempty"`
	MeasuredEvidence         map[string]float64 `json:"measured_evidence,omitempty"`
}

// HardwareLimits supplies dynamic per-architecture physical limits (zero hardcoded gfx1100 constants).
type HardwareLimits struct {
	MaxLDSBytes      int64                      `json:"max_lds_bytes,omitempty"`
	MaxVGPRPerThread int64                      `json:"max_vgpr_per_thread,omitempty"`
	MinSpeedup       float64                    `json:"min_speedup,omitempty"` // default 1.05
	MaxSpreadPct     float64                    `json:"max_spread_pct,omitempty"`
	ExistingGuards   []verify.GuardedActionItem `json:"existing_guards,omitempty"`
}

// RuntimeEnv describes the active target hardware and toolchain stack for drift checks.
type RuntimeEnv struct {
	GPUArch    string `json:"gpu_arch"`
	Compiler   string `json:"compiler"`
	SDKVersion string `json:"sdk_version"`
}

// TrackGateResult reports the gate verdict and explicit rejection/admission reasons.
type TrackGateResult struct {
	Verdict GateVerdict `json:"verdict"`
	Reasons []string    `json:"reasons,omitempty"`
	// Status replaces the status of an admitted card whose evidence is incomplete.
	Status string `json:"status,omitempty"`
}

// StatusNeedsRevalidation marks a card that nobody may present as measured yet.
const StatusNeedsRevalidation = "reference_only_needs_revalidation"

// unmeasured lists the measurements that a card with a timing claim lacks.
func (ev ExtractedEvidence) unmeasured() []string {
	var out []string
	if ev.ErrRatio == nil {
		out = append(out, "err_ratio not measured")
	}
	if ev.SpreadPct == nil {
		out = append(out, "spread_pct not measured")
	}
	return out
}

func admitTimed(ev ExtractedEvidence, reason string) TrackGateResult {
	if miss := ev.unmeasured(); len(miss) > 0 {
		return TrackGateResult{Verdict: VerdictInsert, Reasons: miss, Status: StatusNeedsRevalidation}
	}
	return TrackGateResult{Verdict: VerdictInsert, Reasons: []string{reason}}
}

// EvaluateCandidateCard enforces decoupled 4-track experience admission:
//   - technique-card: verified gain above noise floor
//   - anti-strategy: deterministic hard fault or clear regression (independent of winning baseline!)
//   - symptom-card: quantified profiler signature relieved by change
//   - drop/reject: syntax typos, unmeasured claims, cross-arch generic non-docs, or fabricated metrics
func EvaluateCandidateCard(card CandidateCard, ev ExtractedEvidence, limits HardwareLimits) TrackGateResult {
	minSpeedup := limits.MinSpeedup
	if minSpeedup <= 0 {
		minSpeedup = 1.05
	}
	maxSpread := limits.MaxSpreadPct
	if maxSpread <= 0 {
		maxSpread = 2.0
	}

	if strings.TrimSpace(card.Source) != "kernel_wiki" {
		return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"source must be kernel_wiki"}}
	}
	if rej := validateCandidateCardFormalGuard(card, limits.ExistingGuards); rej != nil {
		return *rej
	}
	statusLow := strings.ToLower(strings.TrimSpace(card.Status))
	if statusLow == "unstable" || statusLow == "unknown" {
		return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"unstable or unknown status cannot be admitted as reusable knowledge"}}
	}
	isPortableDSL := strings.EqualFold(strings.TrimSpace(card.PortableScope), "dsl_portable") &&
		!strings.HasPrefix(strings.ToLower(strings.TrimSpace(card.ID)), "distilled::") &&
		len(card.DSL) > 0
	if len(card.Arch) == 0 && card.Type != "doc" && !isPortableDSL {
		return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"applies_to.arch must be non-empty (or explicit portable_scope=dsl_portable with dsl for curated cards)"}}
	}
	for _, a := range card.Arch {
		if strings.EqualFold(strings.TrimSpace(a), "generic") && card.Type != "doc" {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"generic arch is forbidden for non-doc cards"}}
		}
	}
	if card.Type != "doc" {
		if bid := findHardcodedBenchmarkID(card.WhenNarrow, card.WhenBroad, card.IndexSummary, card.Mechanism); bid != "" {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{fmt.Sprintf("card hardcodes benchmark problem ID %q; generalize to operator family and physical condition", bid)}}
		}
	}
	minMech, mechMsg := 25, "mechanism must be at least 25 characters explaining the hardware/compiler cause"
	if card.Type == "anti-strategy" {
		minMech, mechMsg = 40, "anti-strategy mechanism must be at least 40 characters explaining the hardware/compiler cause"
	}
	if len([]rune(strings.TrimSpace(card.Mechanism))) < minMech {
		return TrackGateResult{Verdict: VerdictReject, Reasons: []string{mechMsg}}
	}
	if card.Type == "anti-strategy" {
		if !mentionsTerm(card.Mechanism, causeTerms) {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"anti-strategy mechanism states an unattributed outcome without hardware, compiler, or resource cause"}}
		}
		if strings.TrimSpace(card.FailureCategory) == "" &&
			strings.TrimSpace(card.WaveMode) == "" &&
			strings.TrimSpace(card.Compiler) == "" &&
			strings.TrimSpace(card.SDKVersion) == "" &&
			strings.TrimSpace(card.WhenNarrow) == "" {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"anti-strategy requires at least one concrete condition (failure_category, wave_mode, compiler, sdk_version, or when_narrow)"}}
		}
		if phrase := findNonPortableConditionPhrase(card.WhenNarrow, card.Boundary); phrase != "" {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{fmt.Sprintf("%q is not a portable physical condition", phrase)}}
		}
	}
	bnd := strings.TrimSpace(card.Boundary)
	if card.SchemaVersion == "karsi-kb-card/v2" && card.Type != "doc" && len([]rune(bnd)) < 15 {
		return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"boundary must be at least 15 characters stating when NOT to apply this card"}}
	}
	if bnd != "" {
		if len([]rune(bnd)) < 10 {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"boundary must be at least 10 characters when provided"}}
		}
		if strings.EqualFold(bnd, strings.TrimSpace(card.WhenNarrow)) || strings.EqualFold(bnd, strings.TrimSpace(card.WhenBroad)) {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"boundary must state counter-conditions rather than copying when_narrow or when_broad"}}
		}
	}

	// Anti-fabrication check: every numeric claim in card.MeasuredEvidence must match extracted evidence.
	for k, claimed := range card.MeasuredEvidence {
		actual, ok := ev.MeasuredEvidence[k]
		if !ok {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{fmt.Sprintf("fabricated metric %q missing from extracted evidence", k)}}
		}
		if math.Abs(claimed-actual) > 1e-3 {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{fmt.Sprintf("fabricated metric %q: claimed=%v measured=%v", k, claimed, actual)}}
		}
	}

	switch card.Type {
	case "technique-card":
		var miss []string
		if ev.IRRealizationChecked && (ev.IRNoOp || !ev.IRTransformationRealized) {
			if ev.IRNoOp {
				miss = append(miss, "ir_noop=true (compiler eliminated source edit)")
			} else {
				miss = append(miss, "ir_transformation_realized=false (target change absent from lowered IR)")
			}
		}
		if !ev.CorrectnessPass {
			miss = append(miss, "correctness_pass=false")
		}
		if ev.ErrRatio != nil && *ev.ErrRatio >= 0.05 {
			miss = append(miss, fmt.Sprintf("err_ratio=%.4f>=0.05", *ev.ErrRatio))
		}
		if !ev.EngagementVerified {
			miss = append(miss, "engagement_verified=false")
		}
		if ev.OOMViolated {
			miss = append(miss, "oom_contract_violated=true")
		}
		if ev.SpeedupMedian < minSpeedup {
			miss = append(miss, fmt.Sprintf("speedup_median=%.3f<%.3f", ev.SpeedupMedian, minSpeedup))
		}
		if ev.SpreadPct != nil && *ev.SpreadPct >= maxSpread {
			miss = append(miss, fmt.Sprintf("spread_pct=%.2f>=%.2f", *ev.SpreadPct, maxSpread))
		}
		if len(miss) > 0 {
			return TrackGateResult{Verdict: VerdictReject, Reasons: miss}
		}
		return admitTimed(ev, "technique-card passed verified gain gate")

	case "anti-strategy":
		if ev.IsSyntaxOrNameTypo {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"syntax or name typo is not a reusable anti-strategy"}}
		}
		if ev.IRRealizationChecked && ev.IRNoOp {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"ir_noop=true: compiler-eliminated edit is not a hardware anti-strategy"}}
		}
		if ev.IRRealizationChecked && ev.PostRAFalseDepBlocked && !mentionsTerm(card.Mechanism+" "+card.WhenNarrow, falseDepTerms) {
			return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"post-RA WAR/WAW false dependence blocked scheduling; attribute register reuse/recoloring rather than dismissing the schedule"}}
		}
		ldsOver := limits.MaxLDSBytes > 0 && ev.LDSBytes > limits.MaxLDSBytes
		vgprOver := limits.MaxVGPRPerThread > 0 && ev.VGPRPerThread > limits.MaxVGPRPerThread
		isHardFault := ev.DeterministicCompileFail || ev.ScratchBytes > 0 || ldsOver || vgprOver
		isSoftRegression := ev.CorrectnessPass &&
			(ev.ErrRatio == nil || *ev.ErrRatio < 0.05) &&
			ev.SpeedupMedian > 0 &&
			ev.SpeedupMedian <= 0.92 &&
			(ev.SpreadPct == nil || *ev.SpreadPct < maxSpread) &&
			ev.HasResourceOrCounterDrop &&
			!ev.IsKnobSweepLongtail
		if isHardFault {
			return TrackGateResult{Verdict: VerdictInsert, Reasons: []string{"anti-strategy admitted on deterministic hard fault"}}
		}
		if isSoftRegression {
			return admitTimed(ev, "anti-strategy admitted on verified soft regression")
		}
		return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"candidate does not meet hard-fault or soft-regression criteria"}}

	case "symptom-card":
		if ev.HasQuantifiedProfiler && ev.BottleneckRelieved {
			return TrackGateResult{Verdict: VerdictInsert, Reasons: []string{"symptom-card admitted on relieved profiler signature"}}
		}
		return TrackGateResult{Verdict: VerdictReject, Reasons: []string{"symptom-card requires quantified profiler signature and relieved bottleneck"}}

	default:
		return TrackGateResult{Verdict: VerdictReject, Reasons: []string{fmt.Sprintf("unsupported card type %q", card.Type)}}
	}
}

// ReconcileToolchainLineage updates card status when compiler or SDK drifts on the same arch.
// Hardware physics limits remain valid; compiler-bug anti-strategies queue for re-verification;
// validated technique cards downgrade to reference-only until revalidated.
func ReconcileToolchainLineage(card CandidateCard, env RuntimeEnv) string {
	wantArch := strings.ToLower(strings.TrimSpace(env.GPUArch))
	if wantArch == "" {
		return card.Status
	}
	matched := false
	for _, a := range card.Arch {
		if strings.EqualFold(strings.TrimSpace(a), wantArch) {
			matched = true
			break
		}
	}
	if !matched {
		return card.Status
	}
	compilerDrifted := card.Compiler != "" && env.Compiler != "" && card.Compiler != env.Compiler
	sdkDrifted := card.SDKVersion != "" && env.SDKVersion != "" && card.SDKVersion != env.SDKVersion
	if !compilerDrifted && !sdkDrifted {
		return card.Status
	}
	if card.Type == "anti-strategy" {
		if strings.EqualFold(strings.TrimSpace(card.FailureCategory), "hardware_limit") {
			return card.Status
		}
		return "stale_pending_probe_reverify"
	}
	if card.Type == "technique-card" && strings.EqualFold(strings.TrimSpace(card.Status), "validated") {
		return "reference_only_needs_revalidation"
	}
	return card.Status
}

// KnownBenchmarkProblemIDs are the operators that campaigns and the corpus are about. A portable rule must not contain
// one, because it would fit one problem. The name of a building block that many operators share, such as rms_norm, does
// not belong here: a portable rule may be about it.
var KnownBenchmarkProblemIDs = []string{
	"mla_paged_decode",
	"mla_decode_attention",
	"dsa_sparse_attention",
	"dsa_lightning_indexer",
	"chunk_gated_delta_rule_state",
	"chunk_delta_rule_output",
	"gated_delta_rule_update",
	"moe_topk_gating_softmax",
	"ds_fp8_block_scale_moe_h7168",
	"fp8_blockscale_fused_moe",
	"mxfp4_grouped_moe",
	"ds_fused_add_rmsnorm_h7168",
	"dit_adaln_softcap_gate_residual",
	"muse_swa_qknorm_gated_decode",
	"fused_add_rms_norm",
	"hc_rmsnorm_mix",
	"fused_qk_rmsnorm",
	"fused_qkv_rope",
	"glm53_prefill_dense",
	"causal_conv1d",
	"silu_and_mul",
	"block_scaled_mm",
	"native_sparse_attention",
	"label_smoothing_cross_entropy",
	"topp_renorm_probs",
}

// causeTerms names what can cause an outcome, as mentionsTerm reads it. An outcome itself, such as a regression, is no
// cause of itself.
var causeTerms = []string{
	"vgpr*", "sgpr*", "reg", "regs", "register*", "regalloc*", "lds", "wsm", "smem", "shared", "warp*", "wave*", "barrier*", "sync*", "async*",
	"coalesc*", "bank*", "spill*", "scratch", "occupancy", "cache*", "icache*", "dcache*", "l2", "dram", "vram", "hbm*",
	"bandwidth", "tl", "ptx*", "amdgcn", "llvm", "mma", "wmma", "compiler*", "toolchain*", "overflow*", "limit*",
	"fault*", "segfault*", "bug", "bugs", "divergen*", "atomic*", "ulp", "ulps", "nan", "nans", "inf", "infinit*", "stride*",
	"align*", "misalign*", "unalign*", "launch*", "dispatch*",
}

// falseDepTerms names the reuse of a register that blocks the schedule after register allocation.
var falseDepTerms = []string{"register*", "vgpr*", "war", "waw", "live range*", "recolor*", "false dependence*"}

// mentionsTerm is true when the text holds one of the terms as a word of its own. A term that ends in * also matches a
// word that begins with it. A plain substring would find "reg" in "regression" and "war" in "warp". The terms are ASCII, so
// a letter of another script ends a word.
func mentionsTerm(text string, terms []string) bool {
	words := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return r > unicode.MaxASCII || !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	spaced := " " + strings.Join(words, " ") + " "
	return slices.ContainsFunc(terms, func(term string) bool {
		stem, open := strings.CutSuffix(term, "*")
		if open {
			return strings.Contains(spaced, " "+stem)
		}
		return strings.Contains(spaced, " "+stem+" ")
	})
}

var nonPortableConditionPhrases = []string{
	"on this operator",
	"for this kernel",
	"on this task",
	"in this benchmark",
}

func findHardcodedBenchmarkID(fields ...string) string {
	for _, f := range fields {
		low := strings.ToLower(f)
		for _, id := range KnownBenchmarkProblemIDs {
			if strings.Contains(low, id) {
				return id
			}
		}
	}
	return ""
}

func findNonPortableConditionPhrase(fields ...string) string {
	for _, f := range fields {
		low := strings.ToLower(f)
		for _, phrase := range nonPortableConditionPhrases {
			if strings.Contains(low, phrase) {
				return phrase
			}
		}
	}
	return ""
}
