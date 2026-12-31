package verify

import (
	"fmt"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

const (
	GuardRefuted    = "refuted"
	GuardConsistent = "consistent"
	GuardEntailed   = "entailed"

	guardMaxExprBytes = 2048
	guardMaxASTDepth  = 24
	guardMaxDNFCubes  = 256
	guardIntDomMax    = int64(1_000_000_000_000)
	guardIntDomMin    = int64(-1_000_000_000_000)
)

// GuardState represents a total or partial assignment over physical integer metrics and discrete symbolic domains.
type GuardState struct {
	Ints map[string]int64  `json:"ints,omitempty"`
	Strs map[string]string `json:"strs,omitempty"`
}

// GuardEvalRequest evaluates effective_guard = when_guard && !boundary_guard under partial assignment State.
type GuardEvalRequest struct {
	WhenGuard     string     `json:"when_guard,omitempty"`
	BoundaryGuard string     `json:"boundary_guard,omitempty"`
	State         GuardState `json:"state"`
}

// GuardEvalResult reports supervaluation three-valued disposition ("refuted" | "consistent" | "entailed").
type GuardEvalResult struct {
	Disposition string      `json:"disposition"`
	Vacuous     bool        `json:"vacuous,omitempty"`
	Witness     *GuardState `json:"witness,omitempty"`
}

// GuardedActionItem binds a card, L1 memory note, or behavioral rubric to an action key and polarity.
type GuardedActionItem struct {
	ID            string `json:"id"`
	WhenGuard     string `json:"when_guard,omitempty"`
	BoundaryGuard string `json:"boundary_guard,omitempty"`
	ActionKey     string `json:"action_key,omitempty"`
	Polarity      string `json:"polarity,omitempty"`
}

// GuardConflict records a concrete counterexample witness where two opposite-polarity items both fire.
type GuardConflict struct {
	LeftID    string     `json:"left_id"`
	RightID   string     `json:"right_id"`
	ActionKey string     `json:"action_key"`
	Witness   GuardState `json:"witness"`
}

// GuardConflictReport summarizes batch vacuity, syntax, and pairwise domain-overlap conflict checks.
type GuardConflictReport struct {
	Passed      bool              `json:"passed"`
	VacuousIDs  []string          `json:"vacuous_ids,omitempty"`
	ParseErrors map[string]string `json:"parse_errors,omitempty"`
	Conflicts   []GuardConflict   `json:"conflicts,omitempty"`
}

// GuardProjectionInput collects available static and runtime telemetry to project into a canonical GuardState.
type GuardProjectionInput struct {
	Arch          string            `json:"arch,omitempty"`
	TaskOrPath    string            `json:"task_or_path,omitempty"`
	Source        string            `json:"source,omitempty"`
	DominantBound string            `json:"dominant_bound,omitempty"`
	ActiveSignals []string          `json:"active_signals,omitempty"`
	WorkloadTags  []string          `json:"workload_tags,omitempty"`
	NSpills       *int64            `json:"n_spills,omitempty"`
	NRegs         *int64            `json:"n_regs,omitempty"`
	LDSBytes      *int64            `json:"lds_bytes,omitempty"`
	SlowerStreak  *int64            `json:"slower_streak,omitempty"`
	FailStreak    *int64            `json:"fail_streak,omitempty"`
	AblateCount   *int64            `json:"ablate_count,omitempty"`
	Constants     map[string]string `json:"constants,omitempty"`
}

// EvalGuard delegates guard evaluation to the Rust karsi-verify IPC server.
func (c *Client) EvalGuard(req GuardEvalRequest) (GuardEvalResult, error) {
	var out GuardEvalResult
	err := c.Call("eval_guard", req, &out)
	return out, err
}

// CheckGuardConflicts delegates pairwise guard conflict & vacuity verification to karsi-verify IPC.
func (c *Client) CheckGuardConflicts(items []GuardedActionItem) (GuardConflictReport, error) {
	var out GuardConflictReport
	err := c.Call("check_guard_conflicts", map[string]any{"items": items}, &out)
	return out, err
}

// GuardStateForArch returns a minimal architecture-only GuardState pointer, or nil when arch is empty.
func GuardStateForArch(arch string) *GuardState {
	if strings.TrimSpace(arch) == "" {
		return nil
	}
	gs := ProjectGuardState(GuardProjectionInput{Arch: arch})
	if len(gs.Ints) == 0 && len(gs.Strs) == 0 {
		return nil
	}
	return &gs
}

var guardClosedDomains = map[string][]string{
	"backend":       {"cpu", "cuda", "maca", "rocm"},
	"op_class":      {"attention", "conv_stencil", "gemm_moe", "norm_elem", "other", "quant", "routing_topk", "scan_recurrence"},
	"topo":          {"dynamic_loop", "other", "persistent", "single_cta", "split_kv", "static_unroll", "two_pass"},
	"bottleneck":    {"compute_mma", "launch_overhead", "lds_occupancy", "memory_bw", "none", "precision_fail", "register_spill"},
	"stride_regime": {"contiguous", "inner_strided", "outer_strided", "ragged_paged"},
}

var guardNonNegIntVars = map[string]bool{
	"wave_width":    true,
	"n_spills":      true,
	"n_regs":        true,
	"lds_bytes":     true,
	"slower_streak": true,
	"fail_streak":   true,
	"ablate_count":  true,
}

func isGuardIntVar(name string) bool {
	return guardNonNegIntVars[name] || strings.HasPrefix(name, "const.")
}

func guardIntBounds(name string) (int64, int64) {
	if guardNonNegIntVars[name] {
		return 0, guardIntDomMax
	}
	return guardIntDomMin, guardIntDomMax
}

func validateGuardSymVal(varName, val string) (string, error) {
	norm := strings.ToLower(strings.TrimSpace(val))
	if norm == "" {
		return "", fmt.Errorf("empty value for symbolic variable '%s'", varName)
	}
	if univ, closed := guardClosedDomains[varName]; closed {
		if !slices.Contains(univ, norm) {
			return "", fmt.Errorf("unknown value '%s' for closed domain '%s' (expected one of %v)", norm, varName, univ)
		}
	}
	return norm, nil
}

// ClassifyOperatorClass maps an operator name or path into the closed op_class domain.
// Only the file name and its directory count. A guard hides cards on this value, and kernel text cannot carry it: a
// comment or a helper often names another operator. The rest of a path belongs to the machine, not to the operator.
func ClassifyOperatorClass(taskOrPath string) string {
	name := filepath.ToSlash(strings.TrimSpace(taskOrPath))
	if name == "" {
		return ""
	}
	for _, text := range []string{path.Base(name), path.Base(path.Dir(name))} {
		if cls := classifyOperatorText(text); cls != "other" {
			return cls
		}
	}
	return "other"
}

func classifyOperatorText(text string) string {
	low := strings.ToLower(text)
	switch {
	case strings.Contains(low, "mla") || strings.Contains(low, "attn") || strings.Contains(low, "attention") ||
		strings.Contains(low, "q_nope") || strings.Contains(low, "ckv_cache") || strings.Contains(low, "paged_decode") ||
		strings.Contains(low, "dsa_sparse"):
		return "attention"
	case strings.Contains(low, "delta_rule") || strings.Contains(low, "deltanet") || strings.Contains(low, "mamba") ||
		strings.Contains(low, "prefix_scan") || strings.Contains(low, "chunk_delta") || strings.Contains(low, "rnn"):
		return "scan_recurrence"
	case strings.Contains(low, "conv1d") || strings.Contains(low, "conv2d") || strings.Contains(low, "conv3d") ||
		strings.Contains(low, "stencil") || strings.Contains(low, "depthwise"):
		return "conv_stencil"
	case strings.Contains(low, "topk") || strings.Contains(low, "top_k") || strings.Contains(low, "gating") ||
		strings.Contains(low, "count_and_sort") || strings.Contains(low, "router"):
		return "routing_topk"
	case strings.Contains(low, "quant") || strings.Contains(low, "dequant") || strings.Contains(low, "mxfp4") ||
		(strings.Contains(low, "fp8") && !strings.Contains(low, "moe") && !strings.Contains(low, "gemm") && !strings.Contains(low, "mm")):
		return "quant"
	case strings.Contains(low, "moe") || strings.Contains(low, "gemm") || strings.Contains(low, "matmul") ||
		strings.Contains(low, "scaled_mm") || strings.Contains(low, "bmm") || strings.Contains(low, "tl.dot(") ||
		strings.Contains(low, "wmma") || strings.Contains(low, "mma.sync"):
		return "gemm_moe"
	case strings.Contains(low, "rmsnorm") || strings.Contains(low, "rms_norm") || strings.Contains(low, "layernorm") ||
		strings.Contains(low, "rope") || strings.Contains(low, "silu") || strings.Contains(low, "gelu") ||
		strings.Contains(low, "adaln") || strings.Contains(low, "softcap") || strings.Contains(low, "reshape_and_cache"):
		return "norm_elem"
	default:
		return "other"
	}
}

// InferKernelTopology classifies high-level execution topology from kernel source text when present.
func InferKernelTopology(source string) string {
	if strings.TrimSpace(source) == "" {
		return ""
	}
	low := strings.ToLower(source)
	switch {
	case strings.Contains(low, "split_kv") || strings.Contains(low, "num_splits") || strings.Contains(low, "part_out") || strings.Contains(low, "stage2"):
		return "split_kv"
	case strings.Contains(low, "tl.static_range("):
		return "static_unroll"
	case strings.Contains(low, "num_programs") && strings.Contains(low, "while "):
		return "persistent"
	case strings.Contains(low, "for ") && strings.Contains(low, " in range("):
		return "dynamic_loop"
	default:
		return "single_cta"
	}
}

// ProjectGuardState deterministically projects hardware, source, workload, and compiler facts into a partial GuardState.
func ProjectGuardState(in GuardProjectionInput) GuardState {
	st := GuardState{
		Ints: make(map[string]int64),
		Strs: make(map[string]string),
	}
	if arch := strings.TrimSpace(in.Arch); arch != "" {
		cls := ClassifyArch(arch)
		canon := CanonicalArchTag(arch)
		if canon != "" {
			st.Strs["arch"] = strings.ToLower(canon)
		} else {
			st.Strs["arch"] = strings.ToLower(arch)
		}
		if cls.Backend != "" {
			if b, err := validateGuardSymVal("backend", cls.Backend); err == nil {
				st.Strs["backend"] = b
			}
		}
		if cls.WaveWidth > 0 {
			st.Ints["wave_width"] = int64(cls.WaveWidth)
		}
	}
	// A name that matches no class leaves op_class unknown. Unknown keeps a card visible; "other" would hide it.
	if opCls := ClassifyOperatorClass(in.TaskOrPath); opCls != "" && opCls != "other" {
		st.Strs["op_class"] = opCls
	}
	if topo := InferKernelTopology(in.Source); topo != "" {
		st.Strs["topo"] = topo
	}
	if bn := mapBottleneckDomain(in.DominantBound, in.ActiveSignals, in.NSpills); bn != "" {
		st.Strs["bottleneck"] = bn
	}
	if sr := mapStrideRegime(in.WorkloadTags, in.Source); sr != "" {
		st.Strs["stride_regime"] = sr
	}
	setOptNonNeg := func(k string, p *int64) {
		if p != nil && *p >= 0 {
			st.Ints[k] = *p
		}
	}
	setOptNonNeg("n_spills", in.NSpills)
	setOptNonNeg("n_regs", in.NRegs)
	setOptNonNeg("lds_bytes", in.LDSBytes)
	setOptNonNeg("slower_streak", in.SlowerStreak)
	setOptNonNeg("fail_streak", in.FailStreak)
	setOptNonNeg("ablate_count", in.AblateCount)
	for k, v := range in.Constants {
		name := strings.ToLower(strings.TrimSpace(k))
		if name == "" {
			continue
		}
		if n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64); err == nil {
			st.Ints["const."+name] = n
		}
	}
	if len(st.Ints) == 0 {
		st.Ints = nil
	}
	if len(st.Strs) == 0 {
		st.Strs = nil
	}
	return st
}

func mapBottleneckDomain(dominant string, signals []string, nSpills *int64) string {
	if nSpills != nil && *nSpills >= 64 {
		return "register_spill"
	}
	for _, s := range signals {
		sl := strings.ToLower(strings.TrimSpace(s))
		switch {
		case strings.Contains(sl, "spill"):
			return "register_spill"
		case strings.Contains(sl, "precision") || strings.Contains(sl, "cancellation"):
			return "precision_fail"
		}
	}
	d := strings.ToLower(strings.TrimSpace(dominant))
	switch {
	case strings.Contains(d, "spill"):
		return "register_spill"
	case strings.Contains(d, "lds") || strings.Contains(d, "sram") || strings.Contains(d, "occupancy"):
		return "lds_occupancy"
	case strings.Contains(d, "mem") || strings.Contains(d, "hbm") || strings.Contains(d, "dram") || strings.Contains(d, "bw"):
		return "memory_bw"
	case strings.Contains(d, "compute") || strings.Contains(d, "mma") || strings.Contains(d, "math"):
		return "compute_mma"
	case strings.Contains(d, "launch"):
		return "launch_overhead"
	default:
		return ""
	}
}

func mapStrideRegime(workloadTags []string, source string) string {
	for _, wt := range workloadTags {
		low := strings.ToLower(strings.TrimSpace(wt))
		switch {
		case strings.Contains(low, "ragged") || strings.Contains(low, "paged") || strings.Contains(low, "sparse_valid") || strings.Contains(low, "scattered"):
			return "ragged_paged"
		case strings.Contains(low, "inner_stride"):
			return "inner_strided"
		case strings.Contains(low, "non_unit_stride") || strings.Contains(low, "strided"):
			return "outer_strided"
		}
	}
	lowSrc := strings.ToLower(source)
	if strings.Contains(lowSrc, "indptr") || strings.Contains(lowSrc, "page_table") || strings.Contains(lowSrc, "kv_indices") {
		return "ragged_paged"
	}
	return ""
}

// UnquoteOuter strips a single matching pair of outer single or double quotes without corrupting nested quotes.
func UnquoteOuter(s string) string {
	t := strings.TrimSpace(s)
	if len(t) >= 2 && ((t[0] == '"' && t[len(t)-1] == '"') || (t[0] == '\'' && t[len(t)-1] == '\'')) {
		return t[1 : len(t)-1]
	}
	return t
}

// GuardMentionsReactiveVar reports whether a guard formula constrains at least one runtime metric or streak variable.
func GuardMentionsReactiveVar(whenGuard string) bool {
	toks, err := tokenizeGuard(strings.TrimSpace(whenGuard))
	if err != nil {
		return false
	}
	for _, tok := range toks {
		if tok.kind != gTokIdent {
			continue
		}
		switch tok.str {
		case "n_spills", "n_regs", "lds_bytes", "bottleneck", "stride_regime", "topo", "slower_streak", "fail_streak", "ablate_count":
			return true
		}
		if strings.HasPrefix(tok.str, "const.") {
			return true
		}
	}
	return false
}
