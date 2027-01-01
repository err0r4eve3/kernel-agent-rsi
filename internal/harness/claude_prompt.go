package harness

import "strings"

const (
	turn1OnDemandPhrase        = "submit Turn 1 directly without calling Read on the pre-staged kernel first, do NOT call campaign_next at startup"
	turn1OversizedPhrase       = "inspect the symbol outline in the inline Campaign Snapshot below, read only the target editable symbol span via read_hashlines or Read, do NOT call campaign_next at startup"
	turn1ForcedPhrase          = "follow the Tool & Verifier Policy (FORCED) below before your first kernel rewrite (using the inline Campaign Snapshot instead of calling Read on the pre-staged kernel or campaign_next)"
	turn1ForcedOversizedPhrase = "follow the Tool & Verifier Policy (FORCED) below and read only the target editable symbol span from the inline Campaign Snapshot outline via read_hashlines or Read before your first kernel rewrite (do NOT call campaign_next at startup)"
	toolchainOnDemandHdr       = "4. On-demand toolchain (use when signaled by verdict, hotspot, spill, or engine <hint>; skip speculative calls):"
	toolchainForcedHdr         = "4. Toolchain (execute the mandatory steps in Tool & Verifier Policy (FORCED) below):"
)

// DefaultCampaignPromptTemplate is the canonical launcher prompt consumed by campaign run
// when no evolved campaign_prompt.md override has been promoted to LiveDir yet.
const DefaultCampaignPromptTemplate = `Optimize the GPU kernel in the active campaign.

1. Action Fusion loop: the working kernel file in the current directory is pre-staged to the active parent. Use the inline Campaign Snapshot below if present — submit Turn 1 directly without calling Read on the pre-staged kernel first, do NOT call campaign_next at startup, do NOT read workloads.json (runtime tensor values like seqlens are generated at eval time), and do NOT run ad-hoc python test scripts.
2. Screen and score every candidate in ONE call: campaign_submit(path=<kernel>, parent=<id>, edits=[{search, replace}], purpose="quick", auto_promote=true, wait_seconds=240) (or compact SEARCH/REPLACE patch; send changed lines + <=2 context lines, never full-file rewrites on non-root parents). Read inline case_us, t0_warnings, hints, and next_state (parent_id, dominant_bound, saturated_buckets, lagging_cases, synthesis_headroom_pct, team_delta) directly instead of calling campaign_next every turn.
3. Follow dominant_bound & conditional switching laws: wrap every module scalar used inside @triton.jit with tl.constexpr(...); follow the Judge Contract precision probe in the snapshot when choosing single-BF16 vs dual-BF16 (hi+lo) or FP32 matmul operands; slice variable-length / sliding-window blocks dynamically per batch element on-device; before adding any preprocessing pass or extra kernel launch, price extra global-memory scans and launch overhead against the stage ceiling; on >=2 barren turns, preserve verified compute cores and switch operand residency, ownership, or pipeline handoff rather than retuning tile sizes; skip tuning saturated_buckets (>=75% roofline).
4. On-demand toolchain (use when signaled by verdict, hotspot, spill, or engine <hint>; skip speculative calls):
   - Source & preflight: call read_hashlines(path=..., start_line=..., end_line=...) for >120-line symbol outlines and <line>#<hash> anchors; call lint_and_check_patch (supports edits, hashline_edits, param_overrides, autofix=true) or lint(domain="kernel", path=...) before risky multi-hunk rewrites and resolve real t0_warnings (KP44-KP59) before scoring.
   - Compiler, resource & lowered-IR diagnostics (all accept file paths or candidate refs "root", "best", <submission_id>): call diag_compiler(path=...) / diag_ptxas(path=...) on compile errors or resource logs; call diag_resource_diff(candidate_path=..., control_path=...) on register/smem spills or occupancy cliffs; call diag_ir(path=..., control_path=..., intended_family=...) on lowered IR (baseline_ir_path or submission ir_path/parent_ir_path) when schedule/unroll/register edits stall or regress.
   - Profiler: anchor edits on baseline_profile and next_state.hotspot_profile (sub-kernel % share + bottleneck); pass profile=true (optional profile_cases, profiler_backend) on campaign_submit for unexplained slowdowns; use profile_analyze(parse_file=...) on offline profiler reports or candidate refs.
   - Ceiling, sweep & pivot: run campaign_submit(purpose="ablate") (first 12 free) before multi-stage rewrites to bound stage latency; run campaign_sweep(mode="knobs", promote=true) after a zero-spill structural GAIN to tune launch/tile knobs without LLM turns, and campaign_sweep(mode="synthesize", promote=true, wait_seconds=240) when regressed_cases or synthesis_headroom_pct appears; call campaign_restore_parent before pivoting directions.
   - KB, hardware & memory: call kb_search / kb_get(id), hw_get() (this chip's measured limits) / hw_record, or recall(query/id) on arch cliffs or prior failures (notes, episodes, and every past attempt with its source, quick tests included); cite every applied ID (kb:<id>, note:<slug>, ep:<id>, pb-<id>, pair:<n>, exp:<id>) in evidence_refs.
5. Avoid drafting full verbatim kernel code inside thinking; reason through bottlenecks and tile/index math concisely, then emit surgical edits directly in the tool call. Iterate until budget exhaustion; the launcher re-tests the best candidate afterwards.

Rules: only ledger numbers count. Never edit the evaluation adapter, baseline, or campaign directory. Report workflow bugs once via campaign_friction (0 quota).

First turn: follow the First-turn instruction in the Campaign Snapshot below (write a complete device kernel when the parent has none; otherwise pick ONE bottleneck and submit the smallest edit that tests it). Decide from GPU measurements, not long derivations.
If campaign_ MCP tools are missing, use CLI: {worker_bin} campaign next|submit|restore-parent|sweep|result|friction --root {root} --campaign "{campaign}" (plus lint|profile|diag|kb|hw|memory recall).`

// PromptRenderOptions configures policy- and snapshot-aware prompt rendering from one source of truth.
type PromptRenderOptions struct {
	CampaignID        string
	WorkerBin         string
	Root              string
	ToolPolicy        string
	AllowShell        bool
	OversizedSnapshot bool
}

// ToolPolicyGuidance returns the mandatory tool/verifier checklist when policy=="forced", or "" for "on_demand".
func ToolPolicyGuidance(policy string, allowShell bool) string {
	switch strings.ToLower(strings.TrimSpace(policy)) {
	case "", "on_demand":
		return ""
	case "forced":
		profHint := "`campaign_submit(..., profile=true)` / CLI `profile --backend auto`"
		if !allowShell {
			profHint = "`campaign_submit(..., profile=true)`"
		}
		return strings.Join([]string{
			"## Tool & Verifier Policy (FORCED)",
			"- Before your first kernel rewrite, inspect `baseline_profile` (or capture hardware PMU via " + profHint + "), run `diag_ir` on `baseline_ir_path` (or `\"root\"`) when available, and query `kb_search`/`kb_get` or `recall` for target-arch rules (citing every applied ID in `evidence_refs`).",
			"- Run `lint(domain=\"kernel\", path=...)` or `lint_and_check_patch` before risky rewrites, inspect every `t0_warnings` diagnostic (`KP44`–`KP59`) and `hints` item returned by `campaign_submit` / `campaign_next` (or the snapshot), and resolve real pointer-width, barrier, precision, or wave64-lane warnings before scoring.",
			"- Before multi-stage structural rewrites, run one ablation (`campaign_submit(..., purpose=\"ablate\")`) to measure the stage ceiling; after finding a zero-spill winning kernel family, run `campaign_sweep(mode=\"knobs\", promote=true)` (and `diag_resource_diff` on occupancy shifts), and run `campaign_sweep(mode=\"synthesize\", promote=true)` whenever complementary specialists or `regressed_cases` exist.",
		}, "\n")
	default:
		return ""
	}
}

// RenderClaudeSystemPrompt builds the concise Claude system/append-system prompt aligned with ToolPolicy,
// shell availability, and whether the Turn-1 snapshot inlined verbatim source or an oversized symbol outline.
func RenderClaudeSystemPrompt(toolPolicy string, allowShell, oversizedSnapshot bool) string {
	forced := strings.EqualFold(strings.TrimSpace(toolPolicy), "forced")
	var turn1Rule, toolRule string
	switch {
	case forced && oversizedSnapshot:
		turn1Rule = "The pre-staged kernel file in the working directory is synced to the current parent and summarized as a symbol outline in the prompt snapshot — execute the mandatory pre-rewrite checks in Tool & Verifier Policy (FORCED) and read only the target symbol span via read_hashlines or Read before your first kernel rewrite."
		toolRule = "Follow Tool & Verifier Policy (FORCED) with MCP tools:"
	case forced:
		turn1Rule = "The pre-staged kernel file in the working directory is already synced to the current parent and shown verbatim in the prompt snapshot — execute the mandatory pre-rewrite checks in Tool & Verifier Policy (FORCED) before your first kernel rewrite without calling Read on the pre-staged kernel."
		toolRule = "Follow Tool & Verifier Policy (FORCED) with MCP tools:"
	case oversizedSnapshot:
		turn1Rule = "The pre-staged kernel file in the working directory is synced to the current parent and summarized as a symbol outline in the prompt snapshot (>6 KiB) — read only the target editable symbol span via read_hashlines(path=..., start_line=..., end_line=...) or Read, then submit via campaign_submit."
		toolRule = "Call MCP tools on demand when signaled:"
	default:
		turn1Rule = "The pre-staged kernel file in the working directory is already synced to the current parent and shown verbatim in the prompt snapshot — call campaign_submit directly on Turn 1 without calling Read first."
		toolRule = "Call MCP tools on demand when signaled:"
	}
	shellTail := "Shell execution is disabled; campaign_submit compiles, checks correctness, and benchmarks on the GPU."
	if allowShell {
		shellTail = "Do NOT run ad-hoc python/GPU scripts; campaign_submit compiles, checks correctness, and benchmarks on the GPU."
	}
	return "You are an expert GPU kernel optimization engineer. " + turn1Rule +
		" PRIMARY 1-turn Action Fusion path: call campaign_submit(path=<kernel>, parent=<id>, edits=[{search, replace}], purpose=\"quick\", auto_promote=true, wait_seconds=240) (or compact SEARCH/REPLACE patch) directly — send only changed lines + <=2 context lines (mismatches return nearest_snippet; use Edit only if inline edits cannot apply). Avoid drafting full verbatim kernel files inside thinking so output tokens stay available for tool calls. Read inline case_us, t0_warnings (KP44-KP59), hints, and next_state (including team_delta). " +
		toolRule + " read_hashlines, lint/lint_and_check_patch, diag_compiler/diag_resource_diff/diag_ptxas/diag_ir (accepting \"root\", \"best\", or submission IDs), campaign_submit(profile=true), profile_analyze, ablate, campaign_sweep(knobs/synthesize), campaign_restore_parent, kb_search/kb_get, hw_get/hw_record, and recall (cite applied IDs in evidence_refs). " + shellTail
}

func applyPromptPolicyRewrites(tpl string, opts PromptRenderOptions) string {
	forced := strings.EqualFold(strings.TrimSpace(opts.ToolPolicy), "forced")
	switch {
	case forced && opts.OversizedSnapshot:
		tpl = strings.Replace(tpl, turn1OnDemandPhrase, turn1ForcedOversizedPhrase, 1)
		return strings.Replace(tpl, toolchainOnDemandHdr, toolchainForcedHdr, 1)
	case forced:
		tpl = strings.Replace(tpl, turn1OnDemandPhrase, turn1ForcedPhrase, 1)
		return strings.Replace(tpl, toolchainOnDemandHdr, toolchainForcedHdr, 1)
	case opts.OversizedSnapshot:
		return strings.Replace(tpl, turn1OnDemandPhrase, turn1OversizedPhrase, 1)
	default:
		return tpl
	}
}
