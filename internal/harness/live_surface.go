package harness

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// DefaultCampaignPromptTemplate is the canonical launcher prompt consumed by campaign run
// when no evolved campaign_prompt.md override has been promoted to LiveDir yet.
const DefaultCampaignPromptTemplate = `Optimize the GPU kernel of campaign "{campaign}".

1. Edit the pre-staged kernel file in the current directory directly using surgical Edit hunks (avoid full-file Write once the file exists). Use the inline Campaign Snapshot below if present — submit Turn 1 directly without calling Read on the pre-staged kernel first, do NOT call campaign_next at startup, do NOT read workloads.json (runtime tensor values like seqlens are generated at eval time), and do NOT run ad-hoc python test scripts.
2. Screen and score every candidate in ONE call: campaign_submit(purpose="quick", auto_promote=true, wait_seconds=240) — you may pass edits=[{search, replace}] (or patch) inline to fuse surgical edit + evaluation in a single turn. Read its inline case_us, t0_warnings, hints, and next_state (parent_id, dominant_bound, saturated_buckets, lagging_cases, synthesis_headroom_pct, team_delta) directly — do NOT call campaign_next after every submission or Read full_report_path.
3. Follow dominant_bound & conditional switching laws: wrap every module scalar used inside @triton.jit with tl.constexpr(...); use single-BF16 tl.dot with FP32 accumulators on D<=256 attention (NEVER split hi+lo residuals unless FAIL_CHECK precision fails); slice variable-length / sliding-window blocks dynamically per batch element on-device; before introducing any preprocessing pass or extra kernel launch, price both extra global-memory scans and launch overhead against the stage ceiling; on >=2 barren turns, preserve verified compute cores and switch operand residency, ownership, or pipeline handoff rather than retuning tile sizes; skip tuning saturated_buckets (>=75% roofline) and use campaign_sweep(mode="synthesize", promote=true, wait_seconds=240) when complementary specialists emerge.
4. On-demand toolchain (use only when signaled; never burn turns on speculative calls):
   - Verifier & compiler/IR: review every t0_warnings item (KP44-KP59) and engine hint; call lint(domain="kernel", path=...) or lint_and_check_patch before risky rewrites; call diag_compiler / diag_resource_diff / diag_ptxas on compile failures or register spills; call diag_ir(path=..., control_path=...) on lowered IR (e.g. baseline_ir_path or submission ir_path/parent_ir_path) when a schedule/unroll/register edit yields no gain or slows down.
   - Profiler: anchor edits on baseline_profile and next_state.hotspot_profile (sub-kernel % share + bottleneck); pass profile=true (with optional profile_cases, profiler_backend) on campaign_submit when diagnosing an unexplained slowdown; use profile_analyze only for offline profiler report files.
   - Ceiling, sweep & pivot: run campaign_submit(purpose="ablate") (first 12 free) before complex multi-stage rewrites to bound stage latency; run campaign_sweep(mode="knobs", promote=true) after finding a winning structure and mode="synthesize" when regressed_cases or synthesis_headroom_pct appears; call campaign_restore_parent before pivoting directions.
   - KB, hardware & memory: call kb_search / kb_get(id), hw_get(arch=...) / hw_record, or recall(query/id) when hitting arch cliffs or prior failures; cite every ID you actually apply (kb:<id>, note:<slug>, ep:<id>, pb-<id>, pair:<n>, exp:<id>) in evidence_refs.
5. Avoid drafting full verbatim kernel code inside thinking; reason through bottlenecks and tile/index math as needed, then write code directly in the tool call. Iterate surgical edits until the budget is exhausted. Do not finish the campaign: the launcher re-tests the best candidate afterwards.

Rules: only ledger numbers count. Never edit the evaluation adapter, baseline, or campaign directory. Report workflow bugs once via campaign_friction (0 quota).
If campaign_ MCP tools are missing, use CLI: {worker_bin} campaign next|submit|restore-parent|sweep|result|friction --root {root} --campaign "{campaign}" (plus lint|profile|diag|kb|hw|memory recall).

First turn: pick ONE bottleneck and submit the smallest edit that tests it. You do not need the final design now: each submission returns measured per-case times within about a minute, and you have several turns to build on them. Decide from measurements, not from long derivations.`

// HintPolicy governs active weak-model guardrails inside CampaignService (hint_policy.json).
type HintPolicy struct {
	MaxFailedRepairs     int     `json:"max_failed_repairs"`
	MicroCardMaxBytes    int     `json:"micro_card_max_bytes"`
	SynthHeadroomPct     float64 `json:"synth_headroom_pct"`
	EnableStuckBreaker   bool    `json:"enable_stuck_breaker"`
	StagnationPivotTurns int     `json:"stagnation_pivot_turns"`
}

// DefaultHintPolicy returns bounded operational defaults for weak-model campaigns.
func DefaultHintPolicy() HintPolicy {
	return HintPolicy{
		MaxFailedRepairs:     3,
		MicroCardMaxBytes:    320,
		SynthHeadroomPct:     1.5,
		EnableStuckBreaker:   true,
		StagnationPivotTurns: 2,
	}
}

func parseHintPolicyJSON(raw string) (HintPolicy, error) {
	pol := DefaultHintPolicy()
	if strings.TrimSpace(raw) == "" {
		return pol, nil
	}
	dec := json.NewDecoder(bytes.NewReader([]byte(raw)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&pol); err != nil {
		return pol, err
	}
	if pol.MaxFailedRepairs < 1 || pol.MaxFailedRepairs > 12 {
		return pol, fmt.Errorf("max_failed_repairs %d out of range [1, 12]", pol.MaxFailedRepairs)
	}
	if pol.MicroCardMaxBytes < 64 || pol.MicroCardMaxBytes > 2048 {
		return pol, fmt.Errorf("micro_card_max_bytes %d out of range [64, 2048]", pol.MicroCardMaxBytes)
	}
	if pol.SynthHeadroomPct < 0 || pol.SynthHeadroomPct > 50 {
		return pol, fmt.Errorf("synth_headroom_pct %.2f out of range [0, 50]", pol.SynthHeadroomPct)
	}
	if pol.StagnationPivotTurns < 1 || pol.StagnationPivotTurns > 12 {
		return pol, fmt.Errorf("stagnation_pivot_turns %d out of range [1, 12]", pol.StagnationPivotTurns)
	}
	return pol, nil
}

// LiveHarnessDir returns the canonical directory under KARSI_ROOT where promoted harness surfaces live.
func LiveHarnessDir(root string) string {
	return filepath.Join(store.RSIDir(root), "live_harness")
}

// HintPolicyFile is the canonical relative filename inside SurfaceSpec for HintPolicy JSON.
const HintPolicyFile = "hint_policy.json"

// LoadLiveSurface loads the promoted harness tree from liveDir overlaid onto DefaultKernelSurfaceSpec
// defaults, returning both the active Tree and parsed HintPolicy.
func LoadLiveSurface(liveDir string) (Tree, HintPolicy) {
	spec := DefaultKernelSurfaceSpec()
	tree := loadOrDefaultBaseTree(liveDir, spec)
	pol := DefaultHintPolicy()
	if raw := strings.TrimSpace(tree[HintPolicyFile]); raw != "" {
		if parsed, err := parseHintPolicyJSON(raw); err == nil {
			pol = parsed
		}
	}
	return tree, pol
}

// RenderCampaignPrompt renders the active launcher prompt from the live harness surface tree,
// appending brief.md, guardrails.md, and memory.md so every AlwaysOn file governs campaign run.
func RenderCampaignPrompt(tree Tree, campaignID, workerBin, root string) string {
	tpl := strings.TrimSpace(tree["campaign_prompt.md"])
	if tpl == "" {
		tpl = DefaultCampaignPromptTemplate
	}
	repl := strings.NewReplacer(
		"{campaign}", campaignID,
		"{worker_bin}", workerBin,
		"{root}", root,
	)
	var parts []string
	parts = append(parts, repl.Replace(tpl))
	for _, extraKey := range []string{"brief.md", "guardrails.md", "memory.md"} {
		v := strings.TrimSpace(tree[extraKey])
		if v == "" {
			continue
		}
		// Skip default boilerplate lines already covered in DefaultCampaignPromptTemplate unless customized.
		if extraKey == "brief.md" && v == defaultBriefLine {
			continue
		}
		if extraKey == "guardrails.md" && v == defaultGuardrailsLine {
			continue
		}
		parts = append(parts, repl.Replace(v))
	}
	return strings.Join(parts, "\n\n") + "\n"
}

// LoadSurfaceHooks merges optional Stop and PreToolUse hooks declared in tree["hooks.json"]
// with the mandatory launcher Stop hook and workspace file-sandbox PreToolUse hook.
func LoadSurfaceHooks(tree Tree, defaultStopHook string) map[string]any {
	baseStop := []any{
		map[string]any{"hooks": []any{map[string]any{"type": "command", "command": defaultStopHook, "timeout": 30}}},
	}
	basePre := []any{
		map[string]any{
			"matcher": "Read|Edit|Write|MultiEdit|Glob|Grep",
			"hooks":   []any{map[string]any{"type": "command", "command": defaultStopHook, "timeout": 10}},
		},
	}
	raw := strings.TrimSpace(tree["hooks.json"])
	if raw != "" {
		var doc map[string]any
		if json.Unmarshal([]byte(raw), &doc) == nil {
			if hm, ok := doc["hooks"].(map[string]any); ok {
				if extraStop, ok := hm["Stop"].([]any); ok && len(extraStop) > 0 {
					baseStop = append(baseStop, extraStop...)
				}
				if extraPre, ok := hm["PreToolUse"].([]any); ok && len(extraPre) > 0 {
					basePre = append(basePre, extraPre...)
				}
			}
		}
	}
	return map[string]any{"hooks": map[string]any{"Stop": baseStop, "PreToolUse": basePre}}
}
