package harness

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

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
// appending brief.md, guardrails.md, memory.md, and optional forced/oversized guidance.
func RenderCampaignPrompt(tree Tree, opts PromptRenderOptions) string {
	tpl := strings.TrimSpace(tree["campaign_prompt.md"])
	if tpl == "" {
		tpl = DefaultCampaignPromptTemplate
	}
	tpl = applyPromptPolicyRewrites(tpl, opts)
	repl := strings.NewReplacer(
		"{campaign}", opts.CampaignID,
		"{worker_bin}", opts.WorkerBin,
		"{root}", opts.Root,
	)
	parts := []string{repl.Replace(tpl)}
	for _, extraKey := range []string{"brief.md", "guardrails.md", "memory.md"} {
		v := strings.TrimSpace(tree[extraKey])
		if v == "" || (extraKey == "brief.md" && v == defaultBriefLine) || (extraKey == "guardrails.md" && v == defaultGuardrailsLine) {
			continue
		}
		parts = append(parts, repl.Replace(v))
	}
	if pol := ToolPolicyGuidance(opts.ToolPolicy, opts.AllowShell); pol != "" {
		parts = append(parts, pol)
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
				if extraStop, ok := hm["Stop"].([]any); ok {
					baseStop = append(baseStop, extraStop...)
				}
				if extraPre, ok := hm["PreToolUse"].([]any); ok {
					basePre = append(basePre, extraPre...)
				}
			}
		}
	}
	return map[string]any{"hooks": map[string]any{"Stop": baseStop, "PreToolUse": basePre}}
}
