package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// CampaignStartArgs locks the judge of a new campaign.
type CampaignStartArgs struct {
	Campaign       string `json:"campaign,omitempty"`
	Baseline       string `json:"baseline,omitempty"`
	AdapterSpec    string `json:"adapter_spec,omitempty"`
	Config         string `json:"config,omitempty"`
	Cases          []int  `json:"cases,omitempty"`
	ArchSpec       string `json:"arch_spec,omitempty"`
	LintPolicy     string `json:"lint_policy,omitempty"`
	MaxSubmissions *int64 `json:"max_submissions,omitempty"`
	MaxGPUSeconds  *int64 `json:"max_gpu_seconds,omitempty"`
	MaxWallSeconds *int64 `json:"max_wall_seconds,omitempty"`
}

// CampaignNextArgs asks for the next direction.
type CampaignNextArgs struct {
	Campaign string `json:"campaign,omitempty"`
}

// CampaignSubmitArgs hands one source file to the judge.
type CampaignSubmitArgs struct {
	Campaign     string   `json:"campaign,omitempty"`
	Path         string   `json:"path"`
	Parent       string   `json:"parent"`
	Purpose      string   `json:"purpose,omitempty"`
	Family       string   `json:"family,omitempty"`
	Hypothesis   string   `json:"hypothesis,omitempty"`
	EvidenceRefs []string `json:"evidence_refs,omitempty"`
	Cases        []int    `json:"cases,omitempty"`
	WaitSeconds  *int     `json:"wait_seconds,omitempty"`
	Friction     string   `json:"friction,omitempty"`
	AutoPromote  bool     `json:"auto_promote,omitempty"`
}

// CampaignFrictionArgs reports a problem of the workflow, not of a kernel.
type CampaignFrictionArgs struct {
	Campaign   string `json:"campaign,omitempty"`
	Kind       string `json:"kind"`
	Pattern    string `json:"pattern,omitempty"`
	Text       string `json:"text"`
	Evidence   string `json:"evidence"`
	Tried      string `json:"tried,omitempty"`
	Workaround string `json:"workaround,omitempty"`
	About      int64  `json:"about,omitempty"`
	Submission string `json:"submission,omitempty"`
}

// CampaignResultArgs reads one submission.
type CampaignResultArgs struct {
	Campaign    string `json:"campaign,omitempty"`
	Submission  string `json:"submission,omitempty"`
	WaitSeconds *int   `json:"wait_seconds,omitempty"`
}

// CampaignFinishArgs ends a campaign.
type CampaignFinishArgs struct {
	Campaign    string `json:"campaign,omitempty"`
	Stop        bool   `json:"stop,omitempty"`
	Abandon     bool   `json:"abandon,omitempty"`
	WaitSeconds *int   `json:"wait_seconds,omitempty"`
}

// CampaignSweepArgs runs a zero-LLM hyperparameter sweep and/or Python per-bucket static router synthesis.
type CampaignSweepArgs struct {
	Campaign    string              `json:"campaign,omitempty"`
	Mode        string              `json:"mode,omitempty"`       // auto | knobs | synthesize
	Path        string              `json:"path,omitempty"`       // optional candidate source path to sweep
	Parent      string              `json:"parent,omitempty"`     // parent candidate ID or "root"
	Params      map[string][]string `json:"params,omitempty"`     // optional explicit parameter grid
	Candidates  []string            `json:"candidates,omitempty"` // optional candidate/submission IDs for synthesis
	MaxTrials   *int                `json:"max_trials,omitempty"` // max knob trials (default 8, cap 24)
	WaitSeconds *int                `json:"wait_seconds,omitempty"`
	OutPath     string              `json:"out_path,omitempty"` // optional path to write winning source
	Promote     bool                `json:"promote,omitempty"`  // submit winner for full paired T2 score
}

// CampaignOps is the campaign engine. internal/search implements it; MCP and the CLI only call it.
type CampaignOps interface {
	Start(ctx context.Context, a CampaignStartArgs) (any, error)
	Next(ctx context.Context, a CampaignNextArgs) (any, error)
	Submit(ctx context.Context, a CampaignSubmitArgs) (any, error)
	Sweep(ctx context.Context, a CampaignSweepArgs) (any, error)
	Result(ctx context.Context, a CampaignResultArgs) (any, error)
	Finish(ctx context.Context, a CampaignFinishArgs) (any, error)
	Friction(ctx context.Context, a CampaignFrictionArgs) (any, error)
	// ObserveToolError records an error that a tool gave the agent. It returns a question for the agent, or
	// "" when there is nothing to ask. It never fails: the agent must still see the original error.
	ObserveToolError(ctx context.Context, campaign, tool, message string) string
}

// ContextReadObserver is an optional extension implemented by CampaignService to record read-only
// KB/memory lookups during an active session for automatic white-box attribution.
type ContextReadObserver interface {
	ObserveContextRead(ctx context.Context, tool string, rawArgs json.RawMessage)
}

func campaignTool[A any](confine func(*A) error, call func(context.Context, A) (any, error)) ToolHandler {
	return func(ctx context.Context, raw json.RawMessage) (any, error) {
		var a A
		if len(raw) > 0 {
			// A misspelled argument would otherwise be dropped in silence.
			dec := json.NewDecoder(bytes.NewReader(raw))
			dec.DisallowUnknownFields()
			if err := dec.Decode(&a); err != nil {
				return nil, fmt.Errorf("invalid arguments: %w", err)
			}
		}
		if confine != nil {
			if err := confine(&a); err != nil {
				return nil, err
			}
		}
		return call(ctx, a)
	}
}

// RegisterCampaignTools adds the campaign operations. confine, when set, checks and resolves the
// path arguments before a call.
func RegisterCampaignTools(reg *Registry, ops CampaignOps, confine func(paths ...*string) error) {
	str := func(desc string) map[string]any { return map[string]any{"type": "string", "description": desc} }
	num := func(desc string) map[string]any {
		return map[string]any{"type": "integer", "minimum": 0, "description": desc}
	}
	flag := func(desc string) map[string]any { return map[string]any{"type": "boolean", "description": desc} }
	ints := func(desc string) map[string]any {
		return map[string]any{"type": "array", "items": map[string]any{"type": "integer"}, "description": desc}
	}
	object := func(props map[string]any, required ...string) map[string]any {
		props["campaign"] = str("Campaign ID. Omit it when only one campaign is active.")
		out := map[string]any{"type": "object", "properties": props, "additionalProperties": false}
		if len(required) > 0 {
			out["required"] = required
		}
		return out
	}
	var startPaths func(*CampaignStartArgs) error
	var submitPaths func(*CampaignSubmitArgs) error
	var sweepPaths func(*CampaignSweepArgs) error
	if confine != nil {
		startPaths = func(a *CampaignStartArgs) error {
			return confine(&a.Baseline, &a.AdapterSpec, &a.Config, &a.ArchSpec, &a.LintPolicy)
		}
		submitPaths = func(a *CampaignSubmitArgs) error { return confine(&a.Path) }
		sweepPaths = func(a *CampaignSweepArgs) error { return confine(&a.Path, &a.OutPath) }
	}

	reg.Register(ToolDef{
		Name:        "campaign_start",
		Description: "Start an optimization campaign. Locks the baseline kernel, the evaluation adapter, the cases and the budget; none of them can change later. Returns the first direction, like campaign_next.",
		Annotations: StateToolAnnotations(false),
		Parameters: object(map[string]any{
			"baseline":         str("Path of the kernel source to beat (default: control_path of the config)."),
			"adapter_spec":     str("Path of the adapter spec that compiles, checks and times a kernel. Omit it when the server already has one."),
			"config":           str("Optional evaluation config, in the format of optimize --config."),
			"cases":            ints("Case IDs to optimize (default: the config's cases)."),
			"arch_spec":        str("Optional hardware spec JSON path."),
			"lint_policy":      str("Optional lint policy JSON path."),
			"max_submissions":  num("Submission budget. Omit for no limit."),
			"max_gpu_seconds":  num("Evaluation time budget in seconds. Omit for no limit."),
			"max_wall_seconds": num("Wall-clock budget in seconds from the start. Omit for no limit."),
		}),
	}, campaignTool(startPaths, ops.Start))

	reg.Register(ToolDef{
		Name:        "campaign_next",
		Description: "Get the suggested parent source, direction and target cases, together with real input statistics, refuted directions, recent results and the remaining budget. A suggestion only: you may build on any earlier candidate.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters:  object(map[string]any{}),
	}, campaignTool(nil, ops.Next))

	reg.Register(ToolDef{
		Name:        "campaign_submit",
		Description: "Submit a kernel source file for evaluation. Server-directed timing: quick and ablate wait up to 5 seconds so fast checks return a completed verdict in one call; score returns a submission ID at once while evaluation continues in the background and survives your session. Pass wait_seconds to override. The engine keeps its own copy, so you may go on editing the file.",
		Annotations: StateToolAnnotations(true),
		Parameters: object(map[string]any{
			"path":          str("Path of the complete kernel source."),
			"parent":        str("ID of the candidate you edited (campaign_next shows it), or \"root\" for the baseline."),
			"purpose":       map[string]any{"type": "string", "enum": []string{"quick", "score", "ablate"}, "description": "quick: short check and timing against parent and baseline. score (default): full judgement, the only way to become the champion. ablate: time a kernel with a stage removed, in alternating pairs with its parent; the first 12 cost no submission, a wrong result is allowed, and the time saved is the most that optimizing this stage can gain."},
			"family":        str("Direction of the change, for example one of the families in campaign_next."),
			"hypothesis":    str("One sentence: what should get faster, and why."),
			"evidence_refs": map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Optional KB card IDs or playbook bullet IDs (e.g. pb-...) that motivated this change, for white-box attribution."},
			"cases":         ints("quick and ablate only: a subset of the case IDs."),
			"wait_seconds":  num("Optional seconds to wait for completion, at most 90. Omit for server-directed mode (quick/ablate wait up to 5s; score returns immediately)."),
			"friction":      str("Optional: what in the workflow slowed you down or made you work around it, for example a slow loader or a misleading error. campaign_friction takes the same report with evidence at any time."),
			"auto_promote":  flag("When true on purpose=\"quick\", automatically promote a winning candidate to free purpose=\"score\" (0 extra quota) in the same call."),
		}, "path", "parent"),
	}, campaignTool(submitPaths, ops.Submit))

	reg.Register(ToolDef{
		Name:        "campaign_sweep",
		Description: "Zero-LLM compile hyperparameter sweep and Python per-bucket static router synthesis. Discovers or sweeps discrete knobs (BLOCK_*, num_warps, num_stages, maxnreg) across shape buckets and/or synthesizes a single T0-clean, full-shape-verified Python dispatcher routing each shape bucket to the fastest verified Triton kernel in the campaign ledger.",
		Annotations: StateToolAnnotations(false),
		Parameters: object(map[string]any{
			"mode":         map[string]any{"type": "string", "enum": []string{"auto", "knobs", "synthesize"}, "description": "auto (default): sweep knobs then synthesize per-bucket router if specialists diverge across shape buckets. knobs: knob sweep only. synthesize: synthesize Python per-bucket static router across ledger candidates."},
			"path":         str("Optional path of the candidate source file to sweep (default: parent's source)."),
			"parent":       str("Parent candidate ID or \"root\" (default: current best candidate)."),
			"params":       map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "array", "items": map[string]any{"type": "string"}}, "description": "Optional explicit knob grid, e.g. {\"BLOCK\":[\"128\",\"256\"],\"num_warps\":[\"4\",\"8\"]}."},
			"candidates":   map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Optional candidate or submission IDs to include in per-bucket synthesis."},
			"max_trials":   num("Maximum knob combinations to screen (default 8, max 24)."),
			"wait_seconds": num("Optional wall-clock budget in seconds for sweep trials, at most 90 (default 90, returning best partial winner before MCP timeout)."),
			"out_path":     str("Optional file path where the winning swept or synthesized source will be written."),
			"promote":      flag("When true, automatically submit the verified winner for official paired T2 scoring."),
		}),
	}, campaignTool(sweepPaths, ops.Sweep))

	reg.Register(ToolDef{
		Name:        "campaign_result",
		Description: "Read a submission, waiting up to 90 seconds for it to finish (reporting live phase and elapsed_sec while running). Call it again while the state is queued or running.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: object(map[string]any{
			"submission":   str("Submission ID (default: the latest one)."),
			"wait_seconds": num("How long to wait, at most 90 (default 90)."),
		}),
	}, campaignTool(nil, ops.Result))

	reg.Register(ToolDef{
		Name:        "campaign_finish",
		Description: "Re-test the best candidate with fresh inputs, then close the campaign and return the report. Call it again until the state is closed. Only the gain in this report counts.",
		Annotations: StateToolAnnotations(true),
		Parameters: object(map[string]any{
			"stop":         flag("Cancel submissions that are still waiting or running first."),
			"abandon":      flag("Close without the re-test. The report then has no champion."),
			"wait_seconds": num("How long to wait for pending evaluations or the fresh re-test, at most 90 (default 90)."),
		}),
	}, campaignTool(nil, ops.Finish))

	reg.Register(ToolDef{
		Name:        "campaign_friction",
		Description: "You SHOULD call this non-blocking tool whenever you encounter a workflow obstacle (a misleading error, a slow or broken evaluation step, a missing capability, contradictory instructions, or a check that rejects a legal kernel), even if you already worked around it. Free: it costs no submission, unknown kinds never fail validation, and known issues return an immediate assist workaround. Do not report faults of your own kernel.",
		Annotations: StateToolAnnotations(true),
		Parameters: object(map[string]any{
			"kind":       str("Category (" + strings.Join(store.FrictionKinds, " | ") + "; unknown values fall back to other automatically)."),
			"pattern":    str("Optional normalized two-level pattern key area.symptom (e.g. eval.slow-loader, no file names or line numbers)."),
			"text":       str("One sentence describing the observable symptom, as a checkable fact."),
			"evidence":   str("Where it shows: a log line, file:line, command output or timing."),
			"tried":      str("Optional: the exact call or action you tried before hitting the obstacle (what_i_tried)."),
			"workaround": str("Optional: any temporary workaround you used, even if it succeeded."),
			"about":      num("Friction number from a <hint>, when this explains it."),
			"submission": str("Submission ID it concerns, if any."),
		}, "kind", "text", "evidence"),
	}, campaignTool(nil, ops.Friction))
}
