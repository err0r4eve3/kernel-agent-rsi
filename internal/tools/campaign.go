package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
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
	Campaign    string `json:"campaign,omitempty"`
	Path        string `json:"path"`
	Parent      string `json:"parent"`
	Purpose     string `json:"purpose,omitempty"`
	Family      string `json:"family,omitempty"`
	Hypothesis  string `json:"hypothesis,omitempty"`
	Cases       []int  `json:"cases,omitempty"`
	WaitSeconds *int   `json:"wait_seconds,omitempty"`
}

// CampaignResultArgs reads one submission.
type CampaignResultArgs struct {
	Campaign    string `json:"campaign,omitempty"`
	Submission  string `json:"submission,omitempty"`
	WaitSeconds *int   `json:"wait_seconds,omitempty"`
}

// CampaignFinishArgs ends a campaign.
type CampaignFinishArgs struct {
	Campaign string `json:"campaign,omitempty"`
	Stop     bool   `json:"stop,omitempty"`
	Abandon  bool   `json:"abandon,omitempty"`
}

// CampaignOps is the campaign engine. internal/search implements it; MCP and the CLI only call it.
type CampaignOps interface {
	Start(ctx context.Context, a CampaignStartArgs) (any, error)
	Next(ctx context.Context, a CampaignNextArgs) (any, error)
	Submit(ctx context.Context, a CampaignSubmitArgs) (any, error)
	Result(ctx context.Context, a CampaignResultArgs) (any, error)
	Finish(ctx context.Context, a CampaignFinishArgs) (any, error)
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

// RegisterCampaignTools adds the five campaign operations. confine, when set, checks and resolves the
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
	if confine != nil {
		startPaths = func(a *CampaignStartArgs) error {
			return confine(&a.Baseline, &a.AdapterSpec, &a.Config, &a.ArchSpec, &a.LintPolicy)
		}
		submitPaths = func(a *CampaignSubmitArgs) error { return confine(&a.Path) }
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
			"path":         str("Path of the complete kernel source."),
			"parent":       str("ID of the candidate you edited (campaign_next shows it), or \"root\" for the baseline."),
			"purpose":      map[string]any{"type": "string", "enum": []string{"quick", "score", "ablate"}, "description": "quick: short check and timing against parent and baseline. score (default): full judgement, the only way to become the champion. ablate: time a kernel with a stage removed; a wrong result is allowed, and the time saved is the most that optimizing this stage can gain."},
			"family":       str("Direction of the change, for example one of the families in campaign_next."),
			"hypothesis":   str("One sentence: what should get faster, and why."),
			"cases":        ints("quick and ablate only: a subset of the case IDs."),
			"wait_seconds": num("Optional seconds to wait for completion, at most 25. Omit for server-directed mode (quick/ablate wait up to 5s; score returns immediately)."),
		}, "path", "parent"),
	}, campaignTool(submitPaths, ops.Submit))

	reg.Register(ToolDef{
		Name:        "campaign_result",
		Description: "Read a submission, waiting up to 25 seconds for it to finish. Call it again while the state is queued or running.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: object(map[string]any{
			"submission":   str("Submission ID (default: the latest one)."),
			"wait_seconds": num("How long to wait, at most 25 (default 25)."),
		}),
	}, campaignTool(nil, ops.Result))

	reg.Register(ToolDef{
		Name:        "campaign_finish",
		Description: "Re-test the best candidate with fresh inputs, then close the campaign and return the report. Call it again until the state is closed. Only the gain in this report counts.",
		Annotations: StateToolAnnotations(true),
		Parameters: object(map[string]any{
			"stop":    flag("Cancel submissions that are still waiting or running first."),
			"abandon": flag("Close without the re-test. The report then has no champion."),
		}),
	}, campaignTool(nil, ops.Finish))
}
