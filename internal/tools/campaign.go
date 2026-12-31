package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// ParamGrid maps a knob to the values to try. In JSON a value may be a number, a boolean or a string, and one
// value needs no list: models write {"BLOCK":[128,256]} as often as {"BLOCK":["128","256"]}.
type ParamGrid map[string][]string

// UnmarshalJSON implements json.Unmarshaler.
func (g *ParamGrid) UnmarshalJSON(b []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	out := make(ParamGrid, len(raw))
	for k, v := range raw {
		var list []json.RawMessage
		if json.Unmarshal(v, &list) != nil {
			list = []json.RawMessage{v}
		}
		for _, item := range list {
			s, err := scalarText(item)
			if err != nil {
				return fmt.Errorf("params %q: %w", k, err)
			}
			out[k] = append(out[k], s)
		}
	}
	*g = out
	return nil
}

// ParamValues maps a knob to one value, with the same tolerance as ParamGrid.
type ParamValues map[string]string

// UnmarshalJSON implements json.Unmarshaler.
func (p *ParamValues) UnmarshalJSON(b []byte) error {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	out := make(ParamValues, len(raw))
	for k, v := range raw {
		s, err := scalarText(v)
		if err != nil {
			return fmt.Errorf("param_overrides %q: %w", k, err)
		}
		out[k] = s
	}
	*p = out
	return nil
}

func scalarText(raw json.RawMessage) (string, error) {
	t := strings.TrimSpace(string(raw))
	if t == "" || t == "null" || t[0] == '{' || t[0] == '[' {
		return "", fmt.Errorf("value %s must be a string, a number or a boolean", t)
	}
	if t[0] != '"' {
		return t, nil // numbers and booleans keep their own spelling
	}
	var s string
	err := json.Unmarshal(raw, &s)
	return s, err
}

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

// EditOpList accepts either a JSON array of EditOp objects or a stringified JSON array
// (weak models occasionally double-encode the edits array inside tool call arguments).
type EditOpList []patch.EditOp

// UnmarshalJSON implements json.Unmarshaler.
func (l *EditOpList) UnmarshalJSON(b []byte) error {
	trimmed := bytes.TrimSpace(b)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		*l = nil
		return nil
	}
	if trimmed[0] == '"' {
		var s string
		if err := json.Unmarshal(trimmed, &s); err != nil {
			return err
		}
		trimmed = bytes.TrimSpace([]byte(s))
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			*l = nil
			return nil
		}
	}
	var ops []patch.EditOp
	if err := json.Unmarshal(trimmed, &ops); err != nil {
		return err
	}
	*l = EditOpList(ops)
	return nil
}

// CampaignSubmitArgs hands one source file (optionally with fused surgical edits/patch) to the judge.
type CampaignSubmitArgs struct {
	Campaign        string     `json:"campaign,omitempty"`
	Path            string     `json:"path"`
	Parent          string     `json:"parent"`
	Purpose         string     `json:"purpose,omitempty"`
	Family          string     `json:"family,omitempty"`
	Hypothesis      string     `json:"hypothesis,omitempty"`
	EvidenceRefs    []string   `json:"evidence_refs,omitempty"`
	Cases           []int      `json:"cases,omitempty"`
	WaitSeconds     *int       `json:"wait_seconds,omitempty"`
	Friction        string     `json:"friction,omitempty"`
	AutoPromote     bool       `json:"auto_promote,omitempty"`
	Profile         bool       `json:"profile,omitempty"`
	ProfileCases    []int      `json:"profile_cases,omitempty"`
	ProfilerBackend string     `json:"profiler_backend,omitempty"`
	Edits           EditOpList `json:"edits,omitempty"`
	Patch           string     `json:"patch,omitempty"`
}

// ProfilerBackends are the values of profiler_backend.
var ProfilerBackends = []string{"auto", "ncu", "nsys", "mcprofiler", "mctracer", "rocprofv3", "resident"}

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
	Campaign    string    `json:"campaign,omitempty"`
	Mode        string    `json:"mode,omitempty"`       // auto | knobs | synthesize
	Path        string    `json:"path,omitempty"`       // optional candidate source path to sweep
	Parent      string    `json:"parent,omitempty"`     // parent candidate ID or "root"
	Params      ParamGrid `json:"params,omitempty"`     // optional explicit parameter grid
	Candidates  []string  `json:"candidates,omitempty"` // optional candidate/submission IDs for synthesis
	MaxTrials   *int      `json:"max_trials,omitempty"` // max knob trials (default 8, cap 24)
	WaitSeconds *int      `json:"wait_seconds,omitempty"`
	OutPath     string    `json:"out_path,omitempty"` // optional path to write winning source
	Promote     bool      `json:"promote,omitempty"`  // submit winner for full paired T2 score
}

// CampaignRestoreArgs atomically restores a working kernel file to a parent/best/root snapshot (0 quota).
type CampaignRestoreArgs struct {
	Campaign string `json:"campaign,omitempty"`
	Path     string `json:"path"`
	Parent   string `json:"parent,omitempty"` // empty/"best", "root", or archived candidate ID
}

// CampaignOps is the campaign engine. internal/search implements it; MCP and the CLI only call it.
type CampaignOps interface {
	Start(ctx context.Context, a CampaignStartArgs) (any, error)
	Next(ctx context.Context, a CampaignNextArgs) (any, error)
	Submit(ctx context.Context, a CampaignSubmitArgs) (any, error)
	RestoreParent(ctx context.Context, a CampaignRestoreArgs) (any, error)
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

// AttemptQuery selects past submissions. Arch, holdout and ratchet exclusions are those of
// memory recall.
type AttemptQuery struct {
	Query   string
	Options memory.RecallOptions
	Skip    map[string]bool // submissions that memory already holds as episodes
}

// AttemptReader reads the submissions in the campaign ledger of one run root and in the shared dataset. Quick
// tests are only there, because they write no episode.
type AttemptReader interface {
	// SearchAttempts may give hits next to an error, when only some of its sources are readable.
	SearchAttempts(ctx context.Context, q AttemptQuery) ([]memory.RecallHit, error)
	// ReadAttempt gives nil when no submission has the ID or the options hide it.
	ReadAttempt(ctx context.Context, id string, lineOffset, maxLines int, q AttemptQuery) (*memory.MemoryReadResult, error)
}

// CampaignKBScopeProvider is an optional extension implemented by CampaignService so MCP kb_search
// automatically enforces the active campaign's hardware arch, wave width, Q1/Q2 stage, and signal vetoes.
type CampaignKBScopeProvider interface {
	// ActiveKBScope fails like CampaignScopeProvider.ActiveScope.
	ActiveKBScope(ctx context.Context, campaignID string) (kb.SearchOptions, error)
}

// CampaignIRResolver is an optional extension implemented by CampaignService so MCP diag_ir and
// CLI diag ir/ir-diff accept virtual candidate refs ("root", "baseline", "best", or submission IDs)
// in addition to filesystem paths.
type CampaignIRResolver interface {
	ResolveCandidateIRPath(ctx context.Context, campaignID, ref string) (string, bool, error)
}

// CampaignArtifactResolver extends CampaignIRResolver so MCP and CLI lint, patch, compiler/resource
// diagnostic, and offline profiler tools resolve virtual candidate refs ("root", "baseline", "best",
// "parent", or submission IDs) without requiring shell access or raw stderr logs.
type CampaignArtifactResolver interface {
	CampaignIRResolver
	ResolveCandidateSource(ctx context.Context, campaignID, ref string) (sourcePath, sourceText string, matched bool, err error)
	ResolveCandidateCompileLog(ctx context.Context, campaignID, ref string) (compileLog string, matched bool, err error)
	ResolveCandidateProfilePath(ctx context.Context, campaignID, ref string) (profilePath string, matched bool, err error)
}

// CampaignScope is what the judge of one campaign works with. Tools that check a draft or explain a device
// use the same values, so that their answer agrees with the judge.
type CampaignScope struct {
	CampaignID              string
	ArchSpec                *verify.ArchSpec
	CaseSpecs               map[int]verify.CasePhysicsSpec
	CaseWeights             map[int]float64
	ObjectiveMode           string
	Seed                    int
	TimingMode              string
	FlushBytes              int64
	Monitor                 string
	HostMinFreeMemMB        int
	HostMaxRunnableProcs    int
	SkipT0                  bool
	LockKernelSignatures    bool
	ResidentT2              bool
	PairedProcs             int
	PairedSamples           int
	AdaptiveT2              bool
	PromotionRule           string
	GuardrailPct            float64
	GuardrailMaxPairs       int
	T1PruneMaxRegressionPct float64
	T1PruneAuditRate        float64
	OracleConfig            map[string]any
	DeviceIndex             int
	DisableEarlyStop        bool
	AdapterSpec             string
	AdapterCmd              []string
	LintPolicy              *verify.PreflightPolicy
	EvolvedRules            []harness.VerifierRule
	ProtectedPatterns       []string
	MemoryRoot              string
	KBDir                   string
	HardwareDir             string
	TaskName                string
	CampaignDBPath          string
}

// ErrNoCampaign means that the caller named no campaign and none is active, so there are no settings to use.
var ErrNoCampaign = errors.New("start one with campaign_start")

// ErrAmbiguousCampaign means that the caller named no campaign and more than one is active.
var ErrAmbiguousCampaign = errors.New("several campaigns are active")

// CampaignScopeProvider is an optional extension of CampaignOps. "" means the campaign of this server, or
// the only active one. Every error but ErrNoCampaign means that the campaign's settings are unknown.
type CampaignScopeProvider interface {
	ActiveScope(ctx context.Context, campaignID string) (CampaignScope, error)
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
		props["campaign"] = str("Default: the active campaign.")
		out := map[string]any{"type": "object", "properties": props, "additionalProperties": false}
		if len(required) > 0 {
			out["required"] = required
		}
		return out
	}
	var startPaths func(*CampaignStartArgs) error
	var submitPaths func(*CampaignSubmitArgs) error
	var restorePaths func(*CampaignRestoreArgs) error
	var sweepPaths func(*CampaignSweepArgs) error
	if confine != nil {
		startPaths = func(a *CampaignStartArgs) error {
			return confine(&a.Baseline, &a.AdapterSpec, &a.Config, &a.ArchSpec, &a.LintPolicy)
		}
		submitPaths = func(a *CampaignSubmitArgs) error {
			return confine(&a.Path)
		}
		restorePaths = func(a *CampaignRestoreArgs) error { return confine(&a.Path) }
		sweepPaths = func(a *CampaignSweepArgs) error { return confine(&a.Path, &a.OutPath) }
	}

	reg.Register(ToolDef{
		Name:        "campaign_start",
		Description: "Start an optimization campaign. Locks the baseline kernel, the evaluation adapter, the cases and the budget; none of them can change later. Returns the first direction, like campaign_next.",
		Annotations: StateToolAnnotations(false),
		Parameters: object(map[string]any{
			"baseline":         str("Path of the kernel source to beat (default: control_path of the config)."),
			"adapter_spec":     str("Path of the adapter spec that compiles, checks and times a kernel. Omit it when the server already has one."),
			"config":           str("Optional evaluation config, see examples/flash_mla_playbook/optimize-config.slow-llm.json."),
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
		Description: "PRIMARY single-turn edit+eval call (Action Fusion): pass edits or patch to modify path atomically and evaluate on GPU without a separate Edit/Write turn. Refuses mismatched hunks (returns nearest_snippet) or whole-file rewrites of non-root parents at 0 quota. Standalone quick/ablate wait 5s; auto_promote=true, profile=true, or wait_seconds wait up to the server max (90s standalone, 240s managed). Read inline next_state (including team_delta) instead of calling campaign_next every turn.",
		Annotations: StateToolAnnotations(true),
		Parameters: object(map[string]any{
			"path":          str("Working kernel source path; edits or patch are written to it."),
			"parent":        str("Edited candidate ID, or \"root\" for baseline."),
			"purpose":       map[string]any{"type": "string", "enum": []string{"quick", "score", "ablate"}, "description": "quick: fast check + timing (auto-scoped to owned bucket cases when sharded workers run). score (default): full paired T2 judgement. ablate: paired stage-removal ceiling check (first 12 free; wrong output allowed)."},
			"family":        str("Change mechanism family."),
			"hypothesis":    str("One sentence: what gets faster and why."),
			"evidence_refs": map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "The IDs that this edit really applies, as printed: kb:<id>, note:<slug>, ep:<id>, or pb-<id>, pair:<n>, exp:<id> from prior_experience and hints. The result scores these and the items you opened by ID, never what you were only shown."},
			"cases":         ints("Optional case ID subset (quick/ablate only)."),
			"wait_seconds":  num("Seconds to wait (omit for server-configured max wait)."),
			"friction":      str("Optional workflow obstacle encountered."),
			"auto_promote":  flag("On purpose=\"quick\", auto-promote PASS_FASTER to free score in one call."),
			"profile":       flag("Also return a profiler hotspot and lowered-IR diagnosis of the slowest or selected case."),
			"profile_cases": ints("Cases for profile=true (default: the slowest)."),
			"profiler_backend": map[string]any{
				"type":        "string",
				"enum":        ProfilerBackends,
				"description": "Optional profiler backend override.",
			},
			"edits": map[string]any{
				"type":        "array",
				"description": "PREFERRED: minimal edits (changed lines + <=2 context lines).",
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"search", "replace"},
					"properties": map[string]any{
						"search":       str("Exact or uniquely trimmed block to find in path (or parent source snapshot)."),
						"replace":      str("Replacement text."),
						"expect_count": num("Expected match count (default 1)."),
					},
				},
			},
			"patch": str("Alternative to edits: git-conflict SEARCH/REPLACE blocks."),
		}, "path", "parent"),
	}, campaignTool(submitPaths, ops.Submit))

	reg.Register(ToolDef{
		Name:        "campaign_sweep",
		Description: "On-demand zero-LLM knob sweep (BLOCK_*, num_warps, num_stages, maxnreg) and monotonic Python/native per-bucket static router synthesis across verified ledger specialists.",
		Annotations: StateToolAnnotations(false),
		Parameters: object(map[string]any{
			"mode":         map[string]any{"type": "string", "enum": []string{"auto", "knobs", "synthesize"}, "description": "auto (default): sweep knobs then synthesize router. knobs: knob sweep only. synthesize: per-bucket router across ledger specialists."},
			"path":         str("Optional candidate source path (default: parent source)."),
			"parent":       str("Parent candidate ID or \"root\" (default: current best)."),
			"params":       map[string]any{"type": "object", "additionalProperties": map[string]any{"type": "array", "items": map[string]any{"type": []string{"string", "number", "boolean"}}}, "description": "Optional knob grid, e.g. {\"BLOCK\":[128,256]}."},
			"candidates":   map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Optional candidate IDs for synthesis."},
			"max_trials":   num("Max knob trials (default 8, cap 24)."),
			"wait_seconds": num("Wall-clock budget in seconds (omit for server-configured max wait)."),
			"out_path":     str("Optional path to write winning source."),
			"promote":      flag("Auto-submit verified winner for paired T2 scoring."),
		}),
	}, campaignTool(sweepPaths, ops.Sweep))

	reg.Register(ToolDef{
		Name:        "campaign_result",
		Description: "Read a submission, waiting up to the server-configured max wait for completion (reports live phase while running).",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: object(map[string]any{
			"submission":   str("Submission ID (default: latest)."),
			"wait_seconds": num("Wait budget in seconds (omit for server-configured max wait)."),
		}),
	}, campaignTool(nil, ops.Result))

	reg.Register(ToolDef{
		Name:        "campaign_finish",
		Description: "Re-test best candidate on fresh inputs, close campaign, and return confirmed report.",
		Annotations: StateToolAnnotations(true),
		Parameters: object(map[string]any{
			"stop":         flag("Cancel queued/running submissions first."),
			"abandon":      flag("Close without fresh re-test."),
			"wait_seconds": num("Wait budget in seconds (omit for server-configured max wait)."),
		}),
	}, campaignTool(nil, ops.Finish))

	reg.Register(ToolDef{
		Name:        "campaign_restore_parent",
		Description: "Atomically restore the working kernel file to the best/recommended parent, \"root\" baseline, or a specific archived candidate ID before pivoting directions (0 quota).",
		Annotations: StateToolAnnotations(true),
		Parameters: object(map[string]any{
			"path":   str("Editable kernel file path to overwrite atomically."),
			"parent": str("Target snapshot: omit or \"best\" for current best/recommended parent, \"root\" for baseline, or an archived candidate ID."),
		}, "path"),
	}, campaignTool(restorePaths, ops.RestoreParent))

	reg.Register(ToolDef{
		Name:        "campaign_friction",
		Description: "Report a workflow obstacle (misleading error, broken/slow eval step, or legal kernel rejected), even after a workaround. Free (0 quota); returns known assist workarounds.",
		Annotations: StateToolAnnotations(true),
		Parameters: object(map[string]any{
			"kind":       str("Category (" + strings.Join(store.FrictionKinds, " | ") + "; unknown falls back to other)."),
			"pattern":    str("Optional normalized key area.symptom."),
			"text":       str("One checkable sentence describing the symptom."),
			"evidence":   str("Log line, file:line, output or timing."),
			"tried":      str("Optional exact call/action tried."),
			"workaround": str("Optional temporary workaround used."),
			"about":      num("Friction number from a <hint>, if explaining one."),
			"submission": str("Related submission ID, if any."),
		}, "kind", "text", "evidence"),
	}, campaignTool(nil, ops.Friction))
}
