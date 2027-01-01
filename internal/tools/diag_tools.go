package tools

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func registerDiagTools(reg *Registry, cfg BuiltinConfig) {
	campaignArg := func() map[string]any {
		return map[string]any{"type": "string", "description": "Default: the active campaign."}
	}

	reg.Register(ToolDef{
		Name:        "diag_ptxas",
		Description: "Parse nvcc --ptxas-options=-v output for per-kernel registers, smem, lmem, cmem, and spill bytes from inline stderr, a log file path, or a candidate ref (\"root\", \"best\", <submission_id>).",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"stderr":   map[string]any{"type": "string", "description": "Inline ptxas output (wins over path)."},
				"path":     map[string]any{"type": "string", "description": "Compiler log file path or candidate ref (\"root\", \"best\", <submission_id>)."},
				"campaign": campaignArg(),
			},
		},
	}, func(ctx context.Context, argsRaw json.RawMessage) (any, error) {
		if cfg.Verifier == nil {
			return nil, errors.New("verifier not configured")
		}
		var args struct {
			Stderr   string `json:"stderr"`
			Path     string `json:"path"`
			Campaign string `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		sc, err := cfg.resolveScope(args.Campaign)
		if err != nil {
			return nil, err
		}
		campID := cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)
		stderr, err := cfg.artifactResolver(campID).ResolveCompileLog(ctx, args.Stderr, args.Path, true)
		if err != nil {
			return nil, err
		}
		if strings.TrimSpace(stderr) == "" {
			return nil, errors.New("stderr or path is required")
		}
		return cfg.Verifier.ParsePtxas(stderr)
	})

	reg.Register(ToolDef{
		Name:        "diag_compiler",
		Description: "Compress ptxas/LLVM/HIP/MACA compiler logs into a deduplicated <=15-line error and resource digest from inline stderr, a log file path, or a candidate ref (\"root\", \"best\", <submission_id>).",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"stderr":     map[string]any{"type": "string", "description": "Inline compiler output (wins over path)."},
				"path":       map[string]any{"type": "string", "description": "Compiler log file path or candidate ref (\"root\", \"best\", <submission_id>)."},
				"max_errors": map[string]any{"type": "integer", "default": 8},
				"campaign":   campaignArg(),
			},
		},
	}, func(ctx context.Context, argsRaw json.RawMessage) (any, error) {
		if cfg.Verifier == nil {
			return nil, errors.New("verifier not configured")
		}
		var args struct {
			Stderr    string `json:"stderr"`
			Path      string `json:"path"`
			MaxErrors int    `json:"max_errors"`
			Campaign  string `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		sc, err := cfg.resolveScope(args.Campaign)
		if err != nil {
			return nil, err
		}
		campID := cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)
		stderr, err := cfg.artifactResolver(campID).ResolveCompileLog(ctx, args.Stderr, args.Path, true)
		if err != nil {
			return nil, err
		}
		if strings.TrimSpace(stderr) == "" {
			return nil, errors.New("stderr or path is required")
		}
		return cfg.Verifier.ParseCompilerDiag(stderr, args.MaxErrors)
	})

	reg.Register(ToolDef{
		Name:        "diag_resource_diff",
		Description: "Diff compiler register/smem/spill usage and hardware occupancy between control and candidate logs (pass inline *_stderr or *_path file/candidate refs \"root\", \"best\", <submission_id>; control defaults to \"root\" in an active campaign).",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"control_stderr":    map[string]any{"type": "string", "description": "Inline control/parent compiler log (wins over control_path)."},
				"control_path":      map[string]any{"type": "string", "description": "Control log file path or candidate ref (defaults to \"root\" in an active campaign)."},
				"candidate_stderr":  map[string]any{"type": "string", "description": "Inline candidate compiler log (wins over candidate_path)."},
				"candidate_path":    map[string]any{"type": "string", "description": "Candidate log file path or candidate ref (\"best\" or <submission_id>)."},
				"arch_spec":         map[string]any{"type": "object", "description": "Hardware spec for occupancy (default: the campaign's)."},
				"threads_per_block": map[string]any{"type": "integer"},
				"grid_ctas":         map[string]any{"type": "integer"},
				"campaign":          campaignArg(),
			},
		},
	}, func(ctx context.Context, argsRaw json.RawMessage) (any, error) {
		if cfg.Verifier == nil {
			return nil, errors.New("verifier not configured")
		}
		var args struct {
			ControlStderr   string           `json:"control_stderr"`
			ControlPath     string           `json:"control_path"`
			CandidateStderr string           `json:"candidate_stderr"`
			CandidatePath   string           `json:"candidate_path"`
			ArchSpec        *verify.ArchSpec `json:"arch_spec"`
			ThreadsPerBlock *uint64          `json:"threads_per_block"`
			GridCTAs        *uint64          `json:"grid_ctas"`
			Campaign        string           `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		var sc CampaignScope
		if !(args.ArchSpec != nil && args.Campaign == "" && args.ControlPath == "" && args.CandidatePath == "" && args.ControlStderr != "") {
			var serr error
			sc, serr = cfg.resolveScope(args.Campaign)
			if serr != nil {
				return nil, serr
			}
			if args.ArchSpec == nil {
				args.ArchSpec = sc.ArchSpec
			}
		}
		campID := cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)
		ar := cfg.artifactResolver(campID)
		candStderr, err := ar.ResolveCompileLog(ctx, args.CandidateStderr, args.CandidatePath, false)
		if err != nil {
			return nil, err
		}
		ctrlPath := args.ControlPath
		if strings.TrimSpace(args.ControlStderr) == "" && strings.TrimSpace(ctrlPath) == "" && campID != "" {
			ctrlPath = "root"
		}
		ctrlStderr, err := ar.ResolveCompileLog(ctx, args.ControlStderr, ctrlPath, false)
		if err != nil {
			return nil, err
		}
		if strings.TrimSpace(candStderr) == "" {
			return nil, errors.New("candidate_stderr or candidate_path is required")
		}
		if strings.TrimSpace(ctrlStderr) == "" {
			return nil, errors.New("control_stderr or control_path is required")
		}
		return cfg.Verifier.DiffCompilerResources(ctrlStderr, candStderr, args.ArchSpec, args.ThreadsPerBlock, args.GridCTAs)
	})

	reg.Register(ToolDef{
		Name:        "diag_ir",
		Description: "Diagnose lowered IR/ISA (PTX/LLVM/TTGIR/AMDGCN/SASS/MACA .maca_asm/RISC-V V) for F1-F5 probe opportunities, post-RA WAR/WAW false dependences, and optional contrastive ir_noop diff.",
		Annotations: ReadOnlyToolAnnotations(),
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"path":            map[string]any{"type": "string", "description": "Candidate lowered IR/assembly file, cache dir, or candidate ref (\"root\", \"baseline\", \"best\", <submission_id>)."},
				"ir_text":         map[string]any{"type": "string", "description": "Inline candidate IR/assembly text (wins over path)."},
				"control_path":    map[string]any{"type": "string", "description": "Optional control/parent IR file, cache dir, or candidate ref (\"root\", \"baseline\", \"best\", <submission_id>)."},
				"control_ir":      map[string]any{"type": "string", "description": "Optional inline control/parent IR text for realization diff."},
				"format":          map[string]any{"type": "string", "description": "IR format hint: auto|ptx|llvm|ttgir|amdgcn|sass|maca_asm|riscv-v."},
				"intended_family": map[string]any{"type": "string", "description": "Optional intended transformation family (e.g. interleave, pipeline, tree-reduce, remat, recolor)."},
				"campaign":        campaignArg(),
			},
		},
	}, func(ctx context.Context, argsRaw json.RawMessage) (any, error) {
		if cfg.Verifier == nil {
			return nil, errors.New("verifier not configured")
		}
		var args struct {
			Path           string `json:"path"`
			IRText         string `json:"ir_text"`
			ControlPath    string `json:"control_path"`
			ControlIR      string `json:"control_ir"`
			Format         string `json:"format"`
			IntendedFamily string `json:"intended_family"`
			Campaign       string `json:"campaign"`
		}
		if err := json.Unmarshal(argsRaw, &args); err != nil {
			return nil, err
		}
		sc, err := cfg.resolveScope(args.Campaign)
		if err != nil {
			return nil, err
		}
		campID := cmp.Or(strings.TrimSpace(args.Campaign), sc.CampaignID)
		ar := cfg.artifactResolver(campID)
		args.Format = strings.ToLower(strings.TrimSpace(args.Format))
		candIR, err := ar.ReadIR(ctx, args.IRText, args.Path, args.Format, true)
		if err != nil {
			return nil, err
		}
		ctrlIR, err := ar.ReadIR(ctx, args.ControlIR, args.ControlPath, args.Format, false)
		if err != nil {
			return nil, err
		}
		if strings.TrimSpace(candIR) == "" {
			return nil, errors.New("ir_text or path is required")
		}
		if strings.TrimSpace(ctrlIR) != "" {
			return cfg.Verifier.DiffLoweredIR(ctrlIR, candIR, args.Format, args.IntendedFamily)
		}
		return cfg.Verifier.DiagnoseIR(candIR, args.Format)
	})
}
