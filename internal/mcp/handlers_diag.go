package mcp

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/bench"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func (s *Server) toolLint(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Domain  string `json:"domain"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	var (
		rep verify.LintReport
		err error
	)
	switch args.Domain {
	case "kernel":
		rep, err = s.Verifier.LintKernel(args.Content, nil)
	case "memory":
		cfg := verify.MemoryLintConfig{}
		if s.Memory != nil {
			ids, err := s.Memory.KnownEpisodeIDs()
			if err != nil {
				return wrapToolResult(map[string]any{"error": err.Error()}, true)
			}
			if len(ids) == 0 {
				cfg.KnownEpisodeIDs = []string{"__empty_store_no_episodes__"}
			} else {
				cfg.KnownEpisodeIDs = ids
			}
		}
		rep, err = s.Verifier.LintMemory(args.Content, cfg)
	case "ledger":
		rep, err = s.Verifier.LintLedger(args.Content, 40, 64)
	default:
		return wrapToolResult(map[string]any{"error": "unknown lint domain: " + args.Domain}, true)
	}
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, !rep.Passed)
}

func (s *Server) toolDiagPtxas(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Stderr string `json:"stderr"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Verifier.ParsePtxas(args.Stderr)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolDiagSanitizer(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Output string `json:"output"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Verifier.ParseSanitizer(args.Output)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, !rep.Passed)
}

func (s *Server) toolDiagCompiler(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Stderr    string `json:"stderr"`
		MaxErrors int    `json:"max_errors"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Verifier.ParseCompilerDiag(args.Stderr, args.MaxErrors)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolDiagResourceDiff(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		ControlStderr   string           `json:"control_stderr"`
		CandidateStderr string           `json:"candidate_stderr"`
		ArchSpec        *verify.ArchSpec `json:"arch_spec"`
		ThreadsPerBlock *uint64          `json:"threads_per_block"`
		GridCTAs        *uint64          `json:"grid_ctas"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Verifier.DiffCompilerResources(args.ControlStderr, args.CandidateStderr, args.ArchSpec, args.ThreadsPerBlock, args.GridCTAs)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolDiagNumerical(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args verify.NumericalDiagRequest
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Verifier.DiagnoseNumerical(args)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolDiagIR(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Path           string `json:"path"`
		IRText         string `json:"ir_text"`
		ControlPath    string `json:"control_path"`
		ControlIR      string `json:"control_ir"`
		Format         string `json:"format"`
		IntendedFamily string `json:"intended_family"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	candIR := args.IRText
	if candIR == "" && args.Path != "" {
		resolved, err := s.resolveReadPath(args.Path)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		b, err := os.ReadFile(resolved)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		candIR = string(b)
	}
	if strings.TrimSpace(candIR) == "" {
		return wrapToolResult(map[string]any{"error": "ir_text or path is required"}, true)
	}
	ctrlIR := args.ControlIR
	if ctrlIR == "" && args.ControlPath != "" {
		resolved, err := s.resolveReadPath(args.ControlPath)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		b, err := os.ReadFile(resolved)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		ctrlIR = string(b)
	}
	if strings.TrimSpace(ctrlIR) != "" {
		rep, err := s.Verifier.DiffLoweredIR(ctrlIR, candIR, args.Format, args.IntendedFamily)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, false)
	}
	rep, err := s.Verifier.DiagnoseIR(candIR, args.Format)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolAmdahlRank(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Ops         []verify.AmdahlOpInput `json:"ops"`
		TraceFile   string                 `json:"trace_file"`
		TotalBudget int                    `json:"total_budget"`
		TopK        int                    `json:"top_k"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	ops := args.Ops
	if strings.TrimSpace(args.TraceFile) != "" {
		safePath, err := s.resolvePath(args.TraceFile)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		loaded, err := bench.LoadAmdahlOps(safePath)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		ops = loaded
	}
	if len(ops) == 0 {
		return wrapToolResult(map[string]any{"error": "either ops or trace_file is required"}, true)
	}
	rep, err := s.Verifier.AmdahlRank(ops)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if args.TotalBudget > 0 {
		plan := bench.AllocateAmdahlBudget(rep, args.TotalBudget, args.TopK)
		return wrapToolResult(map[string]any{
			"total_duration_us": rep.TotalDurationUs,
			"ranked":            rep.Ranked,
			"campaign_plan":     plan,
		}, false)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolAttentionRoofline(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Workload verify.AttentionWorkloadSpec `json:"workload"`
		ArchSpec verify.ArchSpec              `json:"arch_spec"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Verifier.AttentionRoofline(args.Workload, args.ArchSpec)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolRouterFit(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Features       [][]float64 `json:"features"`
		Latencies      [][]float64 `json:"latencies"`
		Budget         int         `json:"budget"`
		Fallback       int         `json:"fallback"`
		Strategy       string      `json:"strategy"`
		VariantIDs     []string    `json:"variant_ids"`
		EmitHeaderPath string      `json:"emit_header_path"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if err := s.confine(&args.EmitHeaderPath); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	budget := args.Budget
	if budget <= 0 && len(args.Latencies) > 0 {
		budget = len(args.Latencies) * len(args.Latencies[0])
	}
	rep, err := s.Verifier.FitRouterReport(args.Features, args.Latencies, budget, args.Fallback, args.Strategy)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if args.EmitHeaderPath != "" {
		if len(args.Features) == 0 || len(args.Features[0]) == 0 {
			return wrapToolResult(map[string]any{"error": "features must be non-empty when emit_header_path is set"}, true)
		}
		nVariants := 0
		if len(args.Latencies) > 0 {
			nVariants = len(args.Latencies[0])
		}
		vids := args.VariantIDs
		if len(vids) == 0 {
			vids = make([]string, nVariants)
			for i := range vids {
				vids[i] = fmt.Sprintf("variant_%d", i)
			}
		} else {
			if nVariants > 0 && len(vids) != nVariants {
				return wrapToolResult(map[string]any{"error": fmt.Sprintf("variant_ids length %d does not match latencies width %d", len(vids), nVariants)}, true)
			}
			for i, vid := range vids {
				if strings.ContainsAny(vid, "\r\n") {
					return wrapToolResult(map[string]any{"error": fmt.Sprintf("variant_ids[%d] must not contain newlines", i)}, true)
				}
			}
		}
		fnames := make([]string, len(args.Features[0]))
		for i := range fnames {
			fnames[i] = fmt.Sprintf("f%d", i)
		}
		hdr := search.RenderDispatchHeader(rep, fnames, vids)
		if werr := os.WriteFile(args.EmitHeaderPath, []byte(hdr), 0o644); werr != nil {
			return wrapToolResult(map[string]any{"error": werr.Error()}, true)
		}
	}
	return wrapToolResult(rep, false)
}
