package mcp

import (
	"encoding/json"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func (s *Server) toolLint(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Domain   string `json:"domain"`
		Content  string `json:"content"`
		Campaign string `json:"campaign"`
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
		sc, scErr := s.scope(args.Campaign)
		if scErr != nil {
			return wrapToolResult(map[string]any{"error": scErr.Error()}, true)
		}
		rep, err = harness.LintKernelWithRules(s.Verifier, args.Content, sc.LintPolicy, sc.ArchSpec, sc.EvolvedRules)
	case "memory":
		cfg := verify.MemoryLintConfig{}
		sc, scErr := s.scope(args.Campaign)
		if scErr != nil {
			return wrapToolResult(map[string]any{"error": scErr.Error()}, true)
		}
		mem, closeMem, merr := s.memoryFor(sc)
		if merr != nil {
			return wrapToolResult(map[string]any{"error": merr.Error()}, true)
		}
		defer closeMem()
		if mem != nil {
			ids, err := mem.KnownEpisodeIDs()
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
		Stderr   string `json:"stderr"`
		Campaign string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if _, err := s.scope(args.Campaign); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	rep, err := s.Verifier.ParsePtxas(args.Stderr)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	return wrapToolResult(rep, false)
}

func (s *Server) toolDiagCompiler(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Stderr    string `json:"stderr"`
		MaxErrors int    `json:"max_errors"`
		Campaign  string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if _, err := s.scope(args.Campaign); err != nil {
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
		Campaign        string           `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if args.ArchSpec == nil {
		sc, err := s.scope(args.Campaign)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		args.ArchSpec = sc.ArchSpec
	}
	rep, err := s.Verifier.DiffCompilerResources(args.ControlStderr, args.CandidateStderr, args.ArchSpec, args.ThreadsPerBlock, args.GridCTAs)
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
		Campaign       string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if _, err := s.scope(args.Campaign); err != nil {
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
