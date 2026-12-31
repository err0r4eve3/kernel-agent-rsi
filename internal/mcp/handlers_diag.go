package mcp

import (
	"encoding/json"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func (s *Server) toolDiagPtxas(argsRaw json.RawMessage) map[string]any {
	if s.Verifier == nil {
		return wrapToolResult(map[string]any{"error": "verifier not configured"}, true)
	}
	var args struct {
		Stderr   string `json:"stderr"`
		Path     string `json:"path"`
		Campaign string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	sc, err := s.scope(args.Campaign)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	campID := cmpNonEmpty(args.Campaign, sc.CampaignID)
	stderr, err := s.resolveCompileLogInput(campID, args.Stderr, args.Path, true)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if strings.TrimSpace(stderr) == "" {
		return wrapToolResult(map[string]any{"error": "stderr or path is required"}, true)
	}
	rep, err := s.Verifier.ParsePtxas(stderr)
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
		Path      string `json:"path"`
		MaxErrors int    `json:"max_errors"`
		Campaign  string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	sc, err := s.scope(args.Campaign)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	campID := cmpNonEmpty(args.Campaign, sc.CampaignID)
	stderr, err := s.resolveCompileLogInput(campID, args.Stderr, args.Path, true)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if strings.TrimSpace(stderr) == "" {
		return wrapToolResult(map[string]any{"error": "stderr or path is required"}, true)
	}
	rep, err := s.Verifier.ParseCompilerDiag(stderr, args.MaxErrors)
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
		ControlPath     string           `json:"control_path"`
		CandidateStderr string           `json:"candidate_stderr"`
		CandidatePath   string           `json:"candidate_path"`
		ArchSpec        *verify.ArchSpec `json:"arch_spec"`
		ThreadsPerBlock *uint64          `json:"threads_per_block"`
		GridCTAs        *uint64          `json:"grid_ctas"`
		Campaign        string           `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	sc, err := s.resourceDiffScope(args.Campaign, args.ControlPath, args.CandidatePath, args.ControlStderr, &args.ArchSpec)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	campID := cmpNonEmpty(args.Campaign, sc.CampaignID)
	candStderr, err := s.resolveCompileLogInput(campID, args.CandidateStderr, args.CandidatePath, false)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if strings.TrimSpace(candStderr) == "" {
		return wrapToolResult(map[string]any{"error": "candidate_stderr or candidate_path is required"}, true)
	}
	ctrlPath := args.ControlPath
	if strings.TrimSpace(args.ControlStderr) == "" && strings.TrimSpace(ctrlPath) == "" && campID != "" {
		ctrlPath = "root"
	}
	ctrlStderr, err := s.resolveCompileLogInput(campID, args.ControlStderr, ctrlPath, false)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	if strings.TrimSpace(ctrlStderr) == "" {
		return wrapToolResult(map[string]any{"error": "control_stderr or control_path is required"}, true)
	}
	rep, err := s.Verifier.DiffCompilerResources(ctrlStderr, candStderr, args.ArchSpec, args.ThreadsPerBlock, args.GridCTAs)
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
	sc, err := s.scope(args.Campaign)
	if err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	campID := cmpNonEmpty(args.Campaign, sc.CampaignID)
	candPath := strings.TrimSpace(args.Path)
	if args.IRText == "" && candPath == "" && campID != "" {
		candPath = "parent"
	}
	candIR := args.IRText
	if candIR == "" && candPath != "" {
		text, rerr := s.readConfinedIRFile(campID, candPath)
		if rerr != nil {
			return wrapToolResult(map[string]any{"error": rerr.Error()}, true)
		}
		candIR = text
	}
	if strings.TrimSpace(candIR) == "" {
		return wrapToolResult(map[string]any{"error": "ir_text or path is required"}, true)
	}
	ctrlIR := args.ControlIR
	if ctrlIR == "" && strings.TrimSpace(args.ControlPath) != "" {
		text, rerr := s.readConfinedIRFile(campID, args.ControlPath)
		if rerr != nil {
			return wrapToolResult(map[string]any{"error": rerr.Error()}, true)
		}
		ctrlIR = text
	}
	if strings.TrimSpace(ctrlIR) != "" {
		rep, derr := s.Verifier.DiffLoweredIR(ctrlIR, candIR, args.Format, args.IntendedFamily)
		if derr != nil {
			return wrapToolResult(map[string]any{"error": derr.Error()}, true)
		}
		return wrapToolResult(rep, false)
	}
	rep, derr := s.Verifier.DiagnoseIR(candIR, args.Format)
	if derr != nil {
		return wrapToolResult(map[string]any{"error": derr.Error()}, true)
	}
	return wrapToolResult(rep, false)
}
