package mcp

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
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
		Path     string `json:"path"`
		Campaign string `json:"campaign"`
	}
	if err := json.Unmarshal(argsRaw, &args); err != nil {
		return wrapToolResult(map[string]any{"error": err.Error()}, true)
	}
	content := args.Content
	if args.Path != "" {
		resolved, err := s.resolveReadPath(args.Path)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		if content == "" {
			b, err := os.ReadFile(resolved)
			if err != nil {
				return wrapToolResult(map[string]any{"error": err.Error()}, true)
			}
			content = string(b)
		}
	}
	if strings.TrimSpace(content) == "" {
		return wrapToolResult(map[string]any{"error": "content or path is required"}, true)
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
		rep, err = harness.LintKernelWithRules(s.Verifier, content, sc.LintPolicy, sc.ArchSpec, sc.EvolvedRules)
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
			cfg.CheckKnownEpisodes = true
			cfg.KnownEpisodeIDs = ids
		}
		rep, err = s.Verifier.LintMemory(content, cfg)
	case "ledger":
		rep, err = s.Verifier.LintLedger(content, 40, 64)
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
		text, err := s.readConfinedIRFile(args.Path)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		candIR = text
	}
	if strings.TrimSpace(candIR) == "" {
		return wrapToolResult(map[string]any{"error": "ir_text or path is required"}, true)
	}
	ctrlIR := args.ControlIR
	if ctrlIR == "" && args.ControlPath != "" {
		text, err := s.readConfinedIRFile(args.ControlPath)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		ctrlIR = text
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

func (s *Server) readConfinedIRFile(rawPath string) (string, error) {
	resolved, err := s.resolvePath(rawPath)
	if err != nil {
		return "", err
	}
	info, statErr := os.Stat(resolved)
	if statErr == nil && !info.IsDir() {
		b, rerr := os.ReadFile(resolved)
		if rerr != nil {
			return "", rerr
		}
		return string(b), nil
	}
	wantBase := ""
	searchRoot := resolved
	if statErr != nil {
		if !errors.Is(statErr, os.ErrNotExist) {
			return "", statErr
		}
		wantBase = filepath.Base(resolved)
		searchRoot = filepath.Dir(resolved)
		if _, perr := s.resolvePath(searchRoot); perr != nil {
			return "", statErr
		}
		if pinfo, perr := os.Stat(searchRoot); perr != nil || !pinfo.IsDir() {
			return "", statErr
		}
	}
	var exactMatch, firstIR string
	var candidates []string
	visited := 0
	_ = filepath.WalkDir(searchRoot, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return nil
		}
		if d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		visited++
		if visited > 256 {
			return filepath.SkipAll
		}
		if d.IsDir() {
			return nil
		}
		if wantBase != "" && d.Name() == wantBase {
			exactMatch = p
			return filepath.SkipAll
		}
		if isIRArtifactExt(filepath.Ext(d.Name())) {
			if firstIR == "" {
				firstIR = p
			}
			if len(candidates) < 3 {
				candidates = append(candidates, p)
			}
		}
		return nil
	})
	picked := exactMatch
	if picked == "" && wantBase == "" {
		picked = firstIR
	}
	if picked != "" {
		safePicked, perr := s.resolveReadPath(picked)
		if perr != nil {
			return "", perr
		}
		b, rerr := os.ReadFile(safePicked)
		if rerr != nil {
			return "", rerr
		}
		return string(b), nil
	}
	if len(candidates) > 0 {
		return "", fmt.Errorf("%w (available IR under %s: %s)", statErr, searchRoot, strings.Join(candidates, ", "))
	}
	if statErr != nil {
		return "", statErr
	}
	return "", fmt.Errorf("no IR artifact found under directory %s", resolved)
}

func isIRArtifactExt(ext string) bool {
	switch strings.ToLower(ext) {
	case ".maca_asm", ".dlink-asm", ".amdgcn", ".ptx", ".sass", ".ttgir", ".llir", ".ll", ".s", ".ir":
		return true
	default:
		return false
	}
}
