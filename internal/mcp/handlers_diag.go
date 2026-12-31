package mcp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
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
	if content == "" && args.Path != "" {
		resolved, err := s.resolveReadPath(args.Path)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		b, err := os.ReadFile(resolved)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		content = string(b)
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
		text, err := s.readConfinedIRFile(args.Campaign, args.Path)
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
		text, err := s.readConfinedIRFile(args.Campaign, args.ControlPath)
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

// readConfinedIRFile reads a lowered-code file, the best one of a directory, or a virtual candidate reference
// ("root", "baseline", "best", or a submission ID). A missing file is looked up by name below its directory.
func (s *Server) readConfinedIRFile(campaignID, rawPath string) (string, error) {
	if !strings.ContainsAny(strings.TrimSpace(rawPath), `/\`) {
		if resolvedLocal, lerr := s.resolvePath(rawPath); lerr != nil || func() bool { _, e := os.Stat(resolvedLocal); return e != nil }() {
			if resolver, ok := s.Campaigns.(tools.CampaignIRResolver); ok && resolver != nil {
				irPath, matched, rerr := resolver.ResolveCandidateIRPath(context.Background(), campaignID, rawPath)
				if rerr != nil {
					return "", rerr
				}
				if matched && irPath != "" {
					rawPath = irPath
				}
			}
		}
	}
	resolved, err := s.resolvePath(rawPath)
	if err != nil {
		return "", err
	}
	picked := resolved
	info, statErr := os.Stat(resolved)
	switch {
	case statErr == nil && info.IsDir():
		if picked = profiler.BestIRFile(resolved); picked == "" {
			return "", fmt.Errorf("no IR artifact found under directory %s", resolved)
		}
	case errors.Is(statErr, os.ErrNotExist):
		dir := filepath.Dir(resolved)
		if _, perr := s.resolvePath(dir); perr != nil {
			return "", statErr
		}
		if picked = findFileNamed(dir, filepath.Base(resolved)); picked == "" {
			if other := profiler.BestIRFile(dir); other != "" {
				return "", fmt.Errorf("%w (available IR under %s: %s)", statErr, dir, other)
			}
			return "", statErr
		}
	case statErr != nil:
		return "", statErr
	}
	safe, err := s.resolveReadPath(picked)
	if err != nil {
		return "", err
	}
	b, err := os.ReadFile(safe)
	return string(b), err
}

func findFileNamed(dir, name string) string {
	found, visited := "", 0
	_ = filepath.WalkDir(dir, func(p string, d fs.DirEntry, werr error) error {
		if werr != nil || d.Type()&os.ModeSymlink != 0 {
			return nil
		}
		if visited++; visited > 256 {
			return filepath.SkipAll
		}
		if !d.IsDir() && d.Name() == name {
			found = p
			return filepath.SkipAll
		}
		return nil
	})
	return found
}
