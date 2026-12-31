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

func (s *Server) localFileExists(rawPath string) bool {
	resolved, err := s.resolvePath(rawPath)
	if err != nil {
		return false
	}
	_, serr := os.Stat(resolved)
	return serr == nil
}

func (s *Server) shouldLoadReadHashlinesScope(campaignID, inlineSource, rawPath string) bool {
	if strings.TrimSpace(campaignID) != "" {
		return true
	}
	if inlineSource != "" {
		return false
	}
	trimmed := strings.TrimSpace(rawPath)
	return trimmed == "" || (!strings.ContainsAny(trimmed, `/\`) && !s.localFileExists(trimmed))
}

func (s *Server) resolveSharedSource(name, campaignID, inlineSource, rawPath string, defaultToParent bool) (string, string, error) {
	if name != "lint_and_check_patch" && name != "read_hashlines" {
		return inlineSource, "", nil
	}
	return s.resolveSourceInput(campaignID, inlineSource, rawPath, defaultToParent)
}

func (s *Server) resourceDiffScope(campaignArg, ctrlPath, candPath, ctrlStderr string, arch **verify.ArchSpec) (tools.CampaignScope, error) {
	if *arch != nil && campaignArg == "" && ctrlPath == "" && candPath == "" && ctrlStderr != "" {
		return tools.CampaignScope{}, nil
	}
	sc, err := s.scope(campaignArg)
	if err != nil {
		return tools.CampaignScope{}, err
	}
	if *arch == nil {
		*arch = sc.ArchSpec
	}
	return sc, nil
}

// resolveSourceInput resolves inline source text, a virtual candidate reference ("root", "baseline",
// "best", "parent", or submission ID), an allowed workspace file path, or defaults to the active
// campaign's recommended parent source when defaultToParent is true.
func (s *Server) resolveSourceInput(campaignID, inlineText, rawPath string, defaultToParent bool) (text, filePath string, err error) {
	if inlineText != "" {
		if rawPath != "" {
			if resolved, rerr := s.resolveReadPath(rawPath); rerr == nil {
				filePath = resolved
			} else {
				filePath = filepath.Base(rawPath)
			}
		}
		return inlineText, filePath, nil
	}
	trimmed := strings.TrimSpace(rawPath)
	if trimmed != "" {
		if !strings.ContainsAny(trimmed, `/\`) && !s.localFileExists(trimmed) {
			if ar, ok := s.Campaigns.(tools.CampaignArtifactResolver); ok && ar != nil {
				srcPath, srcText, matched, rerr := ar.ResolveCandidateSource(context.Background(), campaignID, trimmed)
				if rerr != nil {
					return "", "", rerr
				}
				if matched {
					return srcText, srcPath, nil
				}
			}
		}
		resolved, rerr := s.resolveReadPath(trimmed)
		if rerr != nil {
			return "", "", rerr
		}
		b, rerr := os.ReadFile(resolved)
		if rerr != nil {
			return "", "", rerr
		}
		return string(b), resolved, nil
	}
	if defaultToParent {
		if ar, ok := s.Campaigns.(tools.CampaignArtifactResolver); ok && ar != nil {
			srcPath, srcText, matched, rerr := ar.ResolveCandidateSource(context.Background(), campaignID, "parent")
			if rerr == nil && matched {
				return srcText, srcPath, nil
			}
		}
	}
	return "", "", nil
}

// resolveCompileLogInput resolves inline compiler stderr, a virtual candidate reference, or a confined log file,
// defaulting to the active campaign's parent when defaultToParent is true and both inlineStderr and rawPath are empty.
func (s *Server) resolveCompileLogInput(campaignID, inlineStderr, rawPath string, defaultToParent bool) (string, error) {
	if strings.TrimSpace(inlineStderr) != "" {
		return inlineStderr, nil
	}
	trimmed := strings.TrimSpace(rawPath)
	if trimmed == "" {
		if !defaultToParent || strings.TrimSpace(campaignID) == "" {
			return "", nil
		}
		trimmed = "parent"
	}
	if !strings.ContainsAny(trimmed, `/\`) && !s.localFileExists(trimmed) {
		if ar, ok := s.Campaigns.(tools.CampaignArtifactResolver); ok && ar != nil {
			logText, matched, rerr := ar.ResolveCandidateCompileLog(context.Background(), campaignID, trimmed)
			if rerr != nil {
				return "", rerr
			}
			if matched {
				return logText, nil
			}
		}
	}
	resolved, err := s.resolveReadPath(trimmed)
	if err != nil {
		return "", err
	}
	b, err := os.ReadFile(resolved)
	return string(b), err
}

// resolveProfileFileInput resolves an offline profiler report path, cache dir, or virtual candidate ref,
// defaulting to the active campaign's parent when rawPath is omitted inside an active campaign.
func (s *Server) resolveProfileFileInput(campaignID, rawPath string) (string, error) {
	trimmed := strings.TrimSpace(rawPath)
	if trimmed == "" {
		if strings.TrimSpace(campaignID) == "" {
			return "", errors.New("parse_file is required")
		}
		trimmed = "parent"
	}
	if !strings.ContainsAny(trimmed, `/\`) && !s.localFileExists(trimmed) {
		if ar, ok := s.Campaigns.(tools.CampaignArtifactResolver); ok && ar != nil {
			profPath, matched, rerr := ar.ResolveCandidateProfilePath(context.Background(), campaignID, trimmed)
			if rerr != nil {
				return "", rerr
			}
			if matched && profPath != "" {
				trimmed = profPath
			}
		}
	}
	resolved, err := s.resolveReadPath(trimmed)
	if err != nil {
		return "", err
	}
	if info, serr := os.Stat(resolved); serr == nil && info.IsDir() {
		best := profiler.BestProfileReportFile(resolved)
		if best == "" {
			return "", fmt.Errorf("no profiler report found under directory %s", resolved)
		}
		return s.resolveReadPath(best)
	}
	return resolved, nil
}

// readConfinedIRFile reads a lowered-code file, the best one of a directory, or a virtual candidate reference
// ("root", "baseline", "best", "parent", or a submission ID). A missing file is looked up by name below its directory.
func (s *Server) readConfinedIRFile(campaignID, rawPath string) (string, error) {
	if !strings.ContainsAny(strings.TrimSpace(rawPath), `/\`) && !s.localFileExists(rawPath) {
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

func cmpNonEmpty(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}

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
		if args.Domain == "kernel" {
			sc, scErr := s.scope(args.Campaign)
			if scErr != nil {
				return wrapToolResult(map[string]any{"error": scErr.Error()}, true)
			}
			resolvedText, _, rerr := s.resolveSourceInput(cmpNonEmpty(args.Campaign, sc.CampaignID), "", args.Path, false)
			if rerr != nil {
				return wrapToolResult(map[string]any{"error": rerr.Error()}, true)
			}
			content = resolvedText
		} else {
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
	}
	switch args.Domain {
	case "kernel":
		sc, scErr := s.scope(args.Campaign)
		if scErr != nil {
			return wrapToolResult(map[string]any{"error": scErr.Error()}, true)
		}
		campID := cmpNonEmpty(args.Campaign, sc.CampaignID)
		if content == "" && campID != "" {
			resolvedText, _, rerr := s.resolveSourceInput(campID, "", "", true)
			if rerr != nil {
				return wrapToolResult(map[string]any{"error": rerr.Error()}, true)
			}
			content = resolvedText
		}
		if strings.TrimSpace(content) == "" {
			return wrapToolResult(map[string]any{"error": "content or path is required"}, true)
		}
		rep, err := harness.LintKernelWithRules(s.Verifier, content, sc.LintPolicy, sc.ArchSpec, sc.EvolvedRules)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, !rep.Passed)
	case "memory", "ledger":
		if strings.TrimSpace(content) == "" {
			return wrapToolResult(map[string]any{"error": "content or path is required"}, true)
		}
		if args.Domain == "ledger" {
			rep, err := s.Verifier.LintLedger(content, 40, 64)
			if err != nil {
				return wrapToolResult(map[string]any{"error": err.Error()}, true)
			}
			return wrapToolResult(rep, !rep.Passed)
		}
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
		rep, err := s.Verifier.LintMemory(content, cfg)
		if err != nil {
			return wrapToolResult(map[string]any{"error": err.Error()}, true)
		}
		return wrapToolResult(rep, !rep.Passed)
	default:
		return wrapToolResult(map[string]any{"error": "unknown lint domain: " + args.Domain}, true)
	}
}
