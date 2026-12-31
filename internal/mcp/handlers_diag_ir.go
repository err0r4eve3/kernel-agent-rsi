package mcp

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
)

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
