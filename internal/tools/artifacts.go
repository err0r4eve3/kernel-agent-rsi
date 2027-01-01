package tools

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
)

// ArtifactResolver unifies virtual candidate reference lookup ("root", "baseline",
// "best", "parent", or submission IDs), directory IR/profiler discovery, and optional
// root confinement across MCP and CLI tools.
type ArtifactResolver struct {
	Campaigns       CampaignOps
	CampaignID      string
	ResolvePath     func(raw string) (string, error)
	ResolveReadPath func(raw string) (string, error)
}

func (a ArtifactResolver) resolvePath(raw string) (string, error) {
	if a.ResolvePath != nil {
		return a.ResolvePath(raw)
	}
	if strings.TrimSpace(raw) == "" {
		return "", errors.New("path is required")
	}
	return filepath.Abs(raw)
}

func (a ArtifactResolver) resolveReadPath(raw string) (string, error) {
	if a.ResolveReadPath != nil {
		return a.ResolveReadPath(raw)
	}
	abs, err := a.resolvePath(raw)
	if err != nil {
		return "", err
	}
	if _, err := os.Stat(abs); err != nil {
		return "", err
	}
	return abs, nil
}

// LocalFileExists reports whether rawPath resolves to an existing path inside allowed roots.
func (a ArtifactResolver) LocalFileExists(rawPath string) bool {
	resolved, err := a.resolvePath(rawPath)
	if err != nil {
		return false
	}
	_, serr := os.Stat(resolved)
	return serr == nil
}

func (a ArtifactResolver) isVirtualRefCandidate(trimmed string) bool {
	return trimmed != "" && !strings.ContainsAny(trimmed, `/\`) && !a.LocalFileExists(trimmed)
}

// ResolveSource resolves inline source text, a virtual candidate reference, an allowed file path,
// or defaults to the active campaign's parent source when defaultToParent is true.
func (a ArtifactResolver) ResolveSource(ctx context.Context, inlineText, rawPath string, defaultToParent bool) (text, filePath string, err error) {
	if inlineText != "" {
		if rawPath != "" {
			// When a confining ResolvePath is configured (MCP), verify rawPath stays inside allowed roots
			// unless it is a bare single-segment virtual/filename hint.
			if a.ResolvePath != nil && (strings.ContainsAny(rawPath, `/\`) || rawPath == "." || rawPath == "..") {
				resolved, rerr := a.resolvePath(rawPath)
				if rerr != nil {
					return "", "", rerr
				}
				filePath = resolved
			} else if resolved, rerr := a.resolveReadPath(rawPath); rerr == nil {
				filePath = resolved
			} else {
				filePath = filepath.Base(rawPath)
			}
		}
		return inlineText, filePath, nil
	}
	trimmed := strings.TrimSpace(rawPath)
	if trimmed != "" {
		if a.isVirtualRefCandidate(trimmed) {
			if ar, ok := a.Campaigns.(CampaignArtifactResolver); ok && ar != nil {
				srcPath, srcText, matched, rerr := ar.ResolveCandidateSource(ctx, a.CampaignID, trimmed)
				if rerr != nil {
					return "", "", rerr
				}
				if matched {
					return srcText, srcPath, nil
				}
			}
		}
		resolved, rerr := a.resolveReadPath(trimmed)
		if rerr != nil {
			return "", "", rerr
		}
		b, rerr := os.ReadFile(resolved)
		if rerr != nil {
			return "", "", rerr
		}
		return string(b), resolved, nil
	}
	if defaultToParent && strings.TrimSpace(a.CampaignID) != "" {
		if ar, ok := a.Campaigns.(CampaignArtifactResolver); ok && ar != nil {
			srcPath, srcText, matched, rerr := ar.ResolveCandidateSource(ctx, a.CampaignID, "parent")
			if rerr == nil && matched {
				return srcText, srcPath, nil
			}
		}
	}
	return "", "", nil
}

// ResolveCompileLog resolves inline compiler stderr, a virtual candidate reference, or a confined log file.
func (a ArtifactResolver) ResolveCompileLog(ctx context.Context, inlineStderr, rawPath string, defaultToParent bool) (string, error) {
	trimmed := strings.TrimSpace(rawPath)
	if strings.TrimSpace(inlineStderr) != "" {
		if trimmed != "" && a.ResolvePath != nil && !a.isVirtualRefCandidate(trimmed) {
			if _, err := a.resolvePath(trimmed); err != nil {
				return "", err
			}
		}
		return inlineStderr, nil
	}
	if trimmed == "" {
		if !defaultToParent || strings.TrimSpace(a.CampaignID) == "" {
			return "", nil
		}
		trimmed = "parent"
	}
	if a.isVirtualRefCandidate(trimmed) {
		if ar, ok := a.Campaigns.(CampaignArtifactResolver); ok && ar != nil {
			logText, matched, rerr := ar.ResolveCandidateCompileLog(ctx, a.CampaignID, trimmed)
			if rerr != nil {
				return "", rerr
			}
			if matched {
				return logText, nil
			}
		}
	}
	resolved, err := a.resolveReadPath(trimmed)
	if err != nil {
		return "", err
	}
	b, err := os.ReadFile(resolved)
	return string(b), err
}

// ResolveProfileTarget resolves an offline profiler report path, cache dir, or virtual candidate reference.
func (a ArtifactResolver) ResolveProfileTarget(ctx context.Context, rawPath string, defaultToParent bool) (string, error) {
	trimmed := strings.TrimSpace(rawPath)
	if trimmed == "" {
		if !defaultToParent || strings.TrimSpace(a.CampaignID) == "" {
			return "", errors.New("parse_file is required")
		}
		trimmed = "parent"
	}
	if a.isVirtualRefCandidate(trimmed) {
		if ar, ok := a.Campaigns.(CampaignArtifactResolver); ok && ar != nil {
			profPath, matched, rerr := ar.ResolveCandidateProfilePath(ctx, a.CampaignID, trimmed)
			if rerr != nil {
				return "", rerr
			}
			if matched && profPath != "" {
				trimmed = profPath
			}
		}
	}
	resolved, err := a.resolveReadPath(trimmed)
	if err != nil {
		return "", err
	}
	if info, serr := os.Stat(resolved); serr == nil && info.IsDir() {
		best := profiler.BestProfileReportFile(resolved)
		if best == "" {
			return "", fmt.Errorf("no profiler report found under directory %s", resolved)
		}
		return a.resolveReadPath(best)
	}
	return resolved, nil
}

// ReadIR resolves inline IR text, a lowered-code file, the best IR file under a directory,
// or a virtual candidate reference ("root", "baseline", "best", "parent", or submission ID).
// format is the one that the caller asked for, or "auto".
func (a ArtifactResolver) ReadIR(ctx context.Context, inlineIR, rawPath, format string, defaultToParent bool) (string, error) {
	trimmed := strings.TrimSpace(rawPath)
	if inlineIR != "" {
		if trimmed != "" && a.ResolvePath != nil && !a.isVirtualRefCandidate(trimmed) {
			if _, err := a.resolvePath(trimmed); err != nil {
				return "", err
			}
		}
		return inlineIR, nil
	}
	if trimmed == "" {
		if !defaultToParent || strings.TrimSpace(a.CampaignID) == "" {
			return "", nil
		}
		trimmed = "parent"
	}
	if a.isVirtualRefCandidate(trimmed) {
		if resolver, ok := a.Campaigns.(CampaignIRResolver); ok && resolver != nil {
			irPath, matched, rerr := resolver.ResolveCandidateIRPath(ctx, a.CampaignID, trimmed)
			if rerr != nil {
				return "", rerr
			}
			if matched && irPath != "" {
				trimmed = irPath
			}
		}
	}
	resolved, err := a.resolvePath(trimmed)
	if err != nil {
		return "", err
	}
	picked := resolved
	info, statErr := os.Stat(resolved)
	switch {
	case statErr == nil && info.IsDir():
		if picked = profiler.BestIRFile(resolved, format); picked == "" {
			return "", fmt.Errorf("no IR artifact of format %s found under directory %s", cmp.Or(format, "auto"), resolved)
		}
	case errors.Is(statErr, os.ErrNotExist):
		dir := filepath.Dir(resolved)
		if _, perr := a.resolvePath(dir); perr != nil {
			return "", statErr
		}
		if picked = findFileNamed(dir, filepath.Base(resolved)); picked == "" {
			if other := profiler.BestIRFile(dir, format); other != "" {
				return "", fmt.Errorf("%w (available IR under %s: %s)", statErr, dir, other)
			}
			return "", statErr
		}
	case statErr != nil:
		return "", statErr
	}
	safe, err := a.resolveReadPath(picked)
	if err != nil {
		return "", err
	}
	b, err := os.ReadFile(safe)
	return string(b), err
}

func findFileNamed(dir, name string) string {
	found, visited := "", 0
	// best-effort: bounded directory walk for optional IR filename fallback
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

// RenderOversizedSnapshotOutline formats a compact symbol outline + head/tail preview for
// parent kernel sources exceeding maxInlineBytes, guiding agents to read_hashlines spans.
func RenderOversizedSnapshotOutline(sb *strings.Builder, parentID, fileName, ext, src string, maxInlineBytes int) {
	lines := strings.Split(src, "\n")
	totalLines := len(lines)
	exStart, exEnd := 1, min(totalLines, 120)
	fmt.Fprintf(sb, "\nCurrent parent (`%s`, `%s`, %d lines, %d bytes > %d-byte inline threshold) — Symbol Outline:\n",
		parentID, fileName, totalLines, len(src), maxInlineBytes)
	if g, err := codeslice.BuildFromSources(".", map[string]string{fileName: src}); err == nil {
		rep := g.Outline()
		shown := 0
		foundEditable := false
		for _, f := range rep.Files {
			for _, sym := range f.Symbols {
				if !sym.Protected && sym.StartLine > 0 && !foundEditable {
					exStart = sym.StartLine
					exEnd = min(sym.EndLine, sym.StartLine+119)
					foundEditable = true
				}
				if shown >= 32 {
					continue
				}
				tag := ""
				if sym.Protected {
					tag = " [protected]"
				}
				fmt.Fprintf(sb, "  - L%d-L%d %s %s%s\n", sym.StartLine, sym.EndLine, sym.Kind, sym.Name, tag)
				shown++
			}
		}
		if rep.SymbolCount > shown {
			fmt.Fprintf(sb, "  - ... (%d more symbols; inspect via read_hashlines)\n", rep.SymbolCount-shown)
		}
	}
	fmt.Fprintf(sb, "  Next action: call read_hashlines(path=%q, start_line=%d, end_line=%d) to read the target editable symbol with <line>#<hash> anchors before editing.\n",
		"./"+fileName, exStart, exEnd)
	const headN, tailN = 16, 10
	if totalLines <= headN+tailN {
		fmt.Fprintf(sb, "```%s\n%s\n```\n", ext, src)
		return
	}
	headBlock := strings.Join(lines[:headN], "\n")
	tailBlock := strings.Join(lines[totalLines-tailN:], "\n")
	fmt.Fprintf(sb, "Head/tail preview (lines 1..%d and %d..%d):\n```%s\n%s\n# ... (%d lines omitted; read target span via read_hashlines) ...\n%s\n```\n",
		headN, totalLines-tailN+1, totalLines, ext, headBlock, totalLines-headN-tailN, tailBlock)
}
