package codeslice

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// GroundedSpan anchors a profiler bottleneck or optimization direction to an exact
// editable 1-based line span in source code (STARK arXiv:2510.16996, TritonForge arXiv:2512.09196).
type GroundedSpan struct {
	Symbol    string `json:"symbol"`
	Kind      string `json:"kind"`
	File      string `json:"file"`
	StartLine int    `json:"start_line"`
	EndLine   int    `json:"end_line"`
	Target    string `json:"target"`
	Action    string `json:"action"`
}

type anchorRule struct {
	target   string
	action   string
	patterns []string
	// hostOnly restricts matches to non-kernel host wrapper functions (e.g. implicit glue ops).
	hostOnly bool
	// preferKernel prioritizes kernel/device_fn symbols when matching.
	preferKernel bool
}

var (
	profileKernelLineRe = regexp.MustCompile(`(?m)^(.+?):\s*bottleneck=`)
	profileSrcTagRe     = regexp.MustCompile(`\[src=([^:\]\s]+):(\d+)\]`)
)

// GroundHotspots maps a bottleneck/profile summary to exact non-protected 1-based line spans
// inside sourcePath. It never fails on unparseable files; it returns nil, err only on read error.
func GroundHotspots(sourcePath, bottleneck, profileText string, maxSpans int) ([]GroundedSpan, error) {
	if strings.TrimSpace(sourcePath) == "" {
		return nil, nil
	}
	if maxSpans <= 0 {
		maxSpans = 3
	}
	raw, err := os.ReadFile(sourcePath)
	if err != nil {
		return nil, err
	}
	lines := strings.Split(string(raw), "\n")
	if len(lines) == 0 {
		return nil, nil
	}
	absPath, absErr := filepath.Abs(sourcePath)
	if absErr != nil {
		absPath = filepath.Clean(sourcePath)
	}
	absDir := filepath.Dir(absPath)
	baseName := filepath.Base(absPath)

	g, gerr := buildAnchorGraph(absPath, absDir, string(raw))
	var syms []Symbol
	var protRanges []LineRange
	if gerr == nil && g != nil {
		for _, s := range g.Symbols {
			if sameSourceFile(s.File, absPath, absDir, baseName) {
				syms = append(syms, s)
			}
		}
		for _, pr := range g.protectedRanges {
			if sameSourceFile(pr.File, absPath, absDir, baseName) {
				protRanges = append(protRanges, pr)
			}
		}
	}

	hotspotStart, hotspotEnd, hotspotSym := resolveTargetHotspotRange(g, syms, absPath, absDir, baseName, profileText)

	isProtected := func(lineNo int) bool {
		for _, pr := range protRanges {
			if lineNo >= pr.StartLine && lineNo <= pr.EndLine {
				return true
			}
		}
		return false
	}
	symAt := func(lineNo int) (string, string) {
		bestLen := int(1 << 30)
		name, kind := "<module>", "module"
		for _, s := range syms {
			if lineNo >= s.StartLine && lineNo <= s.EndLine {
				span := s.EndLine - s.StartLine
				if span < bestLen {
					bestLen = span
					name, kind = s.Name, s.Kind
				}
			}
		}
		return name, kind
	}

	sig := strings.ToLower(bottleneck + " " + profileText)
	var rules []anchorRule
	if containsAny(sig, "implicit_glue", ".contiguous", ".to(", "aten::to", "aten::cat", "aten::contiguous", "torch.cat", "copy/cast") {
		rules = append(rules, anchorRule{
			target:   "implicit_glue",
			action:   "eliminate host-side .contiguous()/.to()/cat allocations or pass tensor.stride() directly into the kernel",
			patterns: []string{".contiguous(", ".to(", "torch.cat(", "F.pad("},
			hostOnly: true,
		})
	}
	if containsAny(sig, "register", "spill", "occupancy", "n_regs", "n_spills", "vgpr", "mtreg") {
		rules = append(rules, anchorRule{
			target:       "register_spill_or_occupancy",
			action:       "reduce tile size / num_warps or split live accumulators to cut register pressure and spills",
			patterns:     []string{"@triton.autotune", "triton.Config(", "__launch_bounds__", "num_warps", "BLOCK_M", "BLOCK_N"},
			preferKernel: true,
		})
	}
	if containsAny(sig, "l2", "swizzle", "swizzleperf", "memory", "dram", "gmem_wait", "long_scoreboard", "coalesc") {
		rules = append(rules, anchorRule{
			target:       "l2_swizzle_or_gmem_load",
			action:       "apply 2D GROUP_SIZE_M / XCD (pid % P) swizzling or widen 128-bit coalesced async prefetch loads",
			patterns:     []string{"tl.program_id(", "blockIdx.", "tl.load(", "cp.async"},
			preferKernel: true,
		})
	}
	if containsAny(sig, "shared", "lds", "bank", "barrier", "shmem_wait", "short_scoreboard", "wsm", "bsm") {
		rules = append(rules, anchorRule{
			target:       "shared_mem_or_sync",
			action:       "apply XOR swizzle / +8B padding to clear bank conflicts or trim inner-loop barriers",
			patterns:     []string{"__shared__", "__syncthreads(", "tl.dot(", "tl.debug_barrier(", "s_barrier"},
			preferKernel: true,
		})
	}

	var out []GroundedSpan
	seenKey := map[string]bool{}
	addSpan := func(sp GroundedSpan) {
		if len(out) >= maxSpans {
			return
		}
		key := sp.File + ":" + sp.Target
		if seenKey[key] {
			return
		}
		for _, ex := range out {
			if ex.StartLine == sp.StartLine && ex.EndLine == sp.EndLine {
				return
			}
		}
		seenKey[key] = true
		out = append(out, sp)
	}

	for _, rule := range rules {
		if len(out) >= maxSpans {
			break
		}
		if hotspotStart > 0 && !rule.hostOnly {
			if sp, ok := findRuleSpanInRange(lines, baseName, rule, hotspotStart, hotspotEnd, symAt, isProtected); ok {
				addSpan(sp)
				continue
			}
		}
		if sp, ok := findRuleSpanInRange(lines, baseName, rule, 1, len(lines), symAt, isProtected); ok {
			addSpan(sp)
		}
	}

	// Fallback: anchor the resolved hotspot symbol first, then the primary kernel entry symbol.
	if len(out) == 0 && hotspotStart > 0 {
		name := hotspotSym
		kind := "kernel"
		if name == "" {
			name, kind = symAt(hotspotStart)
		}
		end := hotspotEnd
		if end <= hotspotStart {
			end = min(len(lines), hotspotStart+20)
		} else {
			end = min(end, hotspotStart+20)
		}
		addSpan(GroundedSpan{
			Symbol:    name,
			Kind:      kind,
			File:      baseName,
			StartLine: hotspotStart,
			EndLine:   end,
			Target:    "kernel_entry",
			Action:    "inspect and edit the resolved hotspot kernel span",
		})
	}
	if len(out) == 0 {
		for _, s := range syms {
			if s.Protected || !s.Editable {
				continue
			}
			if s.Kind == "kernel" || s.Kind == "device_fn" {
				end := min(s.EndLine, s.StartLine+20)
				addSpan(GroundedSpan{
					Symbol:    s.Name,
					Kind:      s.Kind,
					File:      baseName,
					StartLine: s.StartLine,
					EndLine:   end,
					Target:    "kernel_entry",
					Action:    "inspect and edit the primary kernel hotspot span",
				})
				if len(out) >= maxSpans {
					break
				}
			}
		}
	}

	return out, nil
}

func buildAnchorGraph(absPath, absDir, src string) (*Graph, error) {
	hasLocalRef := strings.Contains(src, `#include "`) || strings.Contains(src, "from .")
	if hasLocalRef {
		if g := BuildSearchGraph([]string{absDir}); g != nil {
			return g, nil
		}
	}
	return Build(absPath)
}

func sameSourceFile(candidate, absPath, absDir, baseName string) bool {
	if filepath.Clean(candidate) == filepath.Clean(absPath) {
		return true
	}
	if filepath.Base(candidate) == baseName && !filepath.IsAbs(candidate) {
		return true
	}
	return filepath.Clean(filepath.Join(absDir, candidate)) == filepath.Clean(absPath)
}

func resolveTargetHotspotRange(g *Graph, syms []Symbol, absPath, absDir, baseName, profileText string) (start, end int, symName string) {
	if strings.TrimSpace(profileText) == "" {
		return 0, 0, ""
	}
	for _, m := range profileSrcTagRe.FindAllStringSubmatch(profileText, -1) {
		tagFile := strings.TrimSpace(m[1])
		tagLine, _ := strconv.Atoi(m[2])
		if tagLine > 0 && sameSourceFile(tagFile, absPath, absDir, baseName) {
			for _, s := range syms {
				if !s.Protected && s.Editable && tagLine >= s.StartLine && tagLine <= s.EndLine {
					if s.Kind == "embedded_src" {
						return tagLine, min(s.EndLine, tagLine+20), ""
					}
					return s.StartLine, s.EndLine, s.Name
				}
			}
			return tagLine, tagLine + 20, ""
		}
	}
	if g == nil {
		return 0, 0, ""
	}
	for _, m := range profileKernelLineRe.FindAllStringSubmatch(profileText, 4) {
		kname := strings.TrimSpace(m[1])
		res := ResolveKernelSource(ResolveRequest{
			KernelName:  kname,
			CallStack:   nil,
			SearchRoots: []string{absDir},
		}, g)
		if !res.Patchable || res.SourceFile == "" || res.SourceLine <= 0 {
			continue
		}
		if !sameSourceFile(res.SourceFile, absPath, absDir, baseName) {
			continue
		}
		for _, s := range syms {
			if !s.Protected && s.Editable && res.SourceLine >= s.StartLine && res.SourceLine <= s.EndLine {
				if s.Kind == "embedded_src" {
					return res.SourceLine, min(s.EndLine, res.SourceLine+20), res.SourceSymbol
				}
				return s.StartLine, s.EndLine, s.Name
			}
		}
		return res.SourceLine, res.SourceLine + 20, res.SourceSymbol
	}
	return 0, 0, ""
}

func findRuleSpanInRange(
	lines []string,
	fileName string,
	rule anchorRule,
	rangeStart, rangeEnd int,
	symAt func(int) (string, string),
	isProtected func(int) bool,
) (GroundedSpan, bool) {
	if rangeStart < 1 {
		rangeStart = 1
	}
	if rangeEnd > len(lines) {
		rangeEnd = len(lines)
	}
	var best *GroundedSpan
	for lineNo := rangeStart; lineNo <= rangeEnd; lineNo++ {
		rawLine := lines[lineNo-1]
		if isProtected(lineNo) {
			continue
		}
		trimmed := strings.TrimSpace(rawLine)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "//") {
			continue
		}
		matched := false
		for _, p := range rule.patterns {
			if strings.Contains(rawLine, p) {
				matched = true
				break
			}
		}
		if !matched {
			continue
		}
		symName, symKind := symAt(lineNo)
		isKernel := symKind == "kernel" || symKind == "device_fn"
		if rule.hostOnly && isKernel {
			continue
		}
		start := max(1, lineNo-1)
		end := min(len(lines), lineNo+3)
		for isProtected(start) && start < lineNo {
			start++
		}
		for isProtected(end) && end > lineNo {
			end--
		}
		cand := GroundedSpan{
			Symbol:    symName,
			Kind:      symKind,
			File:      fileName,
			StartLine: start,
			EndLine:   end,
			Target:    rule.target,
			Action:    rule.action,
		}
		if rule.preferKernel && isKernel {
			return cand, true
		}
		if best == nil {
			cp := cand
			best = &cp
		}
	}
	if best != nil {
		return *best, true
	}
	return GroundedSpan{}, false
}

func containsAny(s string, subs ...string) bool {
	for _, sub := range subs {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}
