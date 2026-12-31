package main

import (
	"context"
	"fmt"
	"os"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/codeslice"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func firstNonNilErr(a, b error) error {
	if a != nil {
		return a
	}
	return b
}

func resolveCLIProfileInputs(cctx cliCampaignCtx, hasCamp bool, archSpecFlag, parseFileFlag string) (*verify.ArchSpec, string, error) {
	var campArch *verify.ArchSpec
	if archSpecFlag == "" && hasCamp {
		campArch = cctx.scope.ArchSpec
	}
	if strings.TrimSpace(parseFileFlag) == "" {
		return campArch, parseFileFlag, nil
	}
	resolved, err := resolveCLIProfileParseTarget(cctx, parseFileFlag)
	return campArch, resolved, err
}

func renderOversizedSnapshotOutline(sb *strings.Builder, parentID, fileName, ext, src string) {
	lines := strings.Split(src, "\n")
	totalLines := len(lines)
	exStart, exEnd := 1, min(totalLines, 120)
	fmt.Fprintf(sb, "\nCurrent parent (`%s`, `%s`, %d lines, %d bytes > %d-byte inline threshold) — Symbol Outline:\n",
		parentID, fileName, totalLines, len(src), maxInlineSnapshotSourceBytes)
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

func readCLILintTarget(cctx cliCampaignCtx, sub, target string) (string, error) {
	if b, err := os.ReadFile(target); err == nil {
		return string(b), nil
	} else if sub != "kernel" || cctx.svc == nil {
		return "", err
	}
	_, srcText, matched, rerr := cctx.svc.ResolveCandidateSource(context.Background(), cctx.campaignID, target)
	if rerr != nil {
		return "", rerr
	}
	if matched {
		return srcText, nil
	}
	b, err := os.ReadFile(target)
	return string(b), err
}

func readCLICompileLogInput(cctx cliCampaignCtx, target string) ([]byte, error) {
	if b, err := os.ReadFile(target); err == nil {
		return b, nil
	}
	if cctx.svc != nil {
		logText, matched, err := cctx.svc.ResolveCandidateCompileLog(context.Background(), cctx.campaignID, target)
		if err != nil {
			return nil, err
		}
		if matched {
			return []byte(logText), nil
		}
	}
	return os.ReadFile(target)
}

func readCLIDiagInput(cctx cliCampaignCtx, hasCamp bool, sub, target string) ([]byte, error) {
	switch sub {
	case "ir", "ir-diff":
		readTarget, rerr := resolveCLIDiagIRTarget(cctx, target)
		if rerr != nil {
			observeCLIError(cctx, hasCamp, "diag_ir", rerr)
			return nil, rerr
		}
		return os.ReadFile(readTarget)
	case "ptxas", "compiler":
		b, rerr := readCLICompileLogInput(cctx, target)
		if rerr != nil {
			observeCLIError(cctx, hasCamp, "diag_"+sub, rerr)
			return nil, rerr
		}
		return b, nil
	default:
		return os.ReadFile(target)
	}
}

func resolveCLIDiagIRTarget(cctx cliCampaignCtx, target string) (string, error) {
	if info, err := os.Stat(target); err == nil {
		if info.IsDir() {
			if best := profiler.BestIRFile(target); best != "" {
				return best, nil
			}
			return "", fmt.Errorf("no IR artifact found under directory %s", target)
		}
		return target, nil
	}
	if cctx.svc != nil {
		irPath, matched, err := cctx.svc.ResolveCandidateIRPath(context.Background(), cctx.campaignID, target)
		if err != nil {
			return "", err
		}
		if matched {
			return irPath, nil
		}
	}
	return target, nil
}

func resolveCLIProfileParseTarget(cctx cliCampaignCtx, target string) (string, error) {
	if info, err := os.Stat(target); err == nil {
		if info.IsDir() {
			if best := profiler.BestProfileReportFile(target); best != "" {
				return best, nil
			}
			return "", fmt.Errorf("no profiler report found under directory %s", target)
		}
		return target, nil
	}
	if cctx.svc != nil {
		profPath, matched, err := cctx.svc.ResolveCandidateProfilePath(context.Background(), cctx.campaignID, target)
		if err != nil {
			return "", err
		}
		if matched {
			return profPath, nil
		}
	}
	return target, nil
}
