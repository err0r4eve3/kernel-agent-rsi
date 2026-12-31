package main

import (
	"context"
	"os"
	"strings"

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
	resolved, err := cctx.artifactResolver().ResolveProfileTarget(context.Background(), parseFileFlag, false)
	return campArch, resolved, err
}

func readCLILintTarget(cctx cliCampaignCtx, sub, target string) (string, error) {
	if sub == "kernel" {
		src, _, err := cctx.artifactResolver().ResolveSource(context.Background(), "", target, false)
		return src, err
	}
	b, err := os.ReadFile(target)
	return string(b), err
}

func readCLICompileLogInput(cctx cliCampaignCtx, target string) ([]byte, error) {
	text, err := cctx.artifactResolver().ResolveCompileLog(context.Background(), "", target, false)
	if err != nil {
		return nil, err
	}
	return []byte(text), nil
}

func readCLIDiagInput(cctx cliCampaignCtx, hasCamp bool, sub, target string) ([]byte, error) {
	switch sub {
	case "ir", "ir-diff":
		text, rerr := cctx.artifactResolver().ReadIR(context.Background(), "", target, false)
		if rerr != nil {
			observeCLIError(cctx, hasCamp, "diag_ir", rerr)
			return nil, rerr
		}
		return []byte(text), nil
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
