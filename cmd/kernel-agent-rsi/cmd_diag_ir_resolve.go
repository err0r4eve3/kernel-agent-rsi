package main

import (
	"context"
	"fmt"
	"os"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
)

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
