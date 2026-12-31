package main

import "os"

func readCLIDiagInput(cctx cliCampaignCtx, hasCamp bool, sub, target string) ([]byte, error) {
	readTarget := target
	if sub == "ir" || sub == "ir-diff" {
		var rerr error
		if readTarget, rerr = resolveCLIDiagIRTarget(cctx, target); rerr != nil {
			observeCLIError(cctx, hasCamp, "diag_ir", rerr)
			return nil, rerr
		}
	}
	return os.ReadFile(readTarget)
}
