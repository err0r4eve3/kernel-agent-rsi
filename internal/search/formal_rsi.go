package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func firstScreenTaskPath(cfg OptimizeConfig) string {
	basePath := nonEmpty(cfg.originControlPath, cfg.ControlPath)
	task := strings.TrimSpace(cfg.taskName)
	if task == "" {
		return basePath
	}
	if strings.Contains(strings.ToLower(filepath.Base(basePath)), strings.ToLower(task)) {
		return basePath
	}
	ext := nonEmpty(filepath.Ext(basePath), filepath.Ext(cfg.ControlPath))
	return task + ext
}

func projectActiveCampaignGuardState(o *openCampaign, arch string, opts kb.SearchOptions, subs []store.Submission) *verify.GuardState {
	taskOrPath := nonEmpty(o.spec.Optimize.taskName, nonEmpty(o.spec.Optimize.originControlPath, o.spec.Optimize.ControlPath))
	var latestSpills, latestRegs, latestLDS *int64
	for _, sub := range subs {
		if !sub.Terminal() || sub.Purpose == "ablate" {
			continue
		}
		var resMeta struct {
			NSpills     *int64 `json:"n_spills"`
			NRegs       *int64 `json:"n_regs"`
			SharedBytes *int64 `json:"shared_bytes"`
		}
		if json.Unmarshal([]byte(sub.ResultJSON), &resMeta) == nil {
			if resMeta.NSpills != nil && *resMeta.NSpills >= 0 {
				v := *resMeta.NSpills
				latestSpills = &v
			}
			if resMeta.NRegs != nil && *resMeta.NRegs >= 0 {
				v := *resMeta.NRegs
				latestRegs = &v
			}
			if resMeta.SharedBytes != nil && *resMeta.SharedBytes >= 0 {
				v := *resMeta.SharedBytes
				latestLDS = &v
			}
		}
	}
	gs := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:          arch,
		TaskOrPath:    taskOrPath,
		DominantBound: opts.DominantBound,
		ActiveSignals: opts.ActiveSignals,
		WorkloadTags:  adapter.LoadWorkloadTags(filepath.Join(o.Dir, "workloads.json")),
		NSpills:       latestSpills,
		NRegs:         latestRegs,
		LDSBytes:      latestLDS,
	})
	return &gs
}

func projectFirstScreenGuardState(arch, controlPath, sourceText string) *verify.GuardState {
	gs := verify.ProjectGuardState(verify.GuardProjectionInput{
		Arch:       arch,
		TaskOrPath: controlPath,
		Source:     sourceText,
		Constants:  memory.ExtractKernelScopeConstants(sourceText),
	})
	return &gs
}

// maybePromoteCEGISCounterexample runs deterministic delta-debugging (ddmin) counterexample shrinking
// immediately when a submission escapes existing T1-micro checks and fails full T1/confirm correctness,
// promoting the verified zero-FP probe to <root>/contracts/<task>.json for subsequent submissions.
func (s *CampaignService) maybePromoteCEGISCounterexample(ctx context.Context, o *openCampaign, sub store.Submission, candPath string) {
	if s == nil || o == nil || o.DB == nil || store.IsDisabledPath(s.Root) || !sub.Terminal() {
		return
	}
	_, escapedPaths := escapedSubmissionSources(ctx, o, sub, candPath)
	if len(escapedPaths) == 0 {
		return
	}
	task, ctrlPath := o.contractTaskAndControlPath()
	if task == "" || strings.TrimSpace(ctrlPath) == "" {
		return
	}
	existing, _, derr := harness.DiscoverOperatorContract(s.Root, o.spec.Optimize.ControlPath, task)
	if derr != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "contract:cegis_discover_failed", derr)
		return
	}
	champs, cerr := s.collectConfirmedChampionSources(ctx, o.DB, task, filepath.Ext(o.baseline))
	if cerr != nil {
		recordEngineRSIFailure(ctx, o.DB, o.ID, "contract:cegis_collect_champions_failed", cerr)
		return
	}
	cPath := store.ContractPath(s.Root, task)
	for _, escPath := range escapedPaths {
		cegisRep, perr := harness.SynthesizeAndPromoteCEGIS(ctx, harness.CEGISPromoteOptions{
			ContractPath:         cPath,
			Task:                 task,
			ControlPath:          ctrlPath,
			EscapedCandidatePath: escPath,
			ChampionPaths:        champs,
			ExistingContract:     existing,
			Python:               o.spec.judgePython(),
			WorkDir:              filepath.Join(o.Dir, "eval"),
		})
		if perr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "contract:cegis_promote_failed", perr)
			continue
		}
		recordUnprobedHostBranches(ctx, o, escPath, cegisRep)
		if cegisRep.Promoted {
			updated := cegisRep.Contract
			existing = &updated
		}
	}
}

// recordUnprobedHostBranches keeps the shapes that enter large-shape branches of an escaped kernel when no probe
// came out of it, for example because the inputs need a GPU. The shapes tell a person or agent what to test.
func recordUnprobedHostBranches(ctx context.Context, o *openCampaign, escPath string, rep harness.CEGISPromoteReport) {
	if rep.Promoted || rep.AlreadyCaught || len(rep.HostWitnesses) == 0 {
		return
	}
	shapes := make([]string, 0, len(rep.HostWitnesses))
	for _, w := range rep.HostWitnesses {
		shapes = append(shapes, w.String())
	}
	recordEngineRSIFailure(ctx, o.DB, o.ID, "contract:cegis_host_branch_unprobed", fmt.Errorf("%s: %s; untested branches: %s",
		filepath.Base(escPath), rep.SkipReason, strings.Join(shapes, "; ")))
}

func isConfirmRetestCorrectnessEscape(reason string) bool {
	low := strings.ToLower(strings.TrimSpace(reason))
	if low == "" || strings.HasPrefix(low, "confirmation error:") || strings.Contains(low, "t1-micro") || strings.Contains(low, "t1_micro") {
		return false
	}
	for _, tok := range []string{
		"correctness failed",
		"incorrect",
		"failed check:",
		"failed oracle:",
		"post_bench_replay",
		"framework oracle",
		"signed_ulp_bias",
		"storage_alias_free=false",
		"output_layout_passed=false",
		"stateful_integrity",
		"nan/inf",
	} {
		if strings.Contains(low, tok) {
			return true
		}
	}
	return false
}

func resolveEscapedSourceBySHA(ctx context.Context, o *openCampaign, sha, ext, hintPath string) (string, string) {
	if sha == "" {
		return "", ""
	}
	ext = nonEmpty(ext, filepath.Ext(o.baseline))
	p := strings.TrimSpace(hintPath)
	if p == "" {
		p = o.SourcePath(sha, ext)
	}
	var content string
	if src, ok, gerr := o.DB.GetCampaignSource(ctx, o.ID, sha); gerr == nil && ok && strings.TrimSpace(src.Content) != "" {
		content = src.Content
	}
	if _, serr := os.Stat(p); serr == nil {
		if content == "" {
			if b, rerr := os.ReadFile(p); rerr == nil {
				content = string(b)
			}
		}
		return content, p
	}
	if content == "" {
		return "", ""
	}
	stageDir := filepath.Join(o.Dir, "eval", ".cegis-src")
	if os.MkdirAll(stageDir, 0o755) != nil {
		return content, ""
	}
	staged := filepath.Join(stageDir, sha+ext)
	if proc.WriteFileAtomic(staged, []byte(content), 0o644) != nil {
		return content, ""
	}
	return content, staged
}

func confirmEscapedSHAs(ctx context.Context, o *openCampaign, resultJSON string) []string {
	var co ConfirmOutcome
	if json.Unmarshal([]byte(resultJSON), &co) != nil || len(co.Retested) == 0 {
		return nil
	}
	var shas []string
	for _, rt := range co.Retested {
		if rt.Confirmed || !isConfirmRetestCorrectnessEscape(rt.Reason) {
			continue
		}
		sha := strings.TrimSpace(rt.SourceSHA)
		if sha == "" {
			if refSub, gerr := o.DB.GetSubmission(ctx, nonEmpty(rt.PrunedFrom, rt.ID)); gerr == nil {
				sha = strings.TrimSpace(refSub.SourceSHA256)
			}
		}
		if sha != "" && !slices.Contains(shas, sha) {
			shas = append(shas, sha)
		}
	}
	return shas
}

func escapedSubmissionSources(ctx context.Context, o *openCampaign, sub store.Submission, hintPath string) ([]string, []string) {
	switch sub.Purpose {
	case campaign.PurposeQuick, campaign.PurposeScore:
		if !failedCheck(sub) || extractWhiteboxMicroFeedback(sub) != "" {
			return nil, nil
		}
		seed, path := resolveEscapedSourceBySHA(ctx, o, sub.SourceSHA256, sub.SourceExt, hintPath)
		var seeds, paths []string
		if seed != "" {
			seeds = append(seeds, seed)
		}
		if path != "" {
			paths = append(paths, path)
		}
		return seeds, paths
	case store.PurposeConfirm:
		var seeds, paths []string
		for _, sha := range confirmEscapedSHAs(ctx, o, sub.ResultJSON) {
			seed, path := resolveEscapedSourceBySHA(ctx, o, sha, filepath.Ext(o.baseline), "")
			if seed != "" {
				seeds = append(seeds, seed)
			}
			if path != "" {
				paths = append(paths, path)
			}
		}
		return seeds, paths
	default:
		return nil, nil
	}
}

func collectCloseEscapedCandidates(ctx context.Context, o *openCampaign, subs []store.Submission) ([]string, []string) {
	var escapedSeeds []string
	var escapedPaths []string
	for _, sub := range subs {
		seeds, paths := escapedSubmissionSources(ctx, o, sub, "")
		for _, sd := range seeds {
			if !slices.Contains(escapedSeeds, sd) {
				escapedSeeds = append(escapedSeeds, sd)
			}
		}
		for _, p := range paths {
			if !slices.Contains(escapedPaths, p) {
				escapedPaths = append(escapedPaths, p)
			}
		}
	}
	return escapedSeeds, escapedPaths
}

func promoteCloseEpochCEGIS(
	ctx context.Context,
	o *openCampaign,
	cPath, task, ctrlPath string,
	escapedPaths, champs []string,
	contract *harness.OperatorContract,
) *harness.OperatorContract {
	for _, escPath := range escapedPaths {
		cegisRep, perr := harness.SynthesizeAndPromoteCEGIS(ctx, harness.CEGISPromoteOptions{
			ContractPath:         cPath,
			Task:                 task,
			ControlPath:          ctrlPath,
			EscapedCandidatePath: escPath,
			ChampionPaths:        champs,
			ExistingContract:     contract,
			Python:               o.spec.judgePython(),
			WorkDir:              filepath.Join(o.Dir, "eval"),
		})
		if perr != nil {
			recordEngineRSIFailure(ctx, o.DB, o.ID, "contract:cegis_close_failed", perr)
			continue
		}
		recordUnprobedHostBranches(ctx, o, escPath, cegisRep)
		if cegisRep.Promoted {
			updated := cegisRep.Contract
			contract = &updated
		}
	}
	return contract
}
