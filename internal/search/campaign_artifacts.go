package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/adapter"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/funnel"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

var _ tools.CampaignArtifactResolver = (*CampaignService)(nil)

type resolvedCandidateTarget struct {
	label      string
	sha        string
	sourcePath string
	sub        *store.Submission
}

func isVirtualCandidateToken(ref string) bool {
	ref = strings.TrimSpace(ref)
	return ref != "" && !strings.ContainsAny(ref, `/\`) && ref != "." && ref != ".."
}

func (s *CampaignService) resolveCandidateTarget(ctx context.Context, campaignID, rawRef string) (*openCampaign, func(), resolvedCandidateTarget, bool, error) {
	ref := strings.TrimSpace(rawRef)
	if s == nil || s.Root == "" || !isVirtualCandidateToken(ref) {
		return nil, func() {}, resolvedCandidateTarget{}, false, nil
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		low := strings.ToLower(ref)
		if low == "root" || low == "baseline" || low == "best" || low == "parent" {
			return nil, func() {}, resolvedCandidateTarget{}, true, err
		}
		return nil, func() {}, resolvedCandidateTarget{}, false, nil
	}
	low := strings.ToLower(ref)
	switch low {
	case "root", "baseline":
		return o, closeDB, resolvedCandidateTarget{
			label:      "root",
			sha:        o.contract.BaselineSHA256,
			sourcePath: o.baseline,
		}, true, nil
	case "best", "parent":
		if low == "parent" && s.WorkerID != "" {
			if sh, _, ok := ShardForWorker(o.Dir, s.WorkerID); ok && sh.BestSHA != "" {
				p := o.SourcePath(sh.BestSHA, filepath.Ext(o.baseline))
				var subPtr *store.Submission
				if sh.BestID != "" {
					if sub, serr := o.DB.GetSubmission(ctx, sh.BestID); serr == nil && sub.CampaignID == o.ID {
						subPtr = &sub
					}
				}
				return o, closeDB, resolvedCandidateTarget{
					label:      nonEmpty(sh.BestID, "parent"),
					sha:        sh.BestSHA,
					sourcePath: p,
					sub:        subPtr,
				}, true, nil
			}
		}
		arch, aerr := loadLedgerSanitizedArchive(ctx, o)
		if aerr != nil {
			closeDB()
			return nil, func() {}, resolvedCandidateTarget{}, true, aerr
		}
		if arch != nil {
			pick := arch.Best()
			if pick != nil && pick.ID != "" && pick.ID != "root" {
				var subPtr *store.Submission
				subID := nonEmpty(prunedFrom(pick.ID), pick.ID)
				if sub, serr := o.DB.GetSubmission(ctx, subID); serr == nil && sub.CampaignID == o.ID {
					subPtr = &sub
				}
				srcPath := pick.SourcePath
				if srcPath == "" && pick.SourceHash != "" {
					srcPath = o.SourcePath(pick.SourceHash, filepath.Ext(o.baseline))
				}
				return o, closeDB, resolvedCandidateTarget{
					label:      pick.ID,
					sha:        pick.SourceHash,
					sourcePath: srcPath,
					sub:        subPtr,
				}, true, nil
			}
		}
		return o, closeDB, resolvedCandidateTarget{
			label:      "root",
			sha:        o.contract.BaselineSHA256,
			sourcePath: o.baseline,
		}, true, nil
	}

	sub, serr := o.DB.GetSubmission(ctx, ref)
	if serr != nil || sub.CampaignID != o.ID {
		closeDB()
		return nil, func() {}, resolvedCandidateTarget{}, false, nil
	}
	ext := nonEmpty(sub.SourceExt, filepath.Ext(o.baseline))
	return o, closeDB, resolvedCandidateTarget{
		label:      sub.ID,
		sha:        sub.SourceSHA256,
		sourcePath: o.SourcePath(sub.SourceSHA256, ext),
		sub:        &sub,
	}, true, nil
}

// ResolveCandidateSource maps "root", "baseline", "best", "parent", or a submission ID to its archived source file and text.
func (s *CampaignService) ResolveCandidateSource(ctx context.Context, campaignID, ref string) (string, string, bool, error) {
	o, closeDB, target, matched, err := s.resolveCandidateTarget(ctx, campaignID, ref)
	if !matched || err != nil {
		return "", "", matched, err
	}
	defer closeDB()
	if strings.TrimSpace(target.sourcePath) == "" {
		return "", "", true, fmt.Errorf("candidate %q has no stored source file in campaign %q", ref, o.ID)
	}
	b, rerr := os.ReadFile(target.sourcePath)
	if rerr != nil {
		return "", "", true, fmt.Errorf("read candidate %q source: %w", ref, rerr)
	}
	return target.sourcePath, string(b), true, nil
}

// ResolveCandidateIRPath maps a virtual candidate reference ("root", "baseline", "best", "parent", or a
// submission ID belonging to the active campaign) to its cached lowered-IR artifact path.
func (s *CampaignService) ResolveCandidateIRPath(ctx context.Context, campaignID, ref string) (string, bool, error) {
	o, closeDB, target, matched, err := s.resolveCandidateTarget(ctx, campaignID, ref)
	if !matched || err != nil {
		return "", matched, err
	}
	defer closeDB()
	if target.sha != "" {
		if p := findCachedIRForSHA(o.Dir, target.sha); p != "" {
			return p, true, nil
		}
	}
	if target.label == "root" {
		if p := strings.TrimSpace(o.spec.Optimize.IRFilePath); p != "" {
			return p, true, nil
		}
		return "", true, fmt.Errorf("candidate %q has no cached lowered IR artifact (pure eager baseline or not yet compiled)", ref)
	}
	if target.sub != nil {
		return "", true, fmt.Errorf("submission %q has no cached lowered IR artifact (the compile failed, the adapter of this campaign writes no IR, or the campaign is closed); compare the sources and timings instead", ref)
	}
	return "", true, fmt.Errorf("best candidate %q has no cached lowered IR artifact yet", target.label)
}

// ResolveCandidateCompileLog resolves compiler/ptxas/resource stderr for "root", "baseline", "best",
// "parent", or a submission ID from shared compile stamps, t1-cache.json, ELF binaries, or submission results.
func (s *CampaignService) ResolveCandidateCompileLog(ctx context.Context, campaignID, ref string) (string, bool, error) {
	o, closeDB, target, matched, err := s.resolveCandidateTarget(ctx, campaignID, ref)
	if !matched || err != nil {
		return "", matched, err
	}
	defer closeDB()
	if logText := findCachedCompileLog(o.Dir, target.sha); logText != "" {
		return logText, true, nil
	}
	if target.sub != nil {
		if logText := compileLogFromSubmission(*target.sub); logText != "" {
			return logText, true, nil
		}
	} else if subs, lerr := o.DB.ListSubmissions(ctx, o.ID, ""); lerr == nil {
		for i := len(subs) - 1; i >= 0; i-- {
			if subs[i].SourceSHA256 == target.sha {
				if logText := compileLogFromSubmission(subs[i]); logText != "" {
					return logText, true, nil
				}
			}
		}
	}
	return "", true, fmt.Errorf("candidate %q has no cached compiler or resource log (not compiled yet, or the compiler of this campaign prints none); use campaign_result for its errors", ref)
}

func findCachedCompileLog(campaignDir, sha string) string {
	if campaignDir == "" || sha == "" {
		return ""
	}
	short := sha
	if len(short) > 16 {
		short = short[:16]
	}
	shared := filepath.Join(campaignDir, "eval", "shared-caches")
	for _, leaf := range []string{"cache-" + short, "cache-" + sha} {
		evalDir := filepath.Join(shared, ".karsi-eval-"+leaf)
		if matches, _ := filepath.Glob(filepath.Join(evalDir, "*.karsi-stamp.diag")); len(matches) > 0 {
			for _, m := range matches {
				if b, err := os.ReadFile(m); err == nil && strings.TrimSpace(string(b)) != "" {
					return string(b)
				}
			}
		}
	}
	if bc, err := funnel.LoadBaselineCache(filepath.Join(campaignDir, "eval", "t1-cache.json")); err == nil && bc != nil {
		prefix := sha + "|"
		for k, ent := range bc.Entries {
			if strings.HasPrefix(k, prefix) && strings.TrimSpace(ent.CompileLog) != "" {
				return ent.CompileLog
			}
		}
	}
	for _, leaf := range []string{"cache-" + short, "cache-" + sha} {
		cacheDir := filepath.Join(shared, leaf)
		if matches, _ := filepath.Glob(filepath.Join(cacheDir, "kernel_*")); len(matches) > 0 {
			for _, art := range matches {
				if strings.HasSuffix(art, ".lock") {
					continue
				}
				if _, _, _, _, sum := adapter.ExtractELFResourceSummary(art); strings.TrimSpace(sum) != "" {
					return sum
				}
			}
		}
	}
	return ""
}

func compileLogFromSubmission(sub store.Submission) string {
	if strings.TrimSpace(sub.ResultJSON) == "" {
		return ""
	}
	var doc struct {
		Verdict       string   `json:"verdict"`
		Stage         string   `json:"stage"`
		ErrorStage    string   `json:"error_stage"`
		CompileStderr string   `json:"compile_stderr"`
		PtxasRaw      string   `json:"ptxas_raw"`
		Diagnostic    string   `json:"diagnostic"`
		Reason        string   `json:"reason"`
		Errors        []string `json:"errors"`
		NRegs         *int     `json:"n_regs"`
		NSpills       *int     `json:"n_spills"`
		SharedBytes   *int64   `json:"shared_bytes"`
	}
	if json.Unmarshal([]byte(sub.ResultJSON), &doc) != nil {
		return ""
	}
	if strings.TrimSpace(doc.PtxasRaw) != "" {
		return doc.PtxasRaw
	}
	if strings.TrimSpace(doc.CompileStderr) != "" {
		return doc.CompileStderr
	}
	if doc.NRegs != nil || doc.NSpills != nil || doc.SharedBytes != nil {
		regs, spills := 0, 0
		var smem int64
		if doc.NRegs != nil {
			regs = *doc.NRegs
		}
		if doc.NSpills != nil {
			spills = *doc.NSpills
		}
		if doc.SharedBytes != nil {
			smem = *doc.SharedBytes
		}
		return fmt.Sprintf("ptxas info : Compiling entry function '%s'\nptxas info : Used %d registers, %d bytes smem, %d bytes spill stores, 0 bytes spill loads\n",
			nonEmpty(sub.ID, "kernel"), regs, smem, spills)
	}
	stage := strings.ToLower(nonEmpty(doc.Stage, doc.ErrorStage))
	if strings.Contains(stage, "compile") || verify.CanonicalVerdict(doc.Verdict, "") == "COMPILE_ERROR" {
		return strings.TrimSpace(strings.Join([]string{strings.Join(doc.Errors, "\n"), doc.Diagnostic, doc.Reason, sub.Reason}, "\n"))
	}
	return ""
}

// ResolveCandidateProfilePath locates an offline profiler report file under shared-caches for a virtual candidate ref.
func (s *CampaignService) ResolveCandidateProfilePath(ctx context.Context, campaignID, ref string) (string, bool, error) {
	o, closeDB, target, matched, err := s.resolveCandidateTarget(ctx, campaignID, ref)
	if !matched || err != nil {
		return "", matched, err
	}
	defer closeDB()
	if target.sha != "" {
		if p := findCachedProfileArtifact(o.Dir, target.sha); p != "" {
			return p, true, nil
		}
	}
	return "", true, fmt.Errorf("candidate %q has no offline profiler report file under shared-caches; pass profile=true on campaign_submit to capture a live profile", ref)
}

func findCachedProfileArtifact(campaignDir, sha string) string {
	if campaignDir == "" || sha == "" {
		return ""
	}
	short := sha
	if len(short) > 16 {
		short = short[:16]
	}
	shared := filepath.Join(campaignDir, "eval", "shared-caches")
	for _, leaf := range []string{"cache-" + short, "cache-" + sha} {
		if p := profiler.BestProfileReportFile(filepath.Join(shared, leaf)); p != "" {
			return p
		}
	}
	return ""
}
