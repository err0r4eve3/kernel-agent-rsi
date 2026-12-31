package search

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/scheduler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const maxRecentFieldRunes = 240

func compactRecentField(s string, maxRunes int, suffix string) string {
	flat := strings.Join(strings.Fields(s), " ")
	runes := []rune(flat)
	if maxRunes <= 0 || len(runes) <= maxRunes {
		return flat
	}
	return strings.TrimSpace(string(runes[:maxRunes])) + suffix
}

// summarizeSubmission keeps the verdict, the numbers and the reason of a failure of a finished submission.
func summarizeSubmission(s store.Submission) SubmissionView {
	v := newSubmissionView(s)
	v.Hypothesis = compactRecentField(v.Hypothesis, maxRecentFieldRunes, "...")
	v.Reason = compactRecentField(v.Reason, maxRecentFieldRunes, "... (truncated; call campaign_result with submission="+s.ID+" for full reason)")
	v.Failure = compactRecentField(datarsi.FailureReason(s.ResultJSON), maxRecentFieldRunes, "...")
	var full map[string]any
	if json.Unmarshal([]byte(s.ResultJSON), &full) == nil {
		short := make(map[string]any)
		for _, k := range []string{"verdict", "accepted", "gain_vs_baseline_pct", "gain_vs_parent_pct", "objective_speedup", "parent_speedup", "max_gain_pct", "resolved", "warnings", "t0_warnings", "error_stage", "occupancy_cliff", "hypothesis_check"} {
			if x, ok := full[k]; ok {
				short[k] = x
			}
		}
		if len(short) > 0 {
			v.Result, _ = json.Marshal(short)
		}
	}
	return v
}

func viewSubmission(s store.Submission) SubmissionView {
	v := newSubmissionView(s)
	if s.CasesJSON != "" && s.CasesJSON != "[]" {
		v.Cases = json.RawMessage(s.CasesJSON)
	}
	if s.ResultJSON != "" && s.ResultJSON != "{}" {
		v.Result = json.RawMessage(s.ResultJSON)
	}
	return v
}

func stopCampaignBeforeFinish(ctx context.Context, o *openCampaign, abandon, stop bool) error {
	if abandon {
		return o.Stop(ctx, "stopped by campaign_finish")
	}
	if stop {
		return o.StopSearch(ctx, "stopped by campaign_finish")
	}
	return nil
}

func projectSpecialistRouteLatencies(cases []int, targetRoot, sourceRoot, lats map[int]float64) map[int]float64 {
	if len(targetRoot) != len(cases) || len(sourceRoot) != len(cases) {
		return lats
	}
	projected := make(map[int]float64, len(cases))
	for _, cid := range cases {
		if sourceRoot[cid] > 0 && targetRoot[cid] > 0 && lats[cid] > 0 {
			projected[cid] = targetRoot[cid] * (lats[cid] / sourceRoot[cid])
		} else {
			projected[cid] = lats[cid]
		}
	}
	return projected
}

func buildSynthPromotionMeta(routingTable map[int]string, selected []string, specialistSHA map[string]string, bestGeo float64) (string, string, []store.ConstituentParent, []string) {
	fam := "bucket_router_synthesis"
	hyp := fmt.Sprintf("Zero-LLM Python per-bucket static router over %v (%.3fx geomean)", selected, bestGeo)
	casesByVar := make(map[string][]int)
	for cid, vid := range routingTable {
		casesByVar[vid] = append(casesByVar[vid], cid)
	}
	var cParents []store.ConstituentParent
	var evRefs []string
	for _, vid := range selected {
		cs := casesByVar[vid]
		slices.Sort(cs)
		cParents = append(cParents, store.ConstituentParent{
			ParentID:     vid,
			SourceSHA256: specialistSHA[vid],
			Cases:        cs,
		})
		evRefs = append(evRefs, "synth_parent:"+vid)
	}
	return fam, hyp, cParents, evRefs
}

func buildSweepSubmitInternalOpts(rawPath string, cParents []store.ConstituentParent, synthesized, internalPreFinish, internalAutoBucket bool) submitInternalOpts {
	trimmed := strings.TrimSpace(rawPath)
	opts := submitInternalOpts{
		constituentParents:    cParents,
		workspacePath:         trimmed,
		skipWorkspaceRegister: trimmed == "",
	}
	if internalPreFinish && synthesized {
		opts.quotaExempt = true
		opts.exemptReason = store.ExemptPreFinishSynth
	} else if internalAutoBucket && synthesized {
		opts.quotaExempt = true
		opts.exemptReason = store.ExemptAutoBucketSynth
	}
	return opts
}

// expandProfileCmd fills the {source}, {case}, {cache_dir}, {artifact} and {device_index} placeholders.
func expandProfileCmd(tmpl []string, source string, caseID int, cacheDir string, device ...int) []string {
	devStr := "0"
	if len(device) > 0 {
		devStr = strconv.Itoa(device[0])
	}
	args := make([]string, len(tmpl))
	for i, a := range tmpl {
		a = strings.ReplaceAll(a, "{source}", source)
		a = strings.ReplaceAll(a, "{case}", strconv.Itoa(caseID))
		a = strings.ReplaceAll(a, "{device_index}", devStr)
		if cacheDir != "" {
			if strings.Contains(a, "{artifact}") {
				a = strings.ReplaceAll(a, "{artifact}", resolveProfileArtifactPath(cacheDir, caseID))
			}
			a = strings.ReplaceAll(a, "{cache_dir}", cacheDir)
		}
		args[i] = a
	}
	return args
}

func resolveProfileArtifactPath(cacheDir string, caseID int) string {
	for _, cand := range []string{
		fmt.Sprintf("kernel_case_%d", caseID),
		"kernel_shared",
	} {
		matches, _ := filepath.Glob(filepath.Join(cacheDir, cand+"*"))
		if len(matches) > 0 {
			return matches[0]
		}
	}
	return filepath.Join(cacheDir, "kernel_shared")
}

// runProfileCmd runs the optional per-candidate profiler through the unified scheduler and returns
// a bounded summary. Holding the profile slot prevents disturbing concurrent measurements on the device.
func runProfileCmd(ctx context.Context, tmpl []string, source string, caseID int, cacheDir string, device int, extraEnv ...string) string {
	if len(tmpl) == 0 {
		return ""
	}
	args := expandProfileCmd(tmpl, source, caseID, cacheDir, device)
	var out string
	_, err := scheduler.Default().Submit(ctx, scheduler.WorkItem{
		Kind: scheduler.ResourceProfile,
		Slot: scheduler.SlotForDevice(device),
		Execute: func(runCtx context.Context) error {
			env := append([]string{}, extraEnv...)
			env = append(env, proc.HeldSlotsEnv(runCtx)...)
			res, rerr := proc.RunIsolated(runCtx, proc.RunOptions{
				Command:      args,
				Env:          env,
				Timeout:      300 * time.Second,
				GuardOrphans: true,
			})
			if rerr != nil {
				return rerr
			}
			out = strings.TrimSpace(string(res.Stdout))
			return nil
		},
	})
	if err != nil {
		return ""
	}
	if len(out) > 2000 {
		out = verify.ClipHead(out, 2000) + " ...[truncated]"
	}
	return out
}

func (r *optimizeRun) initLongHorizon(ctx context.Context) {
	if r.cfg.EnableLongHorizon || r.cfg.Store != nil {
		lhArchTag := ""
		if r.cfg.ArchSpec != nil && r.cfg.ArchSpec.Name != "" {
			lhArchTag = strings.TrimSpace(r.cfg.ArchSpec.Name)
		}
		r.lh = newLongHorizonEngine(ctx, r.cfg.Store, r.campaignID, lhArchTag, r.cfg.NumIslands)
		r.lh.waveWidth = r.cfg.WaveWidth
		r.lh.holdoutTask = holdoutTask(r.cfg)
		if r.arch != nil && r.arch.byID["root"] != nil { // archived latencies are on the baseline of the root
			root := r.arch.byID["root"]
			if root.CaseLatenciesUs == nil {
				root.CaseLatenciesUs = make(map[int]float64)
			}
			r.lh.baselineUs = root.CaseLatenciesUs
		}
		if r.cfg.StateFile != "" {
			r.lh.rsiDir = store.RSIDir(filepath.Dir(filepath.Dir(r.cfg.StateFile)))
		} else if r.cfg.Store != nil && r.cfg.Store.Path() != "" {
			r.lh.rsiDir = store.RSIDir(filepath.Dir(r.cfg.Store.Path()))
		}
		r.lh.replay(r.arch)
		if r.cfg.Store != nil {
			// Refresh activeHint after rsiDir and waveWidth are configured so ratchet-evicted
			// experience entries and wave-width vetoes apply to the very first campaign_next.
			r.lh.activeHint = r.lh.RecallForMode(ctx, "", "q2")
		}
		if r.lh.waveWidth == 0 && r.cfg.ArchSpec != nil && r.cfg.ArchSpec.WarpSize != nil {
			r.lh.waveWidth = int(*r.cfg.ArchSpec.WarpSize)
		}
		if r.bandit.Steps == 0 && (r.cfg.MemoryStore != nil || r.cfg.Store != nil) {
			r.sum.Telemetry.BanditWarmPriorsLoaded = WarmStartBandit(ctx, r.bandit, r.cfg.MemoryStore, r.cfg.Store)
		}
	}
}

func (r *optimizeRun) addIRDiagnosis() {
	if r.cfg.IRFilePath != "" && r.cfg.Verifier != nil {
		if irBytes, err := os.ReadFile(r.cfg.IRFilePath); err == nil {
			if irRep, derr := r.cfg.Verifier.DiagnoseIR(string(irBytes), "auto"); derr == nil && irRep.Summary != "" {
				if strings.Contains(r.cfg.ProfileSummary, irRep.Summary) {
					return
				}
				if r.cfg.ProfileSummary != "" {
					r.cfg.ProfileSummary += "\n"
				}
				r.cfg.ProfileSummary += irRep.Summary
			}
		}
	}
}
