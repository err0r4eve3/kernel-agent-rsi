package search

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/campaign"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/profiler"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/tools"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// RelatedEpisode points a failed submission to a verified or informative historical L2 episode on compatible hardware.
type RelatedEpisode struct {
	ID      string `json:"id"`
	Family  string `json:"family,omitempty"`
	Verdict string `json:"verdict,omitempty"`
	Summary string `json:"summary"`
}

type watermarkEntry struct {
	LastCount int `json:"last_count"`
	Step      int `json:"step"`
}

func campaignArchName(cfg OptimizeConfig) string {
	if cfg.ArchSpec != nil {
		return strings.TrimSpace(cfg.ArchSpec.Name)
	}
	return ""
}

// matchRelatedEpisodes performs zero-subprocess, arch-isolated, holdout-safe matching against effective L2 episodes.
func matchRelatedEpisodes(memRoot, arch, holdout, excludeID, family, diagText string, excluded map[string]bool, limit int) []RelatedEpisode {
	if limit <= 0 || strings.TrimSpace(memRoot) == "" || store.IsDisabledPath(memRoot) {
		return nil
	}
	b, err := os.ReadFile(filepath.Join(memRoot, "episodes", "episodes.jsonl"))
	if err != nil || len(b) == 0 {
		return nil
	}
	var raw []memory.Episode
	for line := range strings.Lines(string(b)) {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		var ep memory.Episode
		if json.Unmarshal([]byte(line), &ep) == nil && ep.ID != "" {
			raw = append(raw, ep)
		}
	}
	effective := memory.EffectiveEpisodes(raw)
	if len(effective) == 0 {
		return nil
	}
	canonHoldout := memory.CanonicalTaskName(holdout)
	qTokens := extractDiagTokens(family + " " + diagText)
	type scored struct {
		ep    memory.Episode
		score int
		idx   int
	}
	var hits []scored
	recallOpts := memory.RecallOptions{
		Arch:        arch,
		HoldoutTask: canonHoldout,
		ExcludedIDs: excluded,
	}
	for idx, ep := range effective {
		if ep.ID == excludeID || excludeID != "" && ep.Metadata[memory.MetaSubmissionID] == excludeID {
			continue
		}
		if ok, _ := memory.IsEpisodeAllowed(ep, nil, recallOpts); !ok {
			continue
		}
		if arch != "" {
			if strings.TrimSpace(ep.Metadata[memory.MetaArch]) == "" {
				continue
			}
		}
		verdict := verify.CanonicalVerdict(ep.Verdict, "")
		switch verdict {
		case "INCONCLUSIVE", "NOISY", "CHECK_MEASUREMENT", "CONTROL_ONLY", "":
			continue
		}
		famMatch := family != "" && strings.EqualFold(strings.TrimSpace(ep.Family), strings.TrimSpace(family))
		hay := strings.ToLower(ep.Family + " " + ep.Summary + " " + ep.Content)
		tokHits := 0
		for _, tok := range qTokens {
			if strings.Contains(hay, tok) {
				tokHits++
			}
		}
		if !famMatch && tokHits < 2 {
			continue
		}
		sc := min(tokHits, 4)
		if famMatch {
			sc += 3
		}
		switch verdict {
		case "GAIN":
			sc += 4
		case "CLOSED_REFUTED", "INCORRECT", "COMPILE_ERROR":
			sc += 1
		}
		if sc >= 4 {
			hits = append(hits, scored{ep: ep, score: sc, idx: idx})
		}
	}
	slices.SortFunc(hits, func(a, b scored) int {
		if a.score != b.score {
			return b.score - a.score
		}
		return b.idx - a.idx
	})
	out := make([]RelatedEpisode, 0, min(limit, len(hits)))
	for _, h := range hits[:min(limit, len(hits))] {
		out = append(out, RelatedEpisode{
			ID:      h.ep.ID,
			Family:  h.ep.Family,
			Verdict: h.ep.Verdict,
			Summary: compactRecentField(h.ep.Lesson(96), 180, "..."),
		})
	}
	return out
}

func extractDiagTokens(text string) []string {
	var out []string
	seen := make(map[string]bool)
	cur := strings.Builder{}
	flush := func() {
		if cur.Len() >= 4 {
			tok := strings.ToLower(cur.String())
			if !seen[tok] && tok != "error" && tok != "kernel" && tok != "line" && tok != "case" && tok != "failed" {
				seen[tok] = true
				out = append(out, tok)
			}
		}
		cur.Reset()
	}
	for _, r := range text {
		if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return out
}

// throttleNextHints emits stepped watermark <hint> guidance for campaign_next so repeated reads never spam.
func throttleNextHints(dir string, v CampaignNextView) []string {
	wmPath := filepath.Join(dir, "hint_watermarks.json")
	wm := make(map[string]watermarkEntry)
	if b, err := os.ReadFile(wmPath); err == nil {
		_ = json.Unmarshal(b, &wm)
	}
	dirty := false
	var hints []string
	for _, r := range v.BehavioralRubrics {
		key := "rubric:" + r.ID
		n := len(r.EvidenceIDs)
		cur := wm[key]
		emit := false
		if cur.Step == 0 || n < cur.LastCount {
			emit = true
			wm[key] = watermarkEntry{LastCount: n, Step: 1}
		} else if n >= cur.LastCount+(1<<min(cur.Step, 4)) {
			emit = true
			wm[key] = watermarkEntry{LastCount: n, Step: cur.Step + 1}
		}
		if emit {
			dirty = true
			hints = append(hints, formatRubricHint(v, r))
		}
	}
	if !v.Budget.Exhausted && budgetNearLimit(v.Budget) && wm["budget:80pct"].Step == 0 {
		wm["budget:80pct"] = watermarkEntry{LastCount: int(v.Budget.SubmissionsUsed), Step: 1}
		dirty = true
		hints = append(hints, fmt.Sprintf(
			"Campaign %s has consumed >=80%% of its budget (%d submissions, %ds GPU). If you have an unconfirmed gain or final high-confidence edit, prioritize full scoring now: campaign_submit(path=<kernel>, parent=%q, purpose=\"score\", wait_seconds=90)",
			v.Campaign, v.Budget.SubmissionsUsed, v.Budget.GPUSecondsUsed, v.Parent.ID,
		))
	}
	if len(v.RegressedCases) > 0 && wm["synth:regressed"].LastCount != len(v.RegressedCases) {
		wm["synth:regressed"] = watermarkEntry{LastCount: len(v.RegressedCases), Step: 1}
		dirty = true
		rc := v.RegressedCases[0]
		hints = append(hints, fmt.Sprintf(
			"Best candidate trails archive node %s on %d shape(s) (worst case %d: %.3fx). Eliminate per-shape regressions with zero-LLM per-bucket router synthesis: campaign_sweep(mode=\"synthesize\", promote=true)",
			rc.FasterCandidateID, len(v.RegressedCases), rc.Case, rc.RatioToArchiveBest,
		))
	}
	if v.ArchivePivot != nil {
		key := "pivot:" + v.ArchivePivot.ParentID
		if cur := wm[key]; cur.Step == 0 || v.ArchivePivot.TrailingBarren > cur.LastCount {
			wm[key] = watermarkEntry{LastCount: v.ArchivePivot.TrailingBarren, Step: 1}
			dirty = true
			hints = append(hints, fmt.Sprintf(
				"[ArchivePivot] %d barren turns; consider parent=%s (%s).",
				v.ArchivePivot.TrailingBarren, v.ArchivePivot.ParentID, v.ArchivePivot.Why,
			))
		}
	}
	if v.ResidualDiagnosis != nil {
		key := "residual:" + v.ResidualDiagnosis.FailureType
		nSubs := int(v.Budget.SubmissionsUsed)
		if cur := wm[key]; cur.Step == 0 || nSubs > cur.LastCount {
			wm[key] = watermarkEntry{LastCount: nSubs, Step: 1}
			dirty = true
			hints = append(hints, fmt.Sprintf(
				"[ResidualDiagnosis:%s] %s Next: %s",
				v.ResidualDiagnosis.FailureType, v.ResidualDiagnosis.Hypothesis, v.ResidualDiagnosis.NextDirection,
			))
		}
	}
	if len(v.ActiveFrictions) > 0 && wm["friction:active"].LastCount != len(v.ActiveFrictions) {
		wm["friction:active"] = watermarkEntry{LastCount: len(v.ActiveFrictions), Step: 1}
		dirty = true
		hints = append(hints, "[ActiveFriction] "+v.ActiveFrictions[0])
	}
	activeProf := strings.TrimSpace(v.BestProfile)
	if activeProf == "" {
		activeProf = strings.TrimSpace(v.Parent.Profile)
	}
	if activeProf == "" {
		activeProf = strings.TrimSpace(v.BaselineProfile)
	}
	if npKernel, npKind, ok := extractNonPatchableHotspot(activeProf); ok && wm["patchability:"+npKind].Step == 0 {
		wm["patchability:"+npKind] = watermarkEntry{LastCount: 1, Step: 1}
		dirty = true
		hints = append(hints, fmt.Sprintf(
			"[Patchability] Hotspot %s is a precompiled non-patchable library kernel [%s] with Amdahl ceiling 1.0x. Focus edits on patchable kernels or fuse/replace the host dispatch site via campaign_submit(path=<kernel>, parent=%q, purpose=\"quick\")",
			npKernel, npKind, v.Parent.ID,
		))
	}
	if len(v.AnchorCases) > 0 && wm["anchors:fast"].Step == 0 {
		wm["anchors:fast"] = watermarkEntry{LastCount: len(v.AnchorCases), Step: 1}
		dirty = true
		hints = append(hints, fmt.Sprintf(
			"Multi-shape operator (%d shapes): screen new edits fast in 1 step on representative anchor_cases=%v via campaign_submit(purpose=\"quick\", cases=%v), then promote winners for free with purpose=\"score\".",
			len(v.Cases), v.AnchorCases, v.AnchorCases,
		))
	}
	if dirty {
		if b, err := json.Marshal(wm); err == nil {
			if werr := proc.WriteFileAtomic(wmPath, b, 0o644); werr != nil {
				fmt.Fprintf(os.Stderr, "warning: write hint watermarks %s: %v\n", wmPath, werr)
			}
		}
	}
	return tools.ClampHints(hints)
}

func budgetNearLimit(b CampaignBudget) bool {
	near := func(used int64, max *int64) bool { return max != nil && *max > 0 && used*5 >= *max*4 }
	return near(b.SubmissionsUsed, b.MaxSubmissions) || near(b.GPUSecondsUsed, b.MaxGPUSeconds) || near(b.WallSecondsUsed, b.MaxWallSeconds)
}

func formatRubricHint(v CampaignNextView, r rsi.BehavioralRubric) string {
	ev := strings.Join(r.EvidenceIDs, ", ")
	switch r.ID {
	case "promote-verified-quick-winner":
		return fmt.Sprintf("Quick submission(s) [%s] beat both parent and baseline without a matching score run. To lock in an official champion candidate before editing further, submit the unchanged source: campaign_submit(path=<winner_path>, parent=%q, purpose=\"score\", wait_seconds=90)", ev, v.Parent.ID)
	case "pivot-after-three-failed-repairs":
		return fmt.Sprintf("Three consecutive submissions [%s] failed compilation or correctness on the same direction. If another minor tweak cannot resolve the root fault, pivot to suggested family %q on parent %q: campaign_submit(path=<copy>, parent=%q, family=%q)", ev, v.Direction.Family, v.Parent.ID, v.Parent.ID, v.Direction.Family)
	case "pivot-structure-after-three-slower":
		return fmt.Sprintf("Consecutive valid submissions [%s] were all slower than parent %q. Stop micro-tuning tile sizes or knobs on this kernel layout; restore clean parent and switch parallelization axis, loop reduction structure, or kernel split/fusion decomposition: campaign_submit(path=<copy>, parent=%q, family=%q)", ev, v.Parent.ID, v.Parent.ID, v.Direction.Family)
	case "ablate-stage-ceiling-before-rewrite":
		return fmt.Sprintf("Submissions [%s] yielded no speedup and 0 stage ablations have been run. Before rewriting a complex stage, bound its maximum latency ceiling first: campaign_submit(path=<ablated_copy>, parent=%q, purpose=\"ablate\")", ev, v.Parent.ID)
	default:
		return fmt.Sprintf("[%s on %s] %s. Boundary (%s): campaign_submit(path=<copy>, parent=%q, family=%q)", r.ID, ev, r.Behavior, r.Boundary, v.Parent.ID, v.Direction.Family)
	}
}

var reNonZeroSpillDiag = regexp.MustCompile(`(?i)\b(?:n_spills|spills|spill_bytes|spill_op_count)\s*[:=]\s*([1-9][0-9]*)`)

func extractSubmissionSpillFacts(s store.Submission) (nSpills, nRegs int, hasSpill bool) {
	var parsed struct {
		NSpills        int      `json:"n_spills"`
		NRegs          int      `json:"n_regs"`
		OccupancyCliff string   `json:"occupancy_cliff"`
		Profile        string   `json:"profile"`
		Diagnostic     string   `json:"diagnostic"`
		Reason         string   `json:"reason"`
		Errors         []string `json:"errors"`
	}
	_ = json.Unmarshal([]byte(s.ResultJSON), &parsed)
	nSpills = parsed.NSpills
	nRegs = parsed.NRegs
	if nSpills > 0 {
		return nSpills, nRegs, true
	}
	combined := strings.Join([]string{parsed.OccupancyCliff, parsed.Profile, parsed.Diagnostic, parsed.Reason, strings.Join(parsed.Errors, " "), s.Reason}, " ")
	low := strings.ToLower(combined)
	if strings.Contains(low, "register_or_sram_spill") || strings.Contains(low, "register_spill") || strings.Contains(low, "stack spill") {
		return nSpills, nRegs, true
	}
	if m := reNonZeroSpillDiag.FindStringSubmatch(combined); len(m) >= 2 {
		return nSpills, nRegs, true
	}
	return 0, nRegs, false
}

func formatSpillEliminationHint(subID string, nSpills, nRegs int, isTriton bool, arch string) string {
	stats := "nonzero register/local spills"
	if nSpills > 0 && nRegs > 0 {
		stats = fmt.Sprintf("n_spills=%d, n_regs=%d", nSpills, nRegs)
	} else if nSpills > 0 {
		stats = fmt.Sprintf("n_spills=%d", nSpills)
	} else if nRegs > 0 {
		stats = fmt.Sprintf("n_regs=%d with register spill", nRegs)
	}
	if isTriton {
		return fmt.Sprintf(
			"PRIORITY SPILL FIX for %s (%s): eliminate register spills to 0 before tuning other knobs. Use dynamic K/reduction tiling (`for k0 in range(0, K, BLOCK_K):` with BLOCK_K=32 or 64, num_stages=1) or split multi-step tl.dot phases sequentially so only one accumulator is live. WARNING: NEVER use `tl.static_range` to tile K/reduction loops — it fully unrolls iterations, overlaps live ranges, and worsens spills. Check register cliffs: hw_get(arch=%q)",
			subID, stats, arch,
		)
	}
	return fmt.Sprintf(
		"PRIORITY SPILL FIX for %s (%s): eliminate register/local spills to 0 before tuning other knobs. Tile outer reduction/K loops dynamically or split wide D across waves while keeping full `#pragma unroll` on inner loops indexing register arrays (`frag[i]`). Check register cliffs: hw_get(arch=%q)",
		subID, stats, arch,
	)
}

var reNonPatchableHotspot = regexp.MustCompile(`(?m)^\s*([^\n:]+):\s*bottleneck=[^\n]*\[non_patchable=([a-zA-Z0-9_.-]+)\]`)

func extractNonPatchableHotspot(profileText string) (kernelName, kind string, ok bool) {
	if !strings.Contains(profileText, "[non_patchable=") {
		return "", "", false
	}
	m := reNonPatchableHotspot.FindStringSubmatch(profileText)
	if len(m) < 3 {
		return "", "", false
	}
	return strings.TrimSpace(m[1]), strings.TrimSpace(m[2]), true
}

const stageAdviceEvery = 4

// stageAdviceDue is true for the first correct submission without a win in a stagnation, and for every fourth
// one after it: the advice does not change while the campaign stagnates. It reads only the ledger up to s, so
// a second read of the same submission gives the same answer.
func stageAdviceDue(s store.Submission, allSubs []store.Submission) bool {
	noWin := func(x store.Submission) bool {
		v := resultVerdict(x)
		return countsAsTurn(x) && submissionPassedCorrectness(x) && v != "GAIN" && v != "PASS_FASTER"
	}
	if i := slices.IndexFunc(allSubs, func(x store.Submission) bool { return x.ID == s.ID }); i >= 0 {
		allSubs = allSubs[:i+1]
	}
	turn := computeTrailingBarren(allSubs)
	if turn < 2 || !noWin(s) {
		return false
	}
	earlier := 0
	for i := len(allSubs) - 1; i >= 0 && turn >= 2; i-- {
		if !countsAsTurn(allSubs[i]) {
			continue
		}
		if allSubs[i].ID != s.ID && noWin(allSubs[i]) {
			earlier++
		}
		turn--
	}
	return earlier%stageAdviceEvery == 0
}

// buildSubmissionHintsWithContext produces up to 3 four-part Just-in-Time <hint> items for a terminal submission.
func buildSubmissionHintsWithContext(o *openCampaign, s store.Submission, budget CampaignBudget, related []RelatedEpisode, allSubs []store.Submission, hasVendorProfiler bool) []string {
	if !s.Terminal() {
		return nil
	}
	verdict, stage, diag := parseSubmissionDiag(s)
	failure := verify.CanonicalVerdict(verdict, stage)
	file := o.fileArg()
	parent := s.ParentID
	if parent == "" {
		parent = "root"
	}
	trailingBarren := computeTrailingBarren(allSubs)
	var hints []string
	if s.Purpose == campaign.PurposeQuick && verdict == "PASS_FASTER" {
		hints = append(hints, fmt.Sprintf(
			"Quick submission %s beat both parent and baseline, but a quick run cannot become champion. Score the unchanged file: campaign_submit(path=%s, parent=%q, purpose=\"score\", family=%q, wait_seconds=90)",
			s.ID, file, parent, s.Family,
		))
	}
	nSpills, nRegs, hasSpill := extractSubmissionSpillFacts(s)
	isTriton := strings.EqualFold(filepath.Ext(o.baseline), ".py")
	if hasSpill {
		hints = append(hints, formatSpillEliminationHint(s.ID, nSpills, nRegs, isTriton, campaignArchName(o.spec.Optimize)))
	}
	switch {
	case memory.IsSourceSlip(failure, diag):
		// The diagnostic names the line. History and the knowledge base have nothing to add to a typo.
		return append(hints, fmt.Sprintf("Submission %s did not build for a typo; fix the line that the diagnostic names and keep the strategy.", s.ID))
	case failure == "COMPILE_ERROR" || failure == "REJECTED_T0" || stage == "T0" || stage == "compile":
		q := s.Family
		if q == "" {
			q = verdict
		}
		hints = append(hints, fmt.Sprintf(
			"Submission %s failed at %s (%s). Before spending another GPU evaluation, check hardware/toolchain constraints in the knowledge base: kb_search(query=%q, index_only=true)",
			s.ID, nonEmpty(stage, "compile"), verdict, q,
		))
	case failure == "INCORRECT" || stage == "post_bench_replay" || stage == "check":
		firstCase := 1
		if len(o.spec.Optimize.Cases) > 0 {
			firstCase = o.spec.Optimize.Cases[0]
		}
		hints = append(hints, fmt.Sprintf(
			"Submission %s failed correctness check (%s). To isolate the broken hunk fast without full paired cost, test on a single case in quick mode: campaign_submit(path=%s, parent=%q, purpose=\"quick\", cases=[%d])",
			s.ID, nonEmpty(stage, "T1"), file, parent, firstCase,
		))
	}
	famLow := strings.ToLower(s.Family)
	isScheduleFam := strings.Contains(famLow, "pipeline") || strings.Contains(famLow, "prefetch") ||
		strings.Contains(famLow, "interleave") || strings.Contains(famLow, "remat") ||
		strings.Contains(famLow, "unroll") || strings.Contains(famLow, "recolor")
	// A candidate that is faster overall and slower on one case can still win, so it gets no "slower" hint.
	isSlower := verify.IsSlowerVerdict(verdict) && verdict != "PASS_SLOWER_ON_TAIL"
	if isSlower && len(hints) < 3 {
		parentSHA := lookupParentSHA(o, parent, allSubs)
		candIR, parentIR := findCompiledIRPair(o.Dir, s.SourceSHA256, parentSHA)
		if candIR != "" && parentIR != "" && (isScheduleFam || trailingBarren >= 2) {
			hints = append(hints, fmt.Sprintf(
				"Submission %s yielded %s. Before abandoning this direction, inspect lowered IR differences for compiler ir_noop or register reuse stalls: diag_ir(path=%q, control_path=%q, intended_family=%q)",
				s.ID, verdict, candIR, parentIR, s.Family,
			))
		} else if verdict != "NO_GAIN" {
			prof := submissionProfileWithDir(o.Dir, s)
			if npKernel, npKind, ok := extractNonPatchableHotspot(prof); ok {
				hints = append(hints, fmt.Sprintf(
					"[Patchability] Submission %s hotspot %s is a precompiled non-patchable library kernel [%s] with Amdahl ceiling 1.0x. Fuse or replace the host dispatch site rather than tuning launch flags: campaign_submit(path=%s, parent=%q, purpose=\"quick\")",
					s.ID, npKernel, npKind, file, parent,
				))
			} else if prof == "" || (extractProfileTierBadge(prof) == "compiler_static" && hasVendorProfiler) {
				hints = append(hints, fmt.Sprintf(
					"Submission %s was slower (%s) and has no timeline/PMU profile. To see which sub-kernel or stall costs the time, submit with profiling: campaign_submit(path=%s, parent=%q, purpose=\"quick\", profile=true)",
					s.ID, verdict, file, parent,
				))
			}
		}
	}
	if stageAdviceDue(s, allSubs) && isCompiledKernelExt(filepath.Ext(o.baseline)) && !hasStageTraceArtifact(o.Dir, s.SourceSHA256) && len(hints) < 3 {
		hint := "Stagnating without phase cycle telemetry: run a zero-correctness ceiling ablation with purpose=\"ablate\""
		if hdr := stageTraceHeader(); hdr != "" {
			hint += ", or copy the macros of " + hdr + " (KARSI_PHASE_TRACE_* / KARSI_STAGE_TRACE_*) into the kernel to emit phase_cycles.json/stage_trace.json"
		}
		hints = append(hints, hint+".")
	}
	if len(related) > 0 {
		top := related[0]
		q := nonEmpty(top.Family, s.Family)
		if q == "" {
			q = top.ID
		}
		hints = append(hints, fmt.Sprintf(
			"Found %d related historical record(s) on compatible hardware (top: %s [%s] %q). If you want the full excerpt or provenance, query memory: recall(query=%q, limit=3)",
			len(related), top.ID, top.Verdict, top.Summary, q,
		))
	}
	return tools.ClampHints(hints)
}

func isImmutableCampaignSourcePath(campaignDir, targetPath string) bool {
	if strings.TrimSpace(campaignDir) == "" || strings.TrimSpace(targetPath) == "" {
		return false
	}
	sourcesDir := filepath.Join(campaignDir, "sources")
	if absS, err := filepath.Abs(sourcesDir); err == nil {
		sourcesDir = absS
	}
	if resolved, err := filepath.EvalSymlinks(sourcesDir); err == nil {
		sourcesDir = resolved
	}
	target := canonicalTargetPath(targetPath)
	rel, err := filepath.Rel(sourcesDir, target)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func throttleSubmitRubricHints(dir, file, parent string, rubrics []rsi.BehavioralRubric) []string {
	if len(rubrics) == 0 {
		return nil
	}
	wmPath := filepath.Join(dir, "hint_watermarks.json")
	wm := make(map[string]watermarkEntry)
	if b, err := os.ReadFile(wmPath); err == nil {
		_ = json.Unmarshal(b, &wm)
	}
	file = hintPath(dir, file)
	dirty := false
	var hints []string
	for _, r := range rubrics {
		if r.ID != "ablate-stage-ceiling-before-rewrite" && r.ID != "pivot-after-three-failed-repairs" && r.ID != "pivot-structure-after-three-slower" {
			continue
		}
		key := "submit:" + r.ID
		n := len(r.EvidenceIDs)
		cur := wm[key]
		emit := false
		if cur.Step == 0 || n < cur.LastCount {
			emit = true
			wm[key] = watermarkEntry{LastCount: n, Step: 1}
		} else if n >= cur.LastCount+max(2, 1<<min(cur.Step, 4)) {
			emit = true
			wm[key] = watermarkEntry{LastCount: n, Step: cur.Step + 1}
		}
		if !emit {
			continue
		}
		dirty = true
		ev := strings.Join(r.EvidenceIDs, ", ")
		switch r.ID {
		case "ablate-stage-ceiling-before-rewrite":
			hints = append(hints, fmt.Sprintf(
				"Submissions [%s] yielded no speedup and 0 stage ablations have been run. Before rewriting or adding a stage/pass, measure its true latency ceiling by bypassing/stubbing one stage (correctness check is skipped): campaign_submit(path=%s, parent=%q, edits=[...], purpose=\"ablate\", wait_seconds=90)",
				ev, file, parent,
			))
		case "pivot-after-three-failed-repairs":
			hints = append(hints, fmt.Sprintf(
				"Consecutive submissions [%s] failed compilation or correctness. Pivot from a clean parent instead of patching the broken draft: campaign_restore_parent(path=%s, parent=%q)",
				ev, file, parent,
			))
		case "pivot-structure-after-three-slower":
			hints = append(hints, fmt.Sprintf(
				"Consecutive valid submissions [%s] were all slower than parent %s. Stop micro-tuning BLOCK/warps/knobs on this structure: restore clean parent via campaign_restore_parent(path=%s, parent=%q) and switch parallelization axis (grid/chunk/head/split-K), loop reduction tiling structure, or kernel split/fusion decomposition.",
				ev, parent, file, parent,
			))
		}
	}
	if dirty {
		if b, err := json.Marshal(wm); err == nil {
			if werr := proc.WriteFileAtomic(wmPath, b, 0o644); werr != nil {
				fmt.Fprintf(os.Stderr, "warning: write hint watermarks %s: %v\n", wmPath, werr)
			}
		}
	}
	return hints
}

func lookupParentSHA(o *openCampaign, parentID string, allSubs []store.Submission) string {
	if parentID == "" || parentID == "root" {
		return o.contract.BaselineSHA256
	}
	for _, sub := range allSubs {
		if sub.ID == parentID && sub.SourceSHA256 != "" {
			return sub.SourceSHA256
		}
	}
	return o.contract.BaselineSHA256
}

func findCachedIRForSHA(campaignDir, sha string) string {
	if campaignDir == "" || sha == "" {
		return ""
	}
	shared := filepath.Join(campaignDir, "eval", "shared-caches")
	short := sha
	if len(short) > 16 {
		short = short[:16]
	}
	if p := profiler.BestIRFile(filepath.Join(shared, "cache-"+short)); p != "" {
		return p
	}
	if len(sha) > 16 {
		return profiler.BestIRFile(filepath.Join(shared, "cache-"+sha))
	}
	return ""
}

func findCompiledIRPair(campaignDir, candSHA, parentSHA string) (candIR, parentIR string) {
	if campaignDir == "" || candSHA == "" || parentSHA == "" || candSHA == parentSHA {
		return "", ""
	}
	c := findCachedIRForSHA(campaignDir, candSHA)
	p := findCachedIRForSHA(campaignDir, parentSHA)
	if c == "" || p == "" {
		return "", ""
	}
	return c, p
}

func isCompiledKernelExt(ext string) bool {
	switch strings.ToLower(strings.TrimSpace(ext)) {
	case ".cu", ".hip", ".maca", ".cpp", ".cc", ".c":
		return true
	default:
		return false
	}
}

// stageTraceHeader finds the tracing header next to the running program, or gives "" where only the program is
// installed. A hint must not name a file that the agent cannot open.
func stageTraceHeader() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	if r, rerr := filepath.EvalSymlinks(exe); rerr == nil {
		exe = r
	}
	hdr := filepath.Join(filepath.Dir(exe), "..", "examples", "profilers", "karsi_stage_trace.h")
	if _, err := os.Stat(hdr); err != nil {
		return ""
	}
	return hdr
}

func hasStageTraceArtifact(campaignDir, candSHA string) bool {
	if campaignDir == "" || candSHA == "" {
		return false
	}
	short := candSHA
	if len(short) > 16 {
		short = short[:16]
	}
	cacheDir := filepath.Join(campaignDir, "eval", "shared-caches", "cache-"+short)
	for _, name := range []string{"stage_trace.json", "phase_cycles.json"} {
		if _, err := os.Stat(filepath.Join(cacheDir, name)); err == nil {
			return true
		}
	}
	return false
}

func parseSubmissionDiag(s store.Submission) (verdict, stage, diag string) {
	var parsed struct {
		Verdict    string   `json:"verdict"`
		Stage      string   `json:"stage"`
		ErrorStage string   `json:"error_stage"`
		Diagnostic string   `json:"diagnostic"`
		Reason     string   `json:"reason"`
		Errors     []string `json:"errors"`
	}
	_ = json.Unmarshal([]byte(s.ResultJSON), &parsed)
	stage = parsed.Stage
	if stage == "" {
		stage = parsed.ErrorStage
	}
	diag = strings.TrimSpace(parsed.Diagnostic + " " + parsed.Reason + " " + strings.Join(parsed.Errors, " ") + " " + s.Reason)
	verdict = strings.ToUpper(strings.TrimSpace(parsed.Verdict))
	if verdict == "" && (s.ZeroGPUT0 || verify.CanonicalVerdict("", stage) == "REJECTED_T0") {
		verdict = "REJECTED_T0"
	}
	return verdict, stage, diag
}

func nonEmpty(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}
