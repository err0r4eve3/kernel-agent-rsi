package datarsi

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// KernelStructureFingerprint captures deterministic source-level features of one candidate kernel.
type KernelStructureFingerprint struct {
	Available        bool     `json:"available"`
	SourceLines      int      `json:"source_lines,omitempty"`
	TritonJITCount   int      `json:"triton_jit_count,omitempty"`
	CUDAKernelCount  int      `json:"cuda_kernel_count,omitempty"`
	ParallelTopology string   `json:"parallel_topology,omitempty"`
	DynamicLoopCount int      `json:"dynamic_loop_count,omitempty"`
	StaticRangeCount int      `json:"static_range_count,omitempty"`
	DotCount         int      `json:"dot_count,omitempty"`
	TransCount       int      `json:"trans_count,omitempty"`
	CacheHints       []string `json:"cache_hints,omitempty"`
	BlockSizes       []string `json:"block_sizes,omitempty"`
	NumWarps         []string `json:"num_warps,omitempty"`
	NumStages        []string `json:"num_stages,omitempty"`
}

// WhiteBoxStep exposes the full causal chain for a single submission row in a campaign ledger.
type WhiteBoxStep struct {
	Seq                 int64                      `json:"seq"`
	ID                  string                     `json:"id"`
	ParentID            string                     `json:"parent_id,omitempty"`
	Purpose             string                     `json:"purpose"`
	State               string                     `json:"state"`
	Verdict             string                     `json:"verdict"`
	Accepted            bool                       `json:"accepted,omitempty"`
	Family              string                     `json:"family,omitempty"`
	Hypothesis          string                     `json:"hypothesis,omitempty"`
	InjectedRefs        []string                   `json:"injected_refs,omitempty"`
	EvidenceRefs        []string                   `json:"evidence_refs,omitempty"`
	SpeedupVsRoot       float64                    `json:"speedup_vs_root,omitempty"`
	DeltaVsParentPct    float64                    `json:"delta_vs_parent_pct,omitempty"`
	NRegs               *int                       `json:"n_regs,omitempty"`
	NSpills             *int                       `json:"n_spills,omitempty"`
	DeltaSpills         *int                       `json:"delta_spills,omitempty"`
	SharedBytes         *int64                     `json:"shared_bytes,omitempty"`
	PhysicalRooflinePct float64                    `json:"physical_roofline_pct,omitempty"`
	GPUSeconds          float64                    `json:"gpu_seconds,omitempty"`
	GPULockWaitSeconds  float64                    `json:"gpu_lock_wait_seconds,omitempty"`
	Structure           KernelStructureFingerprint `json:"structure,omitempty"`
	StructuralDelta     []string                   `json:"structural_delta,omitempty"`
	DiffExcerpt         string                     `json:"diff_excerpt,omitempty"`
	PhysicalRegime      string                     `json:"physical_regime,omitempty"`
	CausalRole          string                     `json:"causal_role"`
	CaseSpeedups        map[int]float64            `json:"case_speedups,omitempty"`
}

// InjectedRefAttribution summarizes immediate step-level outcomes observed when a KB/hint ref was injected.
type InjectedRefAttribution struct {
	Ref                   string   `json:"ref"`
	Kind                  string   `json:"kind"`
	ExposureSteps         int      `json:"exposure_steps"`
	GainSteps             int      `json:"gain_steps"`
	SpillDropSteps        int      `json:"spill_drop_steps"`
	RegressionOrFailSteps int      `json:"regression_or_fail_steps"`
	BestDeltaVsParentPct  float64  `json:"best_delta_vs_parent_pct,omitempty"`
	StepIDs               []string `json:"step_ids,omitempty"`
}

// CampaignWhiteBoxAudit groups step-level white-box diagnostics and KB attribution for one campaign.
type CampaignWhiteBoxAudit struct {
	DominantRegime          string                   `json:"dominant_regime,omitempty"`
	PeakQuickSpeedup        float64                  `json:"peak_quick_speedup,omitempty"`
	PeakQuickSubmissionID   string                   `json:"peak_quick_submission_id,omitempty"`
	ConfirmedOrChampSpeedup float64                  `json:"confirmed_or_champ_speedup,omitempty"`
	DeadlineVoidWinnerID    string                   `json:"deadline_void_winner_id,omitempty"`
	DeadlineVoidLostSpeedup float64                  `json:"deadline_void_lost_speedup,omitempty"`
	ReactiveSpillMismatchID string                   `json:"reactive_spill_mismatch_id,omitempty"`
	BreakthroughStepIDs     []string                 `json:"breakthrough_step_ids,omitempty"`
	SpillCollapseStepIDs    []string                 `json:"spill_collapse_step_ids,omitempty"`
	Steps                   []WhiteBoxStep           `json:"steps,omitempty"`
	InjectedAttribution     []InjectedRefAttribution `json:"injected_attribution,omitempty"`
}

var (
	wbTritonJITRe          = regexp.MustCompile(`@triton\.(?:jit|autotune)`)
	wbCUDAKernelRe         = regexp.MustCompile(`\b__global__\b`)
	wbDynLoopRe            = regexp.MustCompile(`\bfor\s+[A-Za-z_][A-Za-z0-9_,\s]*\bin\s+range\s*\(`)
	wbStaticRangeRe        = regexp.MustCompile(`\btl\.static_range\s*\(`)
	wbDotRe                = regexp.MustCompile(`\b(?:tl\.dot|wmma::mma_sync|__builtin_amdgcn_wmma)`)
	wbTransRe              = regexp.MustCompile(`\b(?:tl\.trans|\.permute\s*\(|\.transpose\s*\()`)
	wbBlockConstRe         = regexp.MustCompile(`\b(BLOCK_[A-Z0-9_]+)\s*(?::\s*[^=\n]+)?=\s*(\d+)`)
	wbNumWarpsRe           = regexp.MustCompile(`\bnum_warps\s*=\s*(\d+)`)
	wbNumStagesRe          = regexp.MustCompile(`\bnum_stages\s*=\s*(\d+)`)
	wbSplitHintRe          = regexp.MustCompile(`(?i)\b(lse|logsumexp|partial_out|partial_m|partial_l|split_kv|num_splits|combine_kernel|reduce_kernel)\b`)
	wbMaterializedLogitsRe = regexp.MustCompile(`(?i)\b(logits_ptr|logits\s*=\s*torch\.empty|_mla_score_kernel|_mla_pv_kernel)\b`)
	wbPersistRe            = regexp.MustCompile(`(?i)\b(num_sms|num_cus|persistent|pid\s*\+=)\b`)
	wbRouterRe             = regexp.MustCompile(`(?i)\b(bucket|router|dispatch)\b`)
)

func classifyInjectedRefKind(ref string) string {
	switch {
	case strings.HasPrefix(ref, "kb_idx:"):
		return "kb_index"
	case strings.HasPrefix(ref, "kb:"):
		return "kb_card"
	case strings.HasPrefix(ref, "pb-") || strings.HasPrefix(ref, "pb:"):
		return "playbook"
	case strings.HasPrefix(ref, "hw_get:") || strings.HasPrefix(ref, "hw:"):
		return "hw_profile"
	default:
		return "hint_or_rubric"
	}
}

func isSpillRelevantKBRef(ref string) bool {
	low := strings.ToLower(ref)
	for _, tok := range []string{"spill", "ktile", "static-range", "reg", "vgpr", "tuning", "high-leverage-structural-laws"} {
		if strings.Contains(low, tok) {
			return true
		}
	}
	return false
}

func dedupSorted(in []string) []string {
	if len(in) == 0 {
		return nil
	}
	seen := make(map[string]bool, len(in))
	out := make([]string, 0, len(in))
	for _, s := range in {
		s = strings.TrimSpace(s)
		if s == "" || seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	sort.Strings(out)
	return out
}

func compactBlockSizes(src string) []string {
	seen := make(map[string]string)
	for _, m := range wbBlockConstRe.FindAllStringSubmatch(src, -1) {
		k := m[1]
		v := m[2]
		if _, ok := seen[k]; !ok {
			seen[k] = v
		}
	}
	keys := make([]string, 0, len(seen))
	for k := range seen {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+seen[k])
		if len(out) >= 6 {
			break
		}
	}
	return out
}

func extractKernelStructure(src, ext string) KernelStructureFingerprint {
	if strings.TrimSpace(src) == "" {
		return KernelStructureFingerprint{}
	}
	lines := strings.Count(src, "\n") + 1
	fp := KernelStructureFingerprint{
		Available:        true,
		SourceLines:      lines,
		TritonJITCount:   len(wbTritonJITRe.FindAllStringIndex(src, -1)),
		CUDAKernelCount:  len(wbCUDAKernelRe.FindAllStringIndex(src, -1)),
		DynamicLoopCount: len(wbDynLoopRe.FindAllStringIndex(src, -1)),
		StaticRangeCount: len(wbStaticRangeRe.FindAllStringIndex(src, -1)),
		DotCount:         len(wbDotRe.FindAllStringIndex(src, -1)),
		TransCount:       len(wbTransRe.FindAllStringIndex(src, -1)),
		BlockSizes:       compactBlockSizes(src),
	}
	var warps, stages, hints []string
	for _, m := range wbNumWarpsRe.FindAllStringSubmatch(src, -1) {
		warps = append(warps, m[1])
	}
	for _, m := range wbNumStagesRe.FindAllStringSubmatch(src, -1) {
		stages = append(stages, m[1])
	}
	low := strings.ToLower(src)
	if strings.Contains(src, `cache_modifier=".cg"`) || strings.Contains(src, `cache_modifier='.cg'`) || strings.Contains(low, ".cg") {
		hints = append(hints, ".cg")
	}
	if strings.Contains(src, `cache_modifier=".ca"`) || strings.Contains(src, `cache_modifier='.ca'`) {
		hints = append(hints, ".ca")
	}
	if strings.Contains(low, "evict_first") {
		hints = append(hints, "evict_first")
	}
	if strings.Contains(low, "evict_last") {
		hints = append(hints, "evict_last")
	}
	fp.NumWarps = dedupSorted(warps)
	fp.NumStages = dedupSorted(stages)
	fp.CacheHints = dedupSorted(hints)

	switch {
	case fp.CUDAKernelCount > 0 || strings.EqualFold(ext, ".cu") || strings.EqualFold(ext, ".hip"):
		fp.ParallelTopology = "cuda_native"
	case fp.TritonJITCount == 0:
		fp.ParallelTopology = "host_pytorch"
	case wbRouterRe.MatchString(src) && fp.TritonJITCount >= 2 && strings.Contains(low, "def forward"):
		if wbSplitHintRe.MatchString(src) {
			fp.ParallelTopology = "split_kv_2stage"
		} else {
			fp.ParallelTopology = "bucket_router"
		}
	case fp.TritonJITCount >= 2 && wbMaterializedLogitsRe.MatchString(src):
		fp.ParallelTopology = "two_pass_materialized"
	case fp.TritonJITCount >= 2 && wbSplitHintRe.MatchString(src):
		fp.ParallelTopology = "split_kv_2stage"
	case fp.TritonJITCount >= 2:
		fp.ParallelTopology = "two_pass_materialized"
	case wbPersistRe.MatchString(src):
		fp.ParallelTopology = "persistent_grid"
	default:
		fp.ParallelTopology = "single_cta_fused"
	}
	return fp
}

func computeStructuralDelta(parent, cur KernelStructureFingerprint, parentSrc, curSrc string) ([]string, string) {
	if !cur.Available {
		return nil, ""
	}
	if !parent.Available {
		return []string{"topo:" + cur.ParallelTopology, fmt.Sprintf("lines:%d", cur.SourceLines)}, clipDiffExcerpt(buildKeyDiffExcerpt("", curSrc))
	}
	var deltas []string
	if parent.ParallelTopology != cur.ParallelTopology {
		deltas = append(deltas, fmt.Sprintf("topo:%s->%s", parent.ParallelTopology, cur.ParallelTopology))
	}
	if parent.TritonJITCount != cur.TritonJITCount {
		deltas = append(deltas, fmt.Sprintf("jit:%d->%d", parent.TritonJITCount, cur.TritonJITCount))
	}
	if parent.DynamicLoopCount != cur.DynamicLoopCount {
		deltas = append(deltas, fmt.Sprintf("dyn_loop:%d->%d", parent.DynamicLoopCount, cur.DynamicLoopCount))
	}
	if parent.StaticRangeCount != cur.StaticRangeCount {
		deltas = append(deltas, fmt.Sprintf("static_range:%d->%d", parent.StaticRangeCount, cur.StaticRangeCount))
	}
	if parent.DotCount != cur.DotCount {
		deltas = append(deltas, fmt.Sprintf("dot:%d->%d", parent.DotCount, cur.DotCount))
	}
	if !slices.Equal(parent.NumWarps, cur.NumWarps) {
		deltas = append(deltas, fmt.Sprintf("warps:%v->%v", parent.NumWarps, cur.NumWarps))
	}
	if !slices.Equal(parent.NumStages, cur.NumStages) {
		deltas = append(deltas, fmt.Sprintf("stages:%v->%v", parent.NumStages, cur.NumStages))
	}
	if !slices.Equal(parent.BlockSizes, cur.BlockSizes) {
		pb := strings.Join(parent.BlockSizes, ",")
		cb := strings.Join(cur.BlockSizes, ",")
		if pb == "" {
			pb = "-"
		}
		if cb == "" {
			cb = "-"
		}
		deltas = append(deltas, fmt.Sprintf("blocks:%s->%s", pb, cb))
	}
	if !slices.Equal(parent.CacheHints, cur.CacheHints) {
		deltas = append(deltas, fmt.Sprintf("cache:%v->%v", parent.CacheHints, cur.CacheHints))
	}
	added, removed, excerpt := diffLinesSummary(parentSrc, curSrc)
	if added > 0 || removed > 0 {
		deltas = append(deltas, fmt.Sprintf("lines:+%d/-%d", added, removed))
	}
	return deltas, excerpt
}

func isStructuralLine(line string) bool {
	t := strings.TrimSpace(line)
	if t == "" || strings.HasPrefix(t, "#") {
		return false
	}
	for _, tok := range []string{"@triton.", "def ", "for ", "range(", "static_range", "tl.dot", "tl.trans", "tl.load", "tl.store", "BLOCK_", "num_warps", "num_stages", "split", "lse", "cache_modifier", "evict_", "__global__"} {
		if strings.Contains(t, tok) {
			return true
		}
	}
	return false
}

func diffLinesSummary(parentSrc, curSrc string) (added, removed int, excerpt string) {
	if parentSrc == curSrc {
		return 0, 0, ""
	}
	pCount := make(map[string]int)
	cCount := make(map[string]int)
	pLines := strings.Split(parentSrc, "\n")
	cLines := strings.Split(curSrc, "\n")
	for _, l := range pLines {
		t := strings.TrimRight(l, "\r")
		if strings.TrimSpace(t) != "" {
			pCount[t]++
		}
	}
	for _, l := range cLines {
		t := strings.TrimRight(l, "\r")
		if strings.TrimSpace(t) != "" {
			cCount[t]++
		}
	}
	var keyRem, keyAdd []string
	remSeen := make(map[string]int)
	for _, l := range pLines {
		t := strings.TrimRight(l, "\r")
		if strings.TrimSpace(t) == "" {
			continue
		}
		if cCount[t] > remSeen[t] {
			remSeen[t]++
			continue
		}
		removed++
		if isStructuralLine(t) && len(keyRem) < 9 {
			keyRem = append(keyRem, "- "+clipText(strings.TrimSpace(t), 120))
		}
	}
	addSeen := make(map[string]int)
	for _, l := range cLines {
		t := strings.TrimRight(l, "\r")
		if strings.TrimSpace(t) == "" {
			continue
		}
		if pCount[t] > addSeen[t] {
			addSeen[t]++
			continue
		}
		added++
		if isStructuralLine(t) && len(keyAdd) < 9 {
			keyAdd = append(keyAdd, "+ "+clipText(strings.TrimSpace(t), 120))
		}
	}
	var out []string
	out = append(out, keyRem...)
	out = append(out, keyAdd...)
	return added, removed, clipDiffExcerpt(strings.Join(out, "\n"))
}

func buildKeyDiffExcerpt(parentSrc, curSrc string) string {
	_, _, ex := diffLinesSummary(parentSrc, curSrc)
	return ex
}

func clipDiffExcerpt(s string) string {
	const maxLen = 1800
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen] + "\n..."
}

func classifyPhysicalRegime(st KernelStructureFingerprint, nSpills *int, verdict string) string {
	v := strings.ToUpper(strings.TrimSpace(verdict))
	if isScoreHardGateFailure(v) {
		return "gate_or_compile_fail"
	}
	spills := -1
	if nSpills != nil {
		spills = *nSpills
	}
	switch st.ParallelTopology {
	case "two_pass_materialized":
		if spills >= 0 && spills <= 128 {
			return "two_pass_hbm_ceiling"
		}
		return "two_pass_spilling"
	case "split_kv_2stage":
		switch {
		case spills < 0:
			return "split_kv_unmeasured_spill"
		case spills <= 172:
			return "split_kv+spill_free"
		case spills <= 1500:
			return "split_kv+mid_spill"
		default:
			return "split_kv+high_spill"
		}
	case "single_cta_fused", "persistent_grid":
		if spills >= 0 && spills <= 172 {
			return "single_cta_occupancy_ceiling"
		}
		if spills > 172 {
			return "single_cta+high_spill"
		}
		return "single_cta_unmeasured_spill"
	case "cuda_native":
		if spills >= 0 && spills <= 64 {
			return "cuda_native+spill_free"
		}
		return "cuda_native"
	default:
		return st.ParallelTopology
	}
}

func loadCampaignSourcesReadOnly(ctx context.Context, db *store.DB, campDir, cid string) map[string]string {
	out := make(map[string]string)
	if srcs, err := db.ListCampaignSources(ctx, cid); err == nil {
		for _, s := range srcs {
			if s.SHA256 != "" && s.Content != "" {
				out[s.SHA256] = s.Content
			}
		}
	}
	if campDir != "" {
		sdir := filepath.Join(campDir, "sources")
		if entries, err := os.ReadDir(sdir); err == nil {
			for _, e := range entries {
				if e.IsDir() {
					continue
				}
				name := e.Name()
				sha := strings.TrimSuffix(name, filepath.Ext(name))
				if len(sha) != 64 {
					continue
				}
				if _, ok := out[sha]; ok {
					continue
				}
				if b, rerr := os.ReadFile(filepath.Join(sdir, name)); rerr == nil && len(b) > 0 {
					out[sha] = string(b)
				}
			}
		}
	}
	return out
}

func buildCampaignWhiteBoxAudit(
	ctx context.Context,
	db *store.DB,
	campDir, cid string,
	subs []store.Submission,
	parsed []rawTrajectoryResult,
	confirm ConfirmDiagnostic,
) *CampaignWhiteBoxAudit {
	if len(subs) == 0 {
		return nil
	}
	sources := loadCampaignSourcesReadOnly(ctx, db, campDir, cid)
	wb := &CampaignWhiteBoxAudit{}
	steps := make([]WhiteBoxStep, 0, len(subs))

	byID := make(map[string]int, len(subs))
	voidedScoreSHAs := make(map[string]bool)
	scoredDoneSHAs := make(map[string]bool)
	quickPassSHAs := make(map[string]bool)
	for i, s := range subs {
		byID[s.ID] = i
		if s.Purpose == "score" && s.SourceSHA256 != "" {
			if s.State == store.SubmissionVoid {
				voidedScoreSHAs[s.SourceSHA256] = true
			} else if s.State == store.SubmissionDone {
				scoredDoneSHAs[s.SourceSHA256] = true
			}
		}
		if s.Purpose == "quick" && parsed[i].Verdict == "PASS_FASTER" && s.SourceSHA256 != "" {
			quickPassSHAs[s.SourceSHA256] = true
		}
	}

	confirmedOrChamp := 0.0
	if confirm.Status == "CONFIRMED" && confirm.ConfirmedGainPct > 0 {
		if sp, ok := memory.SpeedupFromReductionPct(confirm.ConfirmedGainPct); ok {
			confirmedOrChamp = sp
		}
	}
	for i, s := range subs {
		r := parsed[i]
		if s.Purpose == store.PurposeConfirm && r.Verdict == "CONFIRMED" {
			if sp := quickCandidateSpeedup(r); sp > 0 {
				confirmedOrChamp = sp
			}
		}
	}
	if confirmedOrChamp == 0 {
		for i, s := range subs {
			r := parsed[i]
			if s.Purpose == "score" && (r.Accepted || r.Verdict == "GAIN") {
				if sp := quickCandidateSpeedup(r); sp > confirmedOrChamp {
					confirmedOrChamp = sp
				}
			}
		}
	}
	wb.ConfirmedOrChampSpeedup = roundAudit(confirmedOrChamp)

	structBySHA := make(map[string]KernelStructureFingerprint)
	getStruct := func(sha, ext string) (KernelStructureFingerprint, string) {
		src := sources[sha]
		if sha == "" || src == "" {
			return KernelStructureFingerprint{}, ""
		}
		if fp, ok := structBySHA[sha]; ok {
			return fp, src
		}
		fp := extractKernelStructure(src, ext)
		structBySHA[sha] = fp
		return fp, src
	}

	stepByID := make(map[string]*WhiteBoxStep, len(subs))
	for i, s := range subs {
		r := parsed[i]
		curFP, curSrc := getStruct(s.SourceSHA256, s.SourceExt)
		parSHA := s.ParentSHA256
		if parSHA == "" {
			if pidx, ok := byID[s.ParentID]; ok {
				parSHA = subs[pidx].SourceSHA256
			}
		}
		parFP, parSrc := getStruct(parSHA, s.SourceExt)
		sDeltas, diffEx := computeStructuralDelta(parFP, curFP, parSrc, curSrc)

		sp := quickCandidateSpeedup(r)
		var caseSpeedups map[int]float64
		if len(r.Cases) > 0 {
			caseSpeedups = make(map[int]float64, len(r.Cases))
			for _, c := range r.Cases {
				cu := effectiveCaseUs(c.CandidateUs, c.GPUEventUs)
				if c.BaselineUs > 0 && cu > 0 {
					caseSpeedups[c.Case] = roundAudit(c.BaselineUs / cu)
				}
			}
		}

		st := WhiteBoxStep{
			Seq:                 s.Seq,
			ID:                  s.ID,
			ParentID:            s.ParentID,
			Purpose:             s.Purpose,
			State:               s.State,
			Verdict:             firstNonEmpty(r.Verdict, s.State),
			Accepted:            r.Accepted || r.Verdict == "GAIN",
			Family:              s.Family,
			Hypothesis:          clipText(strings.TrimSpace(s.Hypothesis), 260),
			InjectedRefs:        slices.Clone(s.InjectedContext),
			EvidenceRefs:        slices.Clone(s.EvidenceRefs),
			SpeedupVsRoot:       roundAudit(sp),
			NRegs:               r.NRegs,
			NSpills:             r.NSpills,
			SharedBytes:         r.SharedBytes,
			PhysicalRooflinePct: roundAudit(r.PhysicalRooflinePct),
			GPUSeconds:          roundAudit(float64(s.GPUMillis) / 1000.0),
			GPULockWaitSeconds:  roundAudit(float64(s.GPULockWaitMillis) / 1000.0),
			Structure:           curFP,
			StructuralDelta:     sDeltas,
			DiffExcerpt:         diffEx,
			PhysicalRegime:      classifyPhysicalRegime(curFP, r.NSpills, firstNonEmpty(r.Verdict, s.State)),
			CaseSpeedups:        caseSpeedups,
		}

		if pStep, ok := stepByID[s.ParentID]; ok {
			if pStep.SpeedupVsRoot > 0 && st.SpeedupVsRoot > 0 {
				st.DeltaVsParentPct = roundAudit(100.0 * (st.SpeedupVsRoot/pStep.SpeedupVsRoot - 1.0))
			}
			if pStep.NSpills != nil && st.NSpills != nil {
				d := *st.NSpills - *pStep.NSpills
				st.DeltaSpills = &d
			}
		}

		hasKBCard := false
		for _, ref := range st.InjectedRefs {
			if strings.HasPrefix(ref, "kb:") || strings.HasPrefix(ref, "pb-") || strings.HasPrefix(ref, "pb:") {
				hasKBCard = true
				break
			}
		}

		if s.Purpose == "quick" && st.Verdict == "PASS_FASTER" && st.SpeedupVsRoot > wb.PeakQuickSpeedup {
			wb.PeakQuickSpeedup = st.SpeedupVsRoot
			wb.PeakQuickSubmissionID = st.ID
		}

		isVoidCutoffWinner := s.Purpose == "quick" && st.Verdict == "PASS_FASTER" &&
			voidedScoreSHAs[s.SourceSHA256] && !scoredDoneSHAs[s.SourceSHA256] &&
			(confirmedOrChamp == 0 || st.SpeedupVsRoot >= confirmedOrChamp*1.05)

		switch {
		case s.Purpose == store.PurposeConfirm:
			st.CausalRole = "confirm_seal"
		case s.ZeroGPUT0 || strings.EqualFold(r.ErrorStage, "lint") || st.Verdict == "REJECTED_T0" || st.Verdict == "FAIL_COMPILE" || st.Verdict == "COMPILE_ERROR":
			st.CausalRole = "t0_or_compile_reject"
		case isScoreHardGateFailure(st.Verdict):
			st.CausalRole = "check_fail"
		case isVoidCutoffWinner:
			st.CausalRole = "quick_win_void_cutoff"
			if st.SpeedupVsRoot > wb.DeadlineVoidLostSpeedup {
				wb.DeadlineVoidWinnerID = st.ID
				wb.DeadlineVoidLostSpeedup = st.SpeedupVsRoot
			}
		case s.ParentID == "root" || s.ParentID == "":
			st.CausalRole = "root_anchor"
		case st.Verdict == "PASS_SLOWER_THAN_PARENT" || st.Verdict == "REGRESSION_VS_PARENT" || st.Verdict == "REGRESSION":
			if s.Purpose == "score" && st.DeltaVsParentPct > 0 {
				st.CausalRole = "quick_score_flip"
			} else {
				st.CausalRole = "slower_probe"
			}
		case st.DeltaSpills != nil && *st.DeltaSpills <= -500 && st.DeltaVsParentPct >= 15.0:
			if hasKBCard {
				st.CausalRole = "kb_guided_breakthrough"
			} else {
				st.CausalRole = "spill_collapse"
			}
			wb.SpillCollapseStepIDs = append(wb.SpillCollapseStepIDs, st.ID)
			wb.BreakthroughStepIDs = append(wb.BreakthroughStepIDs, st.ID)
		case st.DeltaVsParentPct >= 20.0 && (st.Verdict == "GAIN" || st.Verdict == "PASS_FASTER"):
			if hasKBCard {
				st.CausalRole = "kb_guided_breakthrough"
			} else {
				st.CausalRole = "breakthrough"
			}
			wb.BreakthroughStepIDs = append(wb.BreakthroughStepIDs, st.ID)
		default:
			st.CausalRole = "local_refinement"
		}

		if st.Purpose == "score" && st.Verdict == "REGRESSION_VS_PARENT" {
			if quickPassSHAs[s.SourceSHA256] {
				st.CausalRole = "quick_score_flip"
			}
		}
		if st.CausalRole == "t0_or_compile_reject" || st.CausalRole == "check_fail" {
			st.PhysicalRegime = "gate_or_compile_fail"
		}

		// Detect reactive spill KB mismatch: parent had severe spills (>=512), child received kb:* refs,
		// none of which address register/spill tiling, and spills remained >=512.
		if wb.ReactiveSpillMismatchID == "" && st.NSpills != nil && *st.NSpills >= 512 && s.ParentID != "root" && s.ParentID != "" {
			if pStep, ok := stepByID[s.ParentID]; ok && pStep.NSpills != nil && *pStep.NSpills >= 512 {
				kbCards := 0
				hasSpillCard := false
				for _, ref := range st.InjectedRefs {
					if strings.HasPrefix(ref, "kb:") {
						kbCards++
						if isSpillRelevantKBRef(ref) {
							hasSpillCard = true
						}
					}
				}
				if kbCards > 0 && !hasSpillCard {
					wb.ReactiveSpillMismatchID = st.ID
				}
			}
		}

		steps = append(steps, st)
		stepByID[st.ID] = &steps[len(steps)-1]
	}

	// Determine dominant physical regime from confirmed/champion scored step.
	if confirm.ChampionID != "" {
		if ch, ok := stepByID[confirm.ChampionID]; ok && ch.PhysicalRegime != "" {
			wb.DominantRegime = ch.PhysicalRegime
		}
	}
	if wb.DominantRegime == "" {
		bestSp := -1.0
		for _, st := range steps {
			if st.Purpose == "score" && st.Accepted && st.SpeedupVsRoot > bestSp && st.PhysicalRegime != "" {
				bestSp = st.SpeedupVsRoot
				wb.DominantRegime = st.PhysicalRegime
			}
		}
	}

	wb.Steps = steps
	wb.InjectedAttribution = aggregateInjectedAttribution(steps)
	return wb
}

func aggregateInjectedAttribution(steps []WhiteBoxStep) []InjectedRefAttribution {
	byRef := make(map[string]*InjectedRefAttribution)
	for _, st := range steps {
		if st.Purpose == store.PurposeConfirm || len(st.InjectedRefs) == 0 {
			continue
		}
		seenInStep := make(map[string]bool)
		for _, ref := range st.InjectedRefs {
			ref = strings.TrimSpace(ref)
			if ref == "" || seenInStep[ref] {
				continue
			}
			seenInStep[ref] = true
			a, ok := byRef[ref]
			if !ok {
				a = &InjectedRefAttribution{Ref: ref, Kind: classifyInjectedRefKind(ref)}
				byRef[ref] = a
			}
			a.ExposureSteps++
			a.StepIDs = append(a.StepIDs, st.ID)
			switch {
			case st.CausalRole == "t0_or_compile_reject" || st.CausalRole == "check_fail" || st.CausalRole == "slower_probe" || st.CausalRole == "quick_score_flip":
				a.RegressionOrFailSteps++
			case st.Verdict == "GAIN" || st.Verdict == "PASS_FASTER":
				a.GainSteps++
			case isScoreHardGateFailure(st.Verdict) || st.Verdict == "PASS_SLOWER_THAN_PARENT" || st.Verdict == "REGRESSION_VS_PARENT" || st.Verdict == "REGRESSION":
				a.RegressionOrFailSteps++
			}
			if st.DeltaSpills != nil && *st.DeltaSpills <= -256 {
				a.SpillDropSteps++
			}
			if st.DeltaVsParentPct > a.BestDeltaVsParentPct {
				a.BestDeltaVsParentPct = roundAudit(st.DeltaVsParentPct)
			}
		}
	}
	out := make([]InjectedRefAttribution, 0, len(byRef))
	for _, v := range byRef {
		out = append(out, *v)
	}
	slices.SortFunc(out, func(a, b InjectedRefAttribution) int {
		if a.Kind != b.Kind {
			order := func(k string) int {
				switch k {
				case "kb_card":
					return 0
				case "playbook":
					return 1
				case "kb_index":
					return 2
				case "hw_profile":
					return 3
				default:
					return 4
				}
			}
			return order(a.Kind) - order(b.Kind)
		}
		if a.SpillDropSteps != b.SpillDropSteps {
			return b.SpillDropSteps - a.SpillDropSteps
		}
		if a.ExposureSteps != b.ExposureSteps {
			return b.ExposureSteps - a.ExposureSteps
		}
		return strings.Compare(a.Ref, b.Ref)
	})
	return out
}

func aggregateSuiteInjectedAttribution(camps []CampaignTrajectoryAudit) []InjectedRefAttribution {
	var allSteps []WhiteBoxStep
	for _, c := range camps {
		if c.WhiteBox != nil {
			allSteps = append(allSteps, c.WhiteBox.Steps...)
		}
	}
	return aggregateInjectedAttribution(allSteps)
}

func renderWhiteBoxMarkdown(sb *strings.Builder, suite TrajectoryAuditSuite) {
	hasWB := false
	for _, c := range suite.Campaigns {
		if c.WhiteBox != nil && len(c.WhiteBox.Steps) > 0 {
			hasWB = true
			break
		}
	}
	if !hasWB {
		return
	}
	sb.WriteString("\n## 4. White-Box Causal Trajectory & Structural Deltas\n\n")
	for _, c := range suite.Campaigns {
		wb := c.WhiteBox
		if wb == nil || len(wb.Steps) == 0 {
			continue
		}
		sb.WriteString(fmt.Sprintf("### `%s` (regime=`%s`, champ=%.2fx, peak_quick=%.2fx)\n\n",
			c.CampaignID, firstNonEmpty(wb.DominantRegime, "unknown"), wb.ConfirmedOrChampSpeedup, wb.PeakQuickSpeedup))
		sb.WriteString("| Seq | Parent | Purpose/Verdict | Speedup (ΔPar) | Regs/Spills (Δ) | Topology & Code Delta | Injected Refs | Role |\n")
		sb.WriteString("|---:|---|---|---:|---:|---|---|---|\n")
		for _, st := range wb.Steps {
			par := st.ParentID
			if par != "" && par != "root" && strings.HasPrefix(par, c.CampaignID+"-") {
				par = strings.TrimPrefix(par, c.CampaignID+"-")
			}
			spStr := "-"
			if st.SpeedupVsRoot > 0 {
				if st.DeltaVsParentPct != 0 {
					spStr = fmt.Sprintf("%.2fx (%+.1f%%)", st.SpeedupVsRoot, st.DeltaVsParentPct)
				} else {
					spStr = fmt.Sprintf("%.2fx", st.SpeedupVsRoot)
				}
			}
			rsStr := "-"
			if st.NRegs != nil || st.NSpills != nil {
				rVal, sVal := "?", "?"
				if st.NRegs != nil {
					rVal = strconv.Itoa(*st.NRegs)
				}
				if st.NSpills != nil {
					sVal = strconv.Itoa(*st.NSpills)
				}
				if st.DeltaSpills != nil && *st.DeltaSpills != 0 {
					rsStr = fmt.Sprintf("%s/%s (%+d)", rVal, sVal, *st.DeltaSpills)
				} else {
					rsStr = fmt.Sprintf("%s/%s", rVal, sVal)
				}
			}
			topoDelta := st.Structure.ParallelTopology
			if len(st.StructuralDelta) > 0 {
				d := st.StructuralDelta
				if len(d) > 3 {
					d = d[:3]
				}
				topoDelta = strings.TrimSpace(topoDelta + "; " + strings.Join(d, ", "))
			}
			topoDelta = strings.ReplaceAll(clipText(topoDelta, 72), "|", "\\|")
			inj := "-"
			if len(st.InjectedRefs) > 0 {
				short := make([]string, 0, len(st.InjectedRefs))
				for _, r := range st.InjectedRefs {
					r = strings.TrimPrefix(r, "karsi::")
					if len(r) > 34 {
						r = r[:34] + "..."
					}
					short = append(short, r)
				}
				inj = strings.ReplaceAll(strings.Join(short, ", "), "|", "\\|")
			}
			sb.WriteString(fmt.Sprintf("| s%02d | `%s` | `%s/%s` | %s | %s | %s | %s | `%s` |\n",
				st.Seq, firstNonEmpty(par, "-"), st.Purpose, st.Verdict, spStr, rsStr, firstNonEmpty(topoDelta, "-"), inj, st.CausalRole))
		}
		sb.WriteString("\n")
	}
	if len(suite.InjectedAttribution) > 0 {
		sb.WriteString("## 5. Injected Knowledge & Hint Causal Attribution\n\n")
		sb.WriteString("| Ref | Kind | Exposures | Gains | Spill Drops (>=256B) | Regress/Fail | Best ΔPar % |\n")
		sb.WriteString("|---|---|---:|---:|---:|---:|---:|\n")
		for _, a := range suite.InjectedAttribution {
			sb.WriteString(fmt.Sprintf("| `%s` | `%s` | %d | %d | %d | %d | %+.1f%% |\n",
				strings.ReplaceAll(a.Ref, "|", "\\|"), a.Kind, a.ExposureSteps, a.GainSteps, a.SpillDropSteps, a.RegressionOrFailSteps, a.BestDeltaVsParentPct))
		}
		sb.WriteString("\n")
	}
}

// RenderTrajectoryAuditHTML renders a self-contained single-file interactive white-box trajectory inspector.
func RenderTrajectoryAuditHTML(suite TrajectoryAuditSuite) string {
	raw, err := json.Marshal(suite)
	if err != nil {
		raw = []byte(`{"campaigns":[],"injected_attribution":[]}`)
	}
	// Safely escape </ so embedded JSON cannot terminate the script element.
	safeJSON := strings.ReplaceAll(string(raw), "</", `<\/`)
	safeJSON = strings.ReplaceAll(safeJSON, "\u2028", `\u2028`)
	safeJSON = strings.ReplaceAll(safeJSON, "\u2029", `\u2029`)

	return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trajectory White-Box Inspector</title>
<style>
:root {
  --bg: #f4f5f6;
  --surface: #ffffff;
  --ink: #18181b;
  --muted: #52525b;
  --border: #d4d4d8;
  --border-soft: #e4e4e7;
  --accent: #0f766e;
  --accent-soft: #f0fdfa;
  --accent-ink: #115e59;
  --warn-ink: #92400e;
  --warn-bg: #fef3c7;
  --bad-ink: #991b1b;
  --bad-bg: #fee2e2;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans SC", sans-serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 14px; line-height: 1.5; }
button, select { font: inherit; color: var(--ink); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

header.topbar {
  position: sticky; top: 0; z-index: 10;
  background: var(--surface); border-bottom: 1px solid var(--border);
  padding: 12px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px; justify-content: space-between;
  max-width: 100%; overflow-x: hidden;
}
header.topbar h1 { margin: 0; font-size: 18px; font-weight: 600; letter-spacing: -0.01em; min-width: 0; }
.controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; min-width: 0; max-width: 100%; flex: 1 1 auto; justify-content: flex-end; }
.filter-btn {
  min-height: 44px; min-width: 44px; padding: 0 12px; border-radius: 6px;
  border: 1px solid var(--border); background: var(--surface); color: var(--ink);
  cursor: pointer; font-size: 13px; font-weight: 500; max-width: 100%; white-space: nowrap;
}
@media (hover: hover) and (pointer: fine) {
  .filter-btn:hover { background: var(--bg); }
  tbody tr.step-row:hover { background: #fafafa; }
}
.filter-btn.active { background: var(--accent); border-color: var(--accent); color: #ffffff; }
select#camp-select {
  min-height: 44px; padding: 0 10px; border-radius: 6px; font-size: 16px;
  border: 1px solid var(--border); background: var(--surface); min-width: 0; width: 100%; max-width: 340px; flex: 1 1 220px;
}
@media (max-width: 640px) {
  .controls { justify-content: flex-start; width: 100%; }
  select#camp-select { max-width: 100%; flex-basis: 100%; }
  .filter-btn { font-size: 12px; padding: 0 10px; }
}

main { max-width: 1440px; margin: 0 auto; padding: 16px 20px 40px; display: flex; flex-direction: column; gap: 16px; }
.kpi-strip {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 0; background: var(--surface); border: 1px solid var(--border); border-radius: 4px;
}
.kpi { padding: 12px 16px; border-right: 1px solid var(--border-soft); border-bottom: 1px solid var(--border-soft); }
.kpi .label { font-size: 12px; color: var(--muted); }
.kpi .value { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; margin-top: 2px; }

.grid-main { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(320px, 0.85fr); gap: 16px; align-items: start; }
@media (max-width: 1024px) { .grid-main { grid-template-columns: 1fr; } }

section.panel { background: var(--surface); border: 1px solid var(--border); border-radius: 4px; overflow: hidden; }
section.panel > .panel-head {
  padding: 10px 14px; border-bottom: 1px solid var(--border-soft);
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
}
section.panel > .panel-head h2 { margin: 0; font-size: 14px; font-weight: 600; }
.legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 12px; color: var(--muted); align-items: center; }
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.dot-swatch { width: 10px; height: 10px; display: inline-block; border-radius: 50%; }
.sq-swatch { width: 10px; height: 10px; display: inline-block; }
.tr-swatch { width: 0; height: 0; border-left: 5px solid transparent; border-right: 5px solid transparent; border-bottom: 10px solid var(--muted); display: inline-block; }

.svg-wrap { width: 100%; padding: 8px 12px 12px; }
svg#phase-svg { width: 100%; height: auto; display: block; }

.inspector-body { padding: 14px; display: flex; flex-direction: column; gap: 12px; }
.kv-row { display: grid; grid-template-columns: 112px 1fr; gap: 8px; font-size: 13px; border-bottom: 1px solid var(--border-soft); padding-bottom: 6px; }
.kv-row .k { color: var(--muted); font-size: 12px; }
.pill {
  display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 12px;
  font-family: var(--mono); background: var(--bg); border: 1px solid var(--border-soft); margin: 0 4px 4px 0;
}
.pill.accent { background: var(--accent-soft); border-color: #99f6e4; color: var(--accent-ink); }
.pill.warn { background: var(--warn-bg); border-color: #fcd34d; color: var(--warn-ink); }
.pill.bad { background: var(--bad-bg); border-color: #fca5a5; color: var(--bad-ink); }

pre.diff {
  margin: 0; padding: 10px 12px; background: #18181b; color: #f4f4f5;
  font-family: var(--mono); font-size: 12px; line-height: 1.45; overflow-x: auto; border-radius: 4px; max-height: 260px;
}
pre.diff .add { color: #5eead4; }
pre.diff .rem { color: #fca5a5; }

.case-bars { display: flex; flex-direction: column; gap: 6px; }
.case-bar-row { display: grid; grid-template-columns: 64px 1fr 68px; gap: 8px; align-items: center; font-size: 12px; font-variant-numeric: tabular-nums; }
.bar-track { height: 10px; background: var(--border-soft); border-radius: 2px; overflow: hidden; }
.bar-fill { height: 100%; background: var(--accent); }

.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border-soft); vertical-align: top; }
th { font-size: 12px; color: var(--muted); font-weight: 600; background: #fafafa; white-space: nowrap; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
tbody tr.step-row { cursor: pointer; }
tbody tr.step-row.selected { background: var(--accent-soft); }
.mono { font-family: var(--mono); font-size: 12px; }
.muted { color: var(--muted); }
</style>
</head>
<body>
<header class="topbar">
  <h1>Trajectory White-Box Inspector</h1>
  <div class="controls">
    <button class="filter-btn active" data-filter="all" type="button">All</button>
    <button class="filter-btn" data-filter="high" type="button">Confirmed &ge;95x</button>
    <button class="filter-btn" data-filter="low" type="button">Plateau &lt;60x</button>
    <button class="filter-btn" data-filter="void" type="button">Void Cutoff</button>
    <select id="camp-select" aria-label="Campaign"></select>
  </div>
</header>
<main>
  <div class="kpi-strip" id="kpi-strip"></div>
  <div class="grid-main">
    <section class="panel">
      <div class="panel-head">
        <h2>Physical Phase Map (Spills vs Speedup)</h2>
        <div class="legend" data-ui-content="chart-legend">
          <span class="legend-item"><span class="dot-swatch" style="background:#0f766e"></span>split_kv_2stage</span>
          <span class="legend-item"><span class="sq-swatch" style="background:#52525b"></span>single_cta_fused</span>
          <span class="legend-item"><span class="tr-swatch"></span>two_pass_materialized</span>
        </div>
      </div>
      <div class="svg-wrap">
        <svg id="phase-svg" viewBox="0 0 760 400" role="img" aria-label="Physical phase map of register spills versus speedup"></svg>
      </div>
    </section>
    <section class="panel">
      <div class="panel-head">
        <h2 id="inspector-title">Step Inspector</h2>
        <span class="mono muted" id="inspector-seq"></span>
      </div>
      <div class="inspector-body" id="inspector-body"></div>
    </section>
  </div>

  <section class="panel">
    <div class="panel-head">
      <h2>Step Causal DAG</h2>
      <span class="mono muted" id="dag-meta" data-ui-content="data-summary"></span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Seq</th>
            <th>Parent</th>
            <th>Purpose / Verdict</th>
            <th class="num">Speedup</th>
            <th class="num">ΔPar</th>
            <th class="num">Regs / Spills</th>
            <th>Topology &amp; Structural Delta</th>
            <th>Injected Refs</th>
            <th>Role</th>
          </tr>
        </thead>
        <tbody id="dag-tbody"></tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <h2>Injected Knowledge &amp; Hint Causal Attribution</h2>
      <span class="mono muted" id="attr-scope" data-ui-content="data-summary"></span>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Ref</th>
            <th>Kind</th>
            <th class="num">Exposures</th>
            <th class="num">Gains</th>
            <th class="num">Spill Drops</th>
            <th class="num">Regress/Fail</th>
            <th class="num">Best ΔPar</th>
          </tr>
        </thead>
        <tbody id="attr-tbody"></tbody>
      </table>
    </div>
  </section>
</main>
<script id="audit-data" type="application/json">` + safeJSON + `</script>
<script>
(function(){
  const DATA = JSON.parse(document.getElementById("audit-data").textContent);
  const CAMPS = (DATA.campaigns || []).filter(c => c.white_box && (c.white_box.steps || []).length > 0);
  let activeFilter = "all";
  let activeCampID = CAMPS.length ? CAMPS[0].campaign_id : "";
  let selectedStepKey = "";

  const $ = id => document.getElementById(id);
  const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, m => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[m]));

  function campMatches(c) {
    const wb = c.white_box || {};
    const sp = wb.confirmed_or_champ_speedup || 0;
    if (activeFilter === "high") return sp >= 95;
    if (activeFilter === "low") return sp > 0 && sp < 60;
    if (activeFilter === "void") return !!wb.deadline_void_winner_id;
    return true;
  }

  function filteredCamps() { return CAMPS.filter(campMatches); }
  function currentCamp() {
    const list = filteredCamps();
    let c = list.find(x => x.campaign_id === activeCampID);
    if (!c && list.length) { c = list[0]; activeCampID = c.campaign_id; }
    return c || null;
  }

  function roleClass(role) {
    if (role === "kb_guided_breakthrough" || role === "spill_collapse" || role === "breakthrough") return "pill accent";
    if (role === "quick_win_void_cutoff" || role === "quick_score_flip") return "pill warn";
    if (role === "t0_or_compile_reject" || role === "check_fail") return "pill bad";
    return "pill";
  }

  function renderKPIs(list) {
    const totalSubs = list.reduce((a, c) => a + ((c.funnel_efficiency && c.funnel_efficiency.total_submissions) || 0), 0);
    const bt = list.reduce((a, c) => a + ((c.white_box.breakthrough_step_ids || []).length), 0);
    const sc = list.reduce((a, c) => a + ((c.white_box.spill_collapse_step_ids || []).length), 0);
    const voidLosses = list.filter(c => c.white_box.deadline_void_winner_id).length;
    const kbGains = list.reduce((a, c) => a + c.white_box.steps.filter(s => s.causal_role === "kb_guided_breakthrough").length, 0);
    const items = [
      ["Campaigns", list.length],
      ["Submissions", totalSubs],
      ["Breakthroughs", bt],
      ["Spill Collapses", sc],
      ["KB-Guided Gains", kbGains],
      ["Void Cutoffs", voidLosses],
    ];
    $("kpi-strip").innerHTML = items.map(([l, v]) => '<div class="kpi"><div class="label">' + esc(l) + '</div><div class="value">' + esc(v) + '</div></div>').join("");
  }

  function renderSelect(list) {
    const sel = $("camp-select");
    sel.innerHTML = list.map(c => {
      const sp = (c.white_box.confirmed_or_champ_speedup || 0).toFixed(2) + "x";
      const tag = c.white_box.deadline_void_winner_id ? " [VOID]" : "";
      return '<option value="' + esc(c.campaign_id) + '"' + (c.campaign_id === activeCampID ? " selected" : "") + '>' + esc(c.campaign_id + " (" + sp + ")" + tag) + '</option>';
    }).join("");
  }

  function xForSpill(sp) {
    const padL = 62, padR = 24, W = 760;
    const v = sp == null ? 0 : Math.max(0, Math.min(4200, sp));
    const t = Math.log1p(v) / Math.log1p(4200);
    return padL + t * (W - padL - padR);
  }
  function yForSpeed(s, maxS) {
    const padT = 22, padB = 46, H = 400;
    const v = Math.max(0, Math.min(maxS, s));
    return H - padB - (v / maxS) * (H - padT - padB);
  }

  function renderPhaseMap(list, cur) {
    const svg = $("phase-svg");
    const padL = 62, padR = 24, padT = 22, padB = 46, W = 760, H = 400;
    let maxS = 140;
    for (const c of list) {
      for (const st of c.white_box.steps) {
        if (st.speedup_vs_root > maxS) maxS = Math.ceil(st.speedup_vs_root / 20) * 20;
      }
    }
    const out = [];
    // Regime guide bands
    const spillTicks = [0, 50, 200, 1000, 2000, 4000];
    for (const t of spillTicks) {
      const x = xForSpill(t);
      out.push('<line x1="' + x + '" y1="' + padT + '" x2="' + x + '" y2="' + (H - padB) + '" stroke="#e4e4e7" stroke-width="1"/>');
      out.push('<text x="' + x + '" y="' + (H - padB + 18) + '" font-size="12" fill="#52525b" text-anchor="middle">' + t + '</text>');
    }
    for (let s = 0; s <= maxS; s += (maxS <= 160 ? 20 : 40)) {
      const y = yForSpeed(s, maxS);
      out.push('<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" stroke="#e4e4e7" stroke-width="1"/>');
      out.push('<text x="' + (padL - 8) + '" y="' + (y + 4) + '" font-size="12" fill="#52525b" text-anchor="end">' + s + 'x</text>');
    }
    out.push('<line x1="' + padL + '" y1="' + (H - padB) + '" x2="' + (W - padR) + '" y2="' + (H - padB) + '" stroke="#71717a" stroke-width="1.2"/>');
    out.push('<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + (H - padB) + '" stroke="#71717a" stroke-width="1.2"/>');
    out.push('<text x="' + ((padL + W - padR) / 2) + '" y="' + (H - 8) + '" font-size="12" fill="#52525b" text-anchor="middle">n_spills (log1p scale)</text>');
    out.push('<text x="16" y="' + ((padT + H - padB) / 2) + '" font-size="12" fill="#52525b" text-anchor="middle" transform="rotate(-90 16 ' + ((padT + H - padB) / 2) + ')">Speedup vs baseline</text>');

    // Active campaign trajectory path
    if (cur) {
      const pts = cur.white_box.steps.filter(s => s.purpose !== "confirm" && s.speedup_vs_root > 0 && s.n_spills != null);
      if (pts.length >= 2) {
        const d = pts.map((p, idx) => (idx ? "L" : "M") + xForSpill(p.n_spills).toFixed(1) + "," + yForSpeed(p.speedup_vs_root, maxS).toFixed(1)).join(" ");
        out.push('<path d="' + d + '" fill="none" stroke="#0f766e" stroke-width="2" stroke-opacity="0.6"/>');
      }
    }

    // All points across filtered campaigns
    for (const c of list) {
      const isCur = cur && c.campaign_id === cur.campaign_id;
      for (const st of c.white_box.steps) {
        if (st.purpose === "confirm" || !(st.speedup_vs_root > 0) || st.n_spills == null) continue;
        const x = xForSpill(st.n_spills);
        const y = yForSpeed(st.speedup_vs_root, maxS);
        const key = c.campaign_id + "::" + st.id;
        const isSel = key === selectedStepKey;
        const topo = (st.structure && st.structure.parallel_topology) || "";
        const fill = topo === "split_kv_2stage" ? "#0f766e" : "#52525b";
        const op = isSel ? 1 : (isCur ? 0.92 : 0.30);
        const sz = isSel ? 7.5 : (isCur ? 5.8 : 4.2);
        const stroke = isSel ? "#18181b" : "#ffffff";
        const sw = isSel ? 2.2 : 1;
        const tip = esc(c.campaign_id + " s" + String(st.seq).padStart(2, "0") + " " + st.speedup_vs_root.toFixed(2) + "x spills=" + st.n_spills + " " + topo + " [" + st.causal_role + "]");
        if (topo === "two_pass_materialized") {
          const pts = x + "," + (y - sz - 1) + " " + (x - sz - 1) + "," + (y + sz) + " " + (x + sz + 1) + "," + (y + sz);
          out.push('<polygon data-camp="' + esc(c.campaign_id) + '" data-step="' + esc(st.id) + '" points="' + pts + '" fill="' + fill + '" fill-opacity="' + op + '" stroke="' + stroke + '" stroke-width="' + sw + '" style="cursor:pointer"><title>' + tip + '</title></polygon>');
        } else if (topo === "single_cta_fused" || topo === "persistent_grid") {
          out.push('<rect data-camp="' + esc(c.campaign_id) + '" data-step="' + esc(st.id) + '" x="' + (x - sz) + '" y="' + (y - sz) + '" width="' + (sz * 2) + '" height="' + (sz * 2) + '" fill="' + fill + '" fill-opacity="' + op + '" stroke="' + stroke + '" stroke-width="' + sw + '" style="cursor:pointer"><title>' + tip + '</title></rect>');
        } else {
          out.push('<circle data-camp="' + esc(c.campaign_id) + '" data-step="' + esc(st.id) + '" cx="' + x + '" cy="' + y + '" r="' + sz + '" fill="' + fill + '" fill-opacity="' + op + '" stroke="' + stroke + '" stroke-width="' + sw + '" style="cursor:pointer"><title>' + tip + '</title></circle>');
        }
      }
    }
    svg.innerHTML = out.join("");
    svg.querySelectorAll("[data-step]").forEach(el => {
      el.addEventListener("click", () => {
        activeCampID = el.getAttribute("data-camp");
        selectedStepKey = activeCampID + "::" + el.getAttribute("data-step");
        render();
      });
    });
  }

  function renderInspector(cur) {
    const body = $("inspector-body");
    if (!cur) { $("inspector-seq").textContent = ""; body.innerHTML = '<div class="muted">No matching campaigns.</div>'; return; }
    let st = cur.white_box.steps.find(s => (cur.campaign_id + "::" + s.id) === selectedStepKey);
    if (!st) {
      st = cur.white_box.steps.find(s => s.causal_role === "quick_win_void_cutoff") ||
           cur.white_box.steps.find(s => s.causal_role === "kb_guided_breakthrough") ||
           cur.white_box.steps.find(s => s.causal_role === "spill_collapse") ||
           cur.white_box.steps[cur.white_box.steps.length - 1];
      if (st) selectedStepKey = cur.campaign_id + "::" + st.id;
    }
    if (!st) { body.innerHTML = '<div class="muted">No steps.</div>'; return; }
    $("inspector-title").textContent = cur.campaign_id;
    $("inspector-seq").textContent = "s" + String(st.seq).padStart(2, "0") + " · " + st.purpose + "/" + st.verdict;
    const refs = (st.injected_refs || []).map(r => '<span class="pill accent">' + esc(r) + '</span>').join("") || '<span class="muted">None</span>';
    const deltas = (st.structural_delta || []).map(d => '<span class="pill">' + esc(d) + '</span>').join("") || '<span class="muted">No structural diff</span>';
    const rs = (st.n_regs != null || st.n_spills != null) ? (String(st.n_regs == null ? "?" : st.n_regs) + " regs / " + String(st.n_spills == null ? "?" : st.n_spills) + " spills" + (st.delta_spills ? " (" + (st.delta_spills > 0 ? "+" : "") + st.delta_spills + ")" : "")) : "-";
    const diffHTML = st.diff_excerpt
      ? '<pre class="diff">' + st.diff_excerpt.split("\n").map(line => {
          if (line.startsWith("+ ")) return '<div class="add">' + esc(line) + '</div>';
          if (line.startsWith("- ")) return '<div class="rem">' + esc(line) + '</div>';
          return '<div>' + esc(line) + '</div>';
        }).join("") + '</pre>'
      : '<div class="muted">No changed structural lines vs parent.</div>';

    let caseHTML = "";
    const cEntries = Object.entries(st.case_speedups || {}).sort((a, b) => Number(a[0]) - Number(b[0]));
    if (cEntries.length) {
      const mx = Math.max(...cEntries.map(e => e[1]), 1);
      caseHTML = '<div><div class="k muted" style="font-size:12px;margin-bottom:4px">Per-case speedup vs baseline</div><div class="case-bars">' +
        cEntries.map(([k, v]) => '<div class="case-bar-row"><span class="mono">case ' + esc(k) + '</span><div class="bar-track"><div class="bar-fill" style="width:' + Math.min(100, (v / mx) * 100).toFixed(1) + '%"></div></div><span class="mono" style="text-align:right">' + v.toFixed(1) + 'x</span></div>').join("") +
        '</div></div>';
    }
    body.innerHTML =
      '<div class="kv-row"><div class="k">Causal Role</div><div><span class="' + roleClass(st.causal_role) + '">' + esc(st.causal_role) + '</span> <span class="pill">' + esc(st.physical_regime || "-") + '</span></div></div>' +
      '<div class="kv-row"><div class="k">Speedup</div><div class="mono">' + (st.speedup_vs_root ? st.speedup_vs_root.toFixed(2) + "x" : "-") + (st.delta_vs_parent_pct ? " (" + (st.delta_vs_parent_pct > 0 ? "+" : "") + st.delta_vs_parent_pct.toFixed(1) + "% vs parent)" : "") + '</div></div>' +
      '<div class="kv-row"><div class="k">Resources</div><div class="mono">' + esc(rs) + (st.gpu_seconds ? " · " + st.gpu_seconds.toFixed(1) + "s GPU" : "") + '</div></div>' +
      '<div class="kv-row"><div class="k">Hypothesis</div><div>' + esc(st.hypothesis || "(none)") + '</div></div>' +
      '<div class="kv-row"><div class="k">Injected Refs</div><div>' + refs + '</div></div>' +
      '<div class="kv-row"><div class="k">Code Delta</div><div>' + deltas + '</div></div>' +
      diffHTML + caseHTML;
  }

  function renderDAG(cur) {
    const tbody = $("dag-tbody");
    if (!cur) { $("dag-meta").textContent = ""; tbody.innerHTML = ""; return; }
    const wb = cur.white_box;
    $("dag-meta").textContent = (wb.dominant_regime || "unknown") + " · champ " + (wb.confirmed_or_champ_speedup || 0).toFixed(2) + "x · peak quick " + (wb.peak_quick_speedup || 0).toFixed(2) + "x";
    tbody.innerHTML = wb.steps.map(st => {
      const key = cur.campaign_id + "::" + st.id;
      const par = (st.parent_id && st.parent_id !== "root" && st.parent_id.startsWith(cur.campaign_id + "-")) ? st.parent_id.slice(cur.campaign_id.length + 1) : (st.parent_id || "-");
      const rs = (st.n_regs != null || st.n_spills != null) ? (String(st.n_regs == null ? "?" : st.n_regs) + "/" + String(st.n_spills == null ? "?" : st.n_spills) + (st.delta_spills ? " (" + (st.delta_spills > 0 ? "+" : "") + st.delta_spills + ")" : "")) : "-";
      const topo = (st.structure && st.structure.parallel_topology) || "-";
      const dTxt = (st.structural_delta || []).slice(0, 3).join(", ");
      const refs = (st.injected_refs || []).map(r => r.replace("karsi::", "")).slice(0, 2).join(", ") + ((st.injected_refs || []).length > 2 ? " +" + ((st.injected_refs || []).length - 2) : "");
      return '<tr class="step-row' + (key === selectedStepKey ? " selected" : "") + '" data-step-key="' + esc(key) + '">' +
        '<td class="mono">s' + String(st.seq).padStart(2, "0") + '</td>' +
        '<td class="mono muted">' + esc(par) + '</td>' +
        '<td class="mono">' + esc(st.purpose + "/" + st.verdict) + '</td>' +
        '<td class="num mono">' + (st.speedup_vs_root ? st.speedup_vs_root.toFixed(2) + "x" : "-") + '</td>' +
        '<td class="num mono">' + (st.delta_vs_parent_pct ? (st.delta_vs_parent_pct > 0 ? "+" : "") + st.delta_vs_parent_pct.toFixed(1) + "%" : "-") + '</td>' +
        '<td class="num mono">' + esc(rs) + '</td>' +
        '<td class="mono">' + esc(topo + (dTxt ? " · " + dTxt : "")) + '</td>' +
        '<td class="mono muted">' + esc(refs || "-") + '</td>' +
        '<td><span class="' + roleClass(st.causal_role) + '">' + esc(st.causal_role) + '</span></td>' +
        '</tr>';
    }).join("");
    tbody.querySelectorAll("tr.step-row").forEach(tr => {
      tr.addEventListener("click", () => {
        selectedStepKey = tr.getAttribute("data-step-key");
        render();
      });
    });
  }

  function renderAttribution(list) {
    const map = new Map();
    for (const c of list) {
      for (const st of c.white_box.steps) {
        if (st.purpose === "confirm" || !(st.injected_refs || []).length) continue;
        const seen = new Set();
        for (const r of st.injected_refs) {
          if (seen.has(r)) continue;
          seen.add(r);
          let a = map.get(r);
          if (!a) {
            const kind = r.startsWith("kb_idx:") ? "kb_index" : r.startsWith("kb:") ? "kb_card" : (r.startsWith("pb-") || r.startsWith("pb:")) ? "playbook" : r.startsWith("hw_get:") ? "hw_profile" : "hint_or_rubric";
            a = { ref: r, kind, exp: 0, gain: 0, drop: 0, reg: 0, best: 0 };
            map.set(r, a);
          }
          a.exp++;
          if (st.causal_role === "t0_or_compile_reject" || st.causal_role === "check_fail" || st.causal_role === "slower_probe" || st.causal_role === "quick_score_flip") {
            a.reg++;
          } else if (st.verdict === "GAIN" || st.verdict === "PASS_FASTER") {
            a.gain++;
          } else if (st.verdict === "PASS_SLOWER_THAN_PARENT" || st.verdict === "REGRESSION_VS_PARENT" || st.verdict === "REGRESSION" || st.verdict.startsWith("FAIL_") || st.verdict.startsWith("INCORRECT") || st.verdict === "COMPILE_ERROR" || st.verdict === "SANITIZER_ERROR" || st.verdict === "REJECTED_T0") {
            a.reg++;
          }
          if (st.delta_spills != null && st.delta_spills <= -256) a.drop++;
          if ((st.delta_vs_parent_pct || 0) > a.best) a.best = st.delta_vs_parent_pct;
        }
      }
    }
    const rows = Array.from(map.values()).sort((a, b) => (b.drop - a.drop) || (b.exp - a.exp) || a.ref.localeCompare(b.ref));
    $("attr-scope").textContent = list.length + " campaign(s) · " + rows.length + " unique ref(s)";
    $("attr-tbody").innerHTML = rows.map(a =>
      '<tr><td class="mono">' + esc(a.ref) + '</td><td class="mono muted">' + esc(a.kind) + '</td>' +
      '<td class="num mono">' + a.exp + '</td><td class="num mono">' + a.gain + '</td>' +
      '<td class="num mono">' + a.drop + '</td><td class="num mono">' + a.reg + '</td>' +
      '<td class="num mono">' + (a.best >= 0 ? "+" : "") + a.best.toFixed(1) + '%</td></tr>'
    ).join("") || '<tr><td colspan="7" class="muted">No injected refs recorded.</td></tr>';
  }

  function render() {
    const list = filteredCamps();
    const cur = currentCamp();
    renderKPIs(list);
    renderSelect(list);
    renderPhaseMap(list, cur);
    renderInspector(cur);
    renderDAG(cur);
    renderAttribution(list);
  }

  document.querySelectorAll(".filter-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.getAttribute("data-filter");
      selectedStepKey = "";
      render();
    });
  });
  $("camp-select").addEventListener("change", e => {
    activeCampID = e.target.value;
    selectedStepKey = "";
    render();
  });
  render();
})();
</script>
</body>
</html>
`
}
