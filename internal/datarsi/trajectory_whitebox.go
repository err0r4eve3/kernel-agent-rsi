package datarsi

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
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
	case strings.HasPrefix(ref, "kb_hit:"):
		return "kb_hit"
	case strings.HasPrefix(ref, "pb-") || strings.HasPrefix(ref, "pb:"):
		return "playbook"
	case strings.HasPrefix(ref, "hw_get:") || strings.HasPrefix(ref, "hw:"):
		return "hw_profile"
	default:
		return "hint_or_rubric"
	}
}

// isReceivedKBRef reports whether the agent saw the text of a card, opened or as a search hit.
func isReceivedKBRef(ref string) bool {
	return strings.HasPrefix(ref, "kb:") || strings.HasPrefix(ref, "kb_hit:")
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
		_, _, ex := diffLinesSummary("", curSrc)
		return []string{"topo:" + cur.ParallelTopology, fmt.Sprintf("lines:%d", cur.SourceLines)}, ex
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
	countLines := func(lines []string) map[string]int {
		counts := make(map[string]int)
		for _, l := range lines {
			if t := strings.TrimRight(l, "\r"); strings.TrimSpace(t) != "" {
				counts[t]++
			}
		}
		return counts
	}
	collectDiff := func(lines []string, other map[string]int, prefix string) (int, []string) {
		seen := make(map[string]int)
		var count int
		var keys []string
		for _, l := range lines {
			t := strings.TrimRight(l, "\r")
			if strings.TrimSpace(t) == "" {
				continue
			}
			if other[t] > seen[t] {
				seen[t]++
				continue
			}
			count++
			if isStructuralLine(t) && len(keys) < 9 {
				keys = append(keys, prefix+clipText(strings.TrimSpace(t), 120))
			}
		}
		return count, keys
	}
	pLines := strings.Split(parentSrc, "\n")
	cLines := strings.Split(curSrc, "\n")
	pCount, cCount := countLines(pLines), countLines(cLines)
	removed, keyRem := collectDiff(pLines, cCount, "- ")
	added, keyAdd := collectDiff(cLines, pCount, "+ ")
	return added, removed, clipDiffExcerpt(strings.Join(append(keyRem, keyAdd...), "\n"))
}

func clipDiffExcerpt(s string) string {
	const maxLen = 1800
	if len(s) <= maxLen {
		return s
	}
	return verify.ClipHead(s, maxLen) + "\n..."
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
			if isReceivedKBRef(ref) || strings.HasPrefix(ref, "pb-") || strings.HasPrefix(ref, "pb:") {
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
					if isReceivedKBRef(ref) {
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
