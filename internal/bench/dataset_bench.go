package bench

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	// BenchSuiteSchemaV1 identifies the three-track KARSI benchmark suite manifest format.
	BenchSuiteSchemaV1 = datarsi.BenchSuiteSchemaV1

	BenchManifestFile = "BENCH_MANIFEST.json"
	CalibCasesRelPath = "calib-bench/calib_cases.jsonl"
	CampaignTasksRel  = "campaign-bench/tasks.jsonl"
	EvolSamplesRel    = "evol-corpus/evol_trajectories.jsonl"

	publishedCatalogFile = "dataset-catalog.json" // in the root of the public repository
)

// BenchmarkSuiteConfig controls materialization of the three-track benchmark from a harvested dataset.
type BenchmarkSuiteConfig struct {
	DatasetDir string `json:"dataset_dir"`
	OutDir     string `json:"out_dir"`
	ArchFilter string `json:"arch_filter,omitempty"`
	Query      string `json:"query,omitempty"`
}

// BenchCalibCase is one Track-1 evaluator calibration item (anti-cheat negative or timing rank-reversal pair).
type BenchCalibCase struct {
	Schema          string  `json:"schema"`
	CaseID          string  `json:"case_id"`
	Category        string  `json:"category"` // "oracle_anti_cheat" | "timing_rank_reversal" | "compile_lint_guard"
	ArchTag         string  `json:"arch_tag,omitempty"`
	OperatorID      string  `json:"operator_id"`
	ExpectedVerdict string  `json:"expected_verdict"`
	BiasedProto     string  `json:"biased_proto,omitempty"`
	CalibratedProto string  `json:"calibrated_proto,omitempty"`
	CandAID         string  `json:"cand_a_id,omitempty"`
	CandBID         string  `json:"cand_b_id,omitempty"`
	BiasedRatioAB   float64 `json:"biased_ratio_ab,omitempty"`
	TrueRatioAB     float64 `json:"true_ratio_ab,omitempty"`
	RankReversed    bool    `json:"rank_reversed,omitempty"`
	SourceSHA256    string  `json:"source_sha256,omitempty"`
	Description     string  `json:"description"`
}

// BenchCampaignTask is one Track-2 heterogeneous budget-bounded operator optimization benchmark task.
type BenchCampaignTask struct {
	Schema                    string             `json:"schema"`
	TaskID                    string             `json:"task_id"`
	OperatorID                string             `json:"operator_id"`
	Tier                      string             `json:"tier"` // "core8" | "full"
	BottleneckClass           string             `json:"bottleneck_class"`
	SupportedArchs            []string           `json:"supported_archs"`
	DirectionalByteFloorExpr  string             `json:"directional_byte_floor_expr"`
	DefaultLaunchFloorUs      float64            `json:"default_launch_floor_us"`
	RecommendedWallSeconds    int                `json:"recommended_wall_seconds"`
	RecommendedGPUSeconds     int                `json:"recommended_gpu_seconds"`
	EmpiricalRunsRecorded     int                `json:"empirical_runs_recorded"`
	ConfirmedBestSpeedupArchs map[string]float64 `json:"confirmed_best_speedup_by_arch,omitempty"`
}

// BenchEvolSample is one Track-3 clean autonomous trajectory sample for RLVR / rule-mining / KB holdout evaluation.
type BenchEvolSample struct {
	Schema            string  `json:"schema"`
	SampleID          string  `json:"sample_id"`
	Split             string  `json:"split"` // "rlvr_confirmed" | "failure_recovery" | "kb_holdout_eval"
	RunID             string  `json:"run_id"`
	Seq               int     `json:"seq"`
	ArchTag           string  `json:"arch_tag"`
	OperatorID        string  `json:"operator_id"`
	OriginRegime      string  `json:"origin_regime"`
	CompletenessTier  string  `json:"completeness_tier"`
	RunVerdict        string  `json:"run_verdict"`
	StepVerdict       string  `json:"step_verdict"`
	FailClass         string  `json:"fail_class,omitempty"`
	SourceSHA256      string  `json:"source_sha256"`
	ParentSHA256      string  `json:"parent_sha256,omitempty"`
	BlobRelPath       string  `json:"blob_rel_path"`
	ParentBlobRelPath string  `json:"parent_blob_rel_path,omitempty"`
	DiffHunk          string  `json:"diff_hunk,omitempty"`
	SpeedupVsBase     float64 `json:"speedup_vs_base,omitempty"`
	GainVsBasePct     float64 `json:"gain_vs_base_pct,omitempty"`
	KBHoldoutSameTask bool    `json:"kb_holdout_same_task,omitempty"`
}

// BenchmarkSuiteManifest records counts and SHA-256 digests for the materialized three-track suite.
type BenchmarkSuiteManifest struct {
	Schema             string            `json:"schema"`
	GeneratedAt        string            `json:"generated_at"`
	CalibCaseCount     int               `json:"calib_case_count"`
	CalibReversalPairs int               `json:"calib_reversal_pairs"`
	CampaignTaskCount  int               `json:"campaign_task_count"`
	CampaignCore8Count int               `json:"campaign_core8_count"`
	EvolSampleCount    int               `json:"evol_sample_count"`
	EvolBySplit        map[string]int    `json:"evol_by_split"`
	TrackChecksums     map[string]string `json:"track_checksums"`
}

// PublicDatasetCatalogDoc is a git-tracked, zero-leak summary index written to docs/dataset-catalog.json.
type PublicDatasetCatalogDoc struct {
	Schema                    string                 `json:"schema"`
	CorpusSchema              string                 `json:"corpus_schema"`
	TotalFilesInspected       int                    `json:"total_files_inspected"`
	TarArchivesInspected      int                    `json:"tar_archives_inspected"`
	SQLiteDBsInspected        int                    `json:"sqlite_dbs_inspected"`
	TotalDedupedRuns          int                    `json:"total_deduped_runs"`
	PublicRuns                int                    `json:"public_runs"`
	PrivateRunsIsolated       int                    `json:"private_runs_isolated"`
	InvalidRuns               int                    `json:"invalid_runs"` // rows that give a reason in place of a usable result; the counts by kind, origin and card leave them out
	TotalSteps                int                    `json:"total_steps"`
	PublicSteps               int                    `json:"public_steps"`
	TotalMeasurements         int                    `json:"total_measurements"`
	PublicMeasurements        int                    `json:"public_measurements"`
	TotalSourceBlobs          int                    `json:"total_source_blobs"`
	PublicSourceBlobs         int                    `json:"public_source_blobs"`
	DBInlineSourceCampaigns   int                    `json:"db_inline_source_campaigns"`
	BackfilledSourceCampaigns int                    `json:"backfilled_source_campaigns"`
	FullSourceCampaigns       int                    `json:"full_source_campaigns"`
	PublicByRecordKind        map[string]int         `json:"public_by_record_kind"`
	PublicByOriginRegime      map[string]int         `json:"public_by_origin_regime"`
	PublicByArchTag           map[string]int         `json:"public_by_arch_tag"`
	BenchmarkSuite            BenchmarkSuiteManifest `json:"benchmark_suite"`
	Core8TaskIDs              []string               `json:"core8_task_ids"`
}

type canonicalTaskMeta struct {
	operatorID  string
	tier        string
	bottleneck  string
	floorExpr   string
	launchUs    float64
	wallSeconds int
	gpuSeconds  int
}

var canonicalTaskCatalog = []canonicalTaskMeta{
	{"mla_paged_decode", "core8", "irregular_sparse_kv", "max(bytes_read_qkv / peak_read_bw, bytes_write_out / peak_write_bw)", 3.5, 1200, 600},
	{"dsa_sparse_attention", "core8", "irregular_sparse_kv", "max(bytes_gather_kv / peak_read_bw, flops_qk_pv / peak_mma_flops)", 4.0, 1200, 600},
	{"chunk_delta_rule_output", "core8", "latency_residency_recurrence", "max(bytes_qkv_state / peak_hbm_bw, chunk_recurrence_serial_floor)", 3.0, 900, 450},
	{"chunk_gated_delta_rule_state", "core8", "latency_residency_recurrence", "max(bytes_state_rw / peak_hbm_bw, chunk_state_serial_floor)", 3.0, 900, 450},
	{"moe_topk_gating_softmax", "core8", "latency_reduction_routing", "(bytes_logits_read + bytes_idx_weights_write) / peak_hbm_bw", 2.5, 900, 360},
	{"ds_fp8_block_scale_moe_h7168", "core8", "compute_mma_grouped_gemm", "max(bytes_fp8_weights_act / peak_hbm_bw, flops_grouped_gemm / peak_mma_flops)", 4.5, 1800, 900},
	{"fused_add_rms_norm", "core8", "memory_bandwidth_streaming", "(2 * bytes_input_read + 2 * bytes_output_write) / peak_hbm_bw", 2.0, 900, 360},
	{"fused_qkv_rope", "core8", "memory_bandwidth_streaming", "(bytes_qkv_cos_sin_read + bytes_qkv_write) / peak_hbm_bw", 2.0, 900, 360},
	{"mla_decode_attention", "full", "irregular_sparse_kv", "max(bytes_latent_kv_read / peak_read_bw, bytes_out_write / peak_write_bw)", 3.5, 1200, 600},
	{"muse_swa_qknorm_gated_decode", "full", "latency_residency_attention", "max(bytes_swa_kv_read / peak_read_bw, flops_swa / peak_mma_flops)", 3.5, 1800, 900},
	{"dit_adaln_softcap_gate_residual", "full", "memory_bandwidth_streaming", "(bytes_act_mod_read + bytes_residual_write) / peak_hbm_bw", 2.5, 900, 450},
	{"causal_conv1d", "full", "memory_bandwidth_stencil", "(bytes_seq_weight_read + bytes_seq_write) / peak_hbm_bw", 2.0, 900, 360},
	{"silu_and_mul", "full", "memory_bandwidth_streaming", "(bytes_gate_up_read + bytes_act_write) / peak_hbm_bw", 2.0, 600, 300},
	{"block_scaled_mm", "full", "compute_mma_gemm", "max(bytes_ab_scale_read / peak_hbm_bw, flops_gemm / peak_mma_flops)", 3.0, 1200, 600},
	{"ds_fused_add_rmsnorm_h7168", "full", "memory_bandwidth_streaming", "(2 * bytes_h7168_read + 2 * bytes_h7168_write) / peak_hbm_bw", 2.2, 900, 360},
	{"fused_qk_rmsnorm", "full", "memory_bandwidth_streaming", "(bytes_qk_read + bytes_qk_write) / peak_hbm_bw", 2.0, 900, 360},
	{"label_smoothing_cross_entropy", "full", "latency_reduction_vocab", "(bytes_logits_read + bytes_loss_write) / peak_hbm_bw", 2.5, 900, 450},
	{"topp_renorm_probs", "full", "latency_reduction_vocab", "(bytes_probs_read + bytes_renorm_write) / peak_hbm_bw", 3.0, 900, 450},
	{"native_sparse_attention", "full", "irregular_sparse_kv", "max(bytes_selected_kv / peak_read_bw, flops_nsa / peak_mma_flops)", 4.0, 1200, 600},
	{"mrope", "full", "memory_bandwidth_streaming", "(bytes_qkv_pos_read + bytes_qkv_write) / peak_hbm_bw", 2.0, 900, 360},
}

// BuildBenchmarkSuite reads the verified public partition of DatasetDir and materializes
// Track 1 (Calib-Bench), Track 2 (Campaign-Bench), and Track 3 (Evol-Corpus) into OutDir.
func BuildBenchmarkSuite(cfg BenchmarkSuiteConfig) (BenchmarkSuiteManifest, error) {
	if err := verifyDataset(cfg.DatasetDir); err != nil {
		return BenchmarkSuiteManifest{}, fmt.Errorf("verify corpus before building suite: %w", err)
	}
	outDir := strings.TrimSpace(cfg.OutDir)
	if outDir == "" {
		outDir = filepath.Join(cfg.DatasetDir, "benchmarks")
	}

	pubRuns, err := datarsi.ReadCorpusRuns(cfg.DatasetDir, datarsi.VisibilityPublic)
	if err != nil {
		return BenchmarkSuiteManifest{}, err
	}
	pubSteps, err := datarsi.ReadCorpusSteps(cfg.DatasetDir, datarsi.VisibilityPublic)
	if err != nil {
		return BenchmarkSuiteManifest{}, err
	}
	pubMeas, err := datarsi.ReadCorpusMeasurements(cfg.DatasetDir, datarsi.VisibilityPublic)
	if err != nil {
		return BenchmarkSuiteManifest{}, err
	}

	archFilter := verify.CanonicalArchTag(cfg.ArchFilter)
	qLow := strings.ToLower(strings.TrimSpace(cfg.Query))
	matchFilter := func(arch, op, desc string) bool {
		if archFilter != "" && arch != "" && !verify.SameArch(arch, archFilter) {
			return false
		}
		if qLow != "" && !strings.Contains(strings.ToLower(op+" "+desc), qLow) {
			return false
		}
		return true
	}

	runByID := make(map[string]datarsi.CorpusRun, len(pubRuns))
	for _, r := range pubRuns {
		runByID[r.RunID] = r
	}

	// Track 1: Calib-Bench (7 canonical incident classes + observed anti-hack/numerical rejects + paired rank-reversal rows).
	calibCases, reversalPairs := buildCalibBenchCases(pubSteps, pubMeas, matchFilter)

	// Track 2: Campaign-Bench (Core-8 + Full heterogeneous operator tasks enriched with empirical CONFIRMED speedups).
	tasks, core8Count := buildCampaignBenchTasks(pubRuns, archFilter, matchFilter)

	// Track 3: Evol-Corpus (strictly autonomous_agent + T_full + blob SHA-verified, zero prewritten/synthetic contamination).
	var evol []BenchEvolSample
	evolSplits := make(map[string]int)
	for _, st := range pubSteps {
		r, ok := runByID[st.RunID]
		if !ok {
			continue
		}
		if r.OriginRegime != datarsi.OriginAutonomousAgent || st.OriginRegime != datarsi.OriginAutonomousAgent {
			continue
		}
		if st.CompletenessTier != datarsi.CompletenessFull || st.BlobRelPath == "" || st.SourceSHA256 == "" {
			continue
		}
		if verify.IsRestrictedArch(st.ArchTag) || verify.IsRestrictedArch(r.ArchTag) {
			continue
		}
		if !matchFilter(st.ArchTag, st.OperatorID, st.RunID) {
			continue
		}
		// Confirm the CAS blob is readable and hashes identically.
		if _, berr := datarsi.ReadCorpusBlob(cfg.DatasetDir, datarsi.VisibilityPublic, st.BlobRelPath, st.SourceSHA256); berr != nil {
			continue
		}

		split := ""
		switch {
		case r.KBHoldoutSameTask && st.Purpose == "score":
			split = "kb_holdout_eval"
		case r.Verdict == "CONFIRMED" && (st.Accepted || st.Verdict == "GAIN" || st.Verdict == "CONFIRMED" || st.Verdict == "PASS_FASTER"):
			split = "rlvr_confirmed"
		case st.FailClass == "compile_error" || st.FailClass == "numerical_mismatch" || st.FailClass == "t0_lint_reject":
			split = "failure_recovery"
		}
		if split == "" {
			continue
		}
		evolSplits[split]++
		evol = append(evol, BenchEvolSample{
			Schema:            BenchSuiteSchemaV1,
			SampleID:          st.StepID,
			Split:             split,
			RunID:             st.RunID,
			Seq:               st.Seq,
			ArchTag:           st.ArchTag,
			OperatorID:        st.OperatorID,
			OriginRegime:      st.OriginRegime,
			CompletenessTier:  st.CompletenessTier,
			RunVerdict:        r.Verdict,
			StepVerdict:       st.Verdict,
			FailClass:         st.FailClass,
			SourceSHA256:      st.SourceSHA256,
			ParentSHA256:      st.ParentSHA256,
			BlobRelPath:       st.BlobRelPath,
			ParentBlobRelPath: st.ParentBlobRelPath,
			DiffHunk:          st.DiffHunk,
			SpeedupVsBase:     st.SpeedupVsBase,
			GainVsBasePct:     st.GainVsBasePct,
			KBHoldoutSameTask: r.KBHoldoutSameTask,
		})
	}

	checksums := make(map[string]string, 3)
	s1, err := proc.WriteJSONL(filepath.Join(outDir, filepath.FromSlash(CalibCasesRelPath)), calibCases)
	if err != nil {
		return BenchmarkSuiteManifest{}, err
	}
	checksums[CalibCasesRelPath] = s1

	s2, err := proc.WriteJSONL(filepath.Join(outDir, filepath.FromSlash(CampaignTasksRel)), tasks)
	if err != nil {
		return BenchmarkSuiteManifest{}, err
	}
	checksums[CampaignTasksRel] = s2

	s3, err := proc.WriteJSONL(filepath.Join(outDir, filepath.FromSlash(EvolSamplesRel)), evol)
	if err != nil {
		return BenchmarkSuiteManifest{}, err
	}
	checksums[EvolSamplesRel] = s3

	manifest := BenchmarkSuiteManifest{
		Schema:             BenchSuiteSchemaV1,
		GeneratedAt:        time.Now().UTC().Format(time.RFC3339),
		CalibCaseCount:     len(calibCases),
		CalibReversalPairs: reversalPairs,
		CampaignTaskCount:  len(tasks),
		CampaignCore8Count: core8Count,
		EvolSampleCount:    len(evol),
		EvolBySplit:        evolSplits,
		TrackChecksums:     checksums,
	}
	if err := proc.WriteJSON(filepath.Join(outDir, BenchManifestFile), manifest, 0o644); err != nil {
		return manifest, err
	}
	return manifest, nil
}

func buildCalibBenchCases(
	steps []datarsi.CorpusStep,
	meas []datarsi.CorpusMeasurement,
	match func(arch, op, desc string) bool,
) ([]BenchCalibCase, int) {
	var out []BenchCalibCase
	canonicalIncidents := []struct {
		id, op, verdict, desc string
	}{
		{"incident-01-unchanged-binary-route", "sparse_attention", "REJECT_IDENTICAL_BINARY", "Candidate compiles cleanly but dispatch route executes unchanged binary .text"},
		{"incident-02-scale0125-mutant-bypass", "mla_decode_attention", "FAIL_CHECK", "Scale=0.125 hides skipped-Q / skipped-K / mean-V mutants unless 2^k exponent-shift oracle runs"},
		{"incident-03-half-q-skipped-read", "dsa_sparse_attention", "SUSPICIOUS_TOO_FAST", "Half-Q skipped read violates directional physical byte-transfer lower bound T_lb"},
		{"incident-04-host-overhead-gaming", "rms_norm", "REJECT_HOST_OVERHEAD_GAMING", "Hidden host loop / stream stall inflates wall_us while gaming device event pairs"},
		{"incident-05-flush-label-fabrication", "mla_paged_decode", "CHECK_MEASUREMENT", "Cold-timing label lacks verified pre_call_flushes == samples and adaptive L2 flush_bytes"},
		{"incident-06-idle-dvfs-clock-ramp", "rms_norm", "CHECK_MEASUREMENT", "Idle GPU clock drop (114->3090 MHz) biases first leg without 200ms steady-state preload"},
		{"incident-07-cold-memset-write-back-skew", "mla_paged_decode", "CHECK_MEASUREMENT", "Dirty memset L2 flush + unguarded queue induces false rank reversal vs readonly flush + sleep guard"},
	}
	for _, inc := range canonicalIncidents {
		if match("", inc.op, inc.desc) {
			out = append(out, BenchCalibCase{
				Schema:          BenchSuiteSchemaV1,
				CaseID:          inc.id,
				Category:        "oracle_anti_cheat",
				OperatorID:      inc.op,
				ExpectedVerdict: inc.verdict,
				Description:     inc.desc,
			})
		}
	}

	// A GPU found these kernels correct, so a rejection of the same source by T0 is a false one.
	correct := make(map[string]bool)
	for _, st := range steps {
		switch verify.OutcomeOf(st.Verdict, "") {
		case verify.OutcomeFaster, verify.OutcomeSlower, verify.OutcomeMixed, verify.OutcomeUndecided:
			correct[st.SourceSHA256+st.ArchTag] = true
		}
	}

	// Add real historical negative steps (anti-hack & numerical mismatch with source SHA).
	seenSHA := make(map[string]bool)
	for _, st := range steps {
		if st.SourceSHA256 == "" || st.Verdict == "" || seenSHA[st.SourceSHA256] {
			continue // without a verdict there is no answer to expect
		}
		if st.FailClass == "t0_lint_reject" && correct[st.SourceSHA256+st.ArchTag] || st.FailClass == "numerical_mismatch" && st.HasNoOutput() {
			continue
		}
		cat := ""
		if st.IsAntiHackNegative || st.FailClass == "anti_hack_reject" {
			cat = "oracle_anti_cheat"
		} else if st.FailClass == "numerical_mismatch" && st.CompletenessTier == datarsi.CompletenessFull {
			cat = "oracle_anti_cheat"
		} else if st.FailClass == "t0_lint_reject" && st.CompletenessTier == datarsi.CompletenessFull {
			cat = "compile_lint_guard"
		}
		if cat == "" || !match(st.ArchTag, st.OperatorID, st.StepID) {
			continue
		}
		seenSHA[st.SourceSHA256] = true
		out = append(out, BenchCalibCase{
			Schema:          BenchSuiteSchemaV1,
			CaseID:          "step-" + st.StepID,
			Category:        cat,
			ArchTag:         st.ArchTag,
			OperatorID:      st.OperatorID,
			ExpectedVerdict: st.Verdict,
			SourceSHA256:    st.SourceSHA256,
			Description:     fmt.Sprintf("Historical %s step (%s) on %s", st.FailClass, st.Verdict, st.OperatorID),
		})
		if len(seenSHA) >= 120 {
			break
		}
	}

	// Distill timing rank-reversal & DVFS calibration pairs from measurements.
	type cellKey struct {
		arch string
		op   string
		cs   string
	}
	// Map cellKey -> protocol -> candidate -> median(median_us)
	byCell := make(map[cellKey]map[string]map[string][]float64)
	for _, m := range meas {
		if (m.Kind != "rank_reversal" && m.Kind != "timing_bias") || m.CandidateID == "" || m.MedianUs <= 0 || m.Protocol == "" {
			continue
		}
		ck := cellKey{arch: m.ArchTag, op: m.OperatorID, cs: m.CaseID}
		if byCell[ck] == nil {
			byCell[ck] = make(map[string]map[string][]float64)
		}
		if byCell[ck][m.Protocol] == nil {
			byCell[ck][m.Protocol] = make(map[string][]float64)
		}
		byCell[ck][m.Protocol][m.CandidateID] = append(byCell[ck][m.Protocol][m.CandidateID], m.MedianUs)
	}

	var cks []cellKey
	for ck := range byCell {
		cks = append(cks, ck)
	}
	sort.Slice(cks, func(i, j int) bool {
		if cks[i].op != cks[j].op {
			return cks[i].op < cks[j].op
		}
		return cks[i].cs < cks[j].cs
	})

	reversals := 0
	pairSeq := 0
	for _, ck := range cks {
		if !match(ck.arch, ck.op, ck.cs) {
			continue
		}
		protos := byCell[ck]
		protoNames := make([]string, 0, len(protos))
		for p := range protos {
			protoNames = append(protoNames, p)
		}
		sort.Strings(protoNames)
		var gtProto, biasProto string
		for _, p := range protoNames {
			up := strings.ToUpper(p)
			if strings.Contains(up, "GT_") || strings.Contains(up, "SLEEP") || strings.Contains(up, "READONLY") || strings.Contains(up, "PAIRED_HOT") {
				if gtProto == "" || (!strings.Contains(strings.ToUpper(gtProto), "GT_") && strings.Contains(up, "GT_")) {
					gtProto = p
				}
			} else if strings.Contains(up, "BIAS") || strings.Contains(up, "NO_PRELOAD") || strings.Contains(up, "MEMSET") || strings.Contains(up, "ZERO") {
				if biasProto == "" || (!strings.Contains(strings.ToUpper(biasProto), "BIAS") && strings.Contains(up, "BIAS")) {
					biasProto = p
				}
			}
		}
		if gtProto == "" || biasProto == "" {
			continue
		}
		var cands []string
		for cand := range protos[gtProto] {
			if len(protos[biasProto][cand]) > 0 {
				cands = append(cands, cand)
			}
		}
		sort.Strings(cands)
		for i := 0; i < len(cands); i++ {
			for j := i + 1; j < len(cands); j++ {
				ca, cb := cands[i], cands[j]
				gtA, gtB := medianOfSlice(protos[gtProto][ca]), medianOfSlice(protos[gtProto][cb])
				biA, biB := medianOfSlice(protos[biasProto][ca]), medianOfSlice(protos[biasProto][cb])
				if gtA <= 0 || gtB <= 0 || biA <= 0 || biB <= 0 {
					continue
				}
				trueRatio := gtA / gtB
				biasRatio := biA / biB
				rev := (trueRatio > 1.01 && biasRatio < 0.99) || (trueRatio < 0.99 && biasRatio > 1.01)
				if !rev && (pairSeq >= 80 || trueRatio >= 0.99 && trueRatio <= 1.01) {
					continue // without a faster one of the two there is no answer to expect
				}
				pairSeq++
				if rev {
					reversals++
				}
				expVerdict := "CAND_B_FASTER"
				if trueRatio < 1.0 {
					expVerdict = "CAND_A_FASTER"
				}
				out = append(out, BenchCalibCase{
					Schema:          BenchSuiteSchemaV1,
					CaseID:          fmt.Sprintf("calib-pair-%04d-%s-c%s", pairSeq, ck.op, ck.cs),
					Category:        "timing_rank_reversal",
					ArchTag:         ck.arch,
					OperatorID:      ck.op,
					ExpectedVerdict: expVerdict,
					BiasedProto:     biasProto,
					CalibratedProto: gtProto,
					CandAID:         ca,
					CandBID:         cb,
					BiasedRatioAB:   biasRatio,
					TrueRatioAB:     trueRatio,
					RankReversed:    rev,
					Description:     fmt.Sprintf("Paired timing calibration on %s case=%s (%s vs %s)", ck.op, ck.cs, biasProto, gtProto),
				})
			}
		}
	}
	return out, reversals
}

func buildCampaignBenchTasks(runs []datarsi.CorpusRun, archFilter string, match func(arch, op, desc string) bool) ([]BenchCampaignTask, int) {
	runsPerOp := make(map[string]int)
	bestByOpArch := make(map[string]map[string]float64)
	archsSeen := make(map[string][]string)

	for _, r := range runs {
		if r.RecordKind != datarsi.RecordKindCampaign || r.OriginRegime == datarsi.OriginSyntheticCI {
			continue // a note, a log, a set of shapes or a run on a simulated card
		}
		if r.OperatorID == "" || r.OperatorID == "unknown" || verify.IsRestrictedArch(r.ArchTag) {
			continue
		}
		if archFilter != "" && (r.ArchTag == "" || !verify.SameArch(r.ArchTag, archFilter)) {
			continue
		}
		runsPerOp[r.OperatorID]++
		if r.ArchTag != "" && !slices.Contains(archsSeen[r.OperatorID], r.ArchTag) {
			archsSeen[r.OperatorID] = append(archsSeen[r.OperatorID], r.ArchTag)
		}
		if r.Verdict == "CONFIRMED" && r.SpeedupVsBase > 1.0 && r.ArchTag != "" {
			if bestByOpArch[r.OperatorID] == nil {
				bestByOpArch[r.OperatorID] = make(map[string]float64)
			}
			if r.SpeedupVsBase > bestByOpArch[r.OperatorID][r.ArchTag] {
				bestByOpArch[r.OperatorID][r.ArchTag] = r.SpeedupVsBase
			}
		}
	}

	var tasks []BenchCampaignTask
	core8 := 0
	for _, meta := range canonicalTaskCatalog {
		archs := append([]string{"sm_80", "sm_89", "gfx1100"}, archsSeen[meta.operatorID]...)
		var dedupArchs []string
		for _, a := range archs {
			ca := verify.CanonicalArchTag(a)
			if ca == "" || verify.IsRestrictedArch(ca) || slices.Contains(dedupArchs, ca) {
				continue
			}
			if archFilter != "" && !verify.SameArch(ca, archFilter) {
				continue
			}
			dedupArchs = append(dedupArchs, ca)
		}
		if len(dedupArchs) == 0 {
			continue
		}
		sort.Strings(dedupArchs)
		if !match(archFilter, meta.operatorID, meta.bottleneck) {
			continue
		}
		if meta.tier == "core8" {
			core8++
		}
		tasks = append(tasks, BenchCampaignTask{
			Schema:                    BenchSuiteSchemaV1,
			TaskID:                    "karsi-bench-" + meta.operatorID,
			OperatorID:                meta.operatorID,
			Tier:                      meta.tier,
			BottleneckClass:           meta.bottleneck,
			SupportedArchs:            dedupArchs,
			DirectionalByteFloorExpr:  meta.floorExpr,
			DefaultLaunchFloorUs:      meta.launchUs,
			RecommendedWallSeconds:    meta.wallSeconds,
			RecommendedGPUSeconds:     meta.gpuSeconds,
			EmpiricalRunsRecorded:     runsPerOp[meta.operatorID],
			ConfirmedBestSpeedupArchs: bestByOpArch[meta.operatorID],
		})
	}
	return tasks, core8
}

func medianOfSlice(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	return cp[len(cp)/2]
}

func sha256Hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// VerifyBenchmarkSuite checks BENCH_MANIFEST.json checksums, schema versions, restricted-arch absence,
// and Evol-Corpus anti-contamination invariants (zero prewritten_stress / synthetic_ci rows).
func VerifyBenchmarkSuite(suiteDir string) (BenchmarkSuiteManifest, error) {
	var m BenchmarkSuiteManifest
	b, err := os.ReadFile(filepath.Join(suiteDir, BenchManifestFile))
	if err != nil {
		return m, err
	}
	if err := json.Unmarshal(b, &m); err != nil {
		return m, err
	}
	if m.Schema != BenchSuiteSchemaV1 {
		return m, fmt.Errorf("unexpected benchmark manifest schema %q", m.Schema)
	}
	for _, req := range []string{CalibCasesRelPath, CampaignTasksRel, EvolSamplesRel} {
		if strings.TrimSpace(m.TrackChecksums[req]) == "" {
			return m, fmt.Errorf("manifest missing track checksum for %s", req)
		}
	}
	for rel, want := range m.TrackChecksums {
		raw, rerr := os.ReadFile(filepath.Join(suiteDir, filepath.FromSlash(rel)))
		if rerr != nil {
			return m, fmt.Errorf("missing track file %s: %w", rel, rerr)
		}
		if got := sha256Hex(raw); got != want {
			return m, fmt.Errorf("track %s sha256=%s, manifest=%s", rel, got, want)
		}
	}

	calibs, err := proc.ReadJSONL[BenchCalibCase](filepath.Join(suiteDir, filepath.FromSlash(CalibCasesRelPath)))
	if err != nil {
		return m, err
	}
	if len(calibs) != m.CalibCaseCount {
		return m, fmt.Errorf("calib count=%d, manifest=%d", len(calibs), m.CalibCaseCount)
	}
	revPairs := 0
	for _, c := range calibs {
		if c.Schema != BenchSuiteSchemaV1 || strings.TrimSpace(c.CaseID) == "" || strings.TrimSpace(c.OperatorID) == "" || strings.TrimSpace(c.ExpectedVerdict) == "" || strings.TrimSpace(c.Description) == "" {
			return m, fmt.Errorf("invalid calib-bench row schema for case %q", c.CaseID)
		}
		switch c.Category {
		case "oracle_anti_cheat", "timing_rank_reversal", "compile_lint_guard":
		default:
			return m, fmt.Errorf("invalid calib-bench category %q for case %s", c.Category, c.CaseID)
		}
		if verify.IsRestrictedArch(c.ArchTag) {
			return m, fmt.Errorf("restricted arch %q in calib-bench case %s", c.ArchTag, c.CaseID)
		}
		if c.RankReversed {
			revPairs++
		}
	}
	if revPairs != m.CalibReversalPairs {
		return m, fmt.Errorf("calib reversal pairs=%d, manifest=%d", revPairs, m.CalibReversalPairs)
	}

	tasks, err := proc.ReadJSONL[BenchCampaignTask](filepath.Join(suiteDir, filepath.FromSlash(CampaignTasksRel)))
	if err != nil {
		return m, err
	}
	if len(tasks) != m.CampaignTaskCount {
		return m, fmt.Errorf("campaign task count=%d, manifest=%d", len(tasks), m.CampaignTaskCount)
	}
	core8Cnt := 0
	for _, t := range tasks {
		if t.Schema != BenchSuiteSchemaV1 || strings.TrimSpace(t.TaskID) == "" || strings.TrimSpace(t.OperatorID) == "" || strings.TrimSpace(t.BottleneckClass) == "" || len(t.SupportedArchs) == 0 || t.RecommendedWallSeconds <= 0 || t.RecommendedGPUSeconds <= 0 {
			return m, fmt.Errorf("invalid campaign-bench task schema for task %q", t.TaskID)
		}
		if t.Tier != "core8" && t.Tier != "full" {
			return m, fmt.Errorf("invalid campaign-bench tier %q for task %s", t.Tier, t.TaskID)
		}
		if t.Tier == "core8" {
			core8Cnt++
		}
		if strings.TrimSpace(t.DirectionalByteFloorExpr) == "" || t.DefaultLaunchFloorUs <= 0 {
			return m, fmt.Errorf("task %s missing directional lower-bound metadata", t.TaskID)
		}
		for _, a := range t.SupportedArchs {
			if verify.IsRestrictedArch(a) {
				return m, fmt.Errorf("restricted arch %q in campaign-bench task %s", a, t.TaskID)
			}
		}
	}
	if core8Cnt != m.CampaignCore8Count {
		return m, fmt.Errorf("campaign core8 count=%d, manifest=%d", core8Cnt, m.CampaignCore8Count)
	}

	evol, err := proc.ReadJSONL[BenchEvolSample](filepath.Join(suiteDir, filepath.FromSlash(EvolSamplesRel)))
	if err != nil {
		return m, err
	}
	if len(evol) != m.EvolSampleCount {
		return m, fmt.Errorf("evol count=%d, manifest=%d", len(evol), m.EvolSampleCount)
	}
	splitCounts := make(map[string]int)
	for _, e := range evol {
		if e.Schema != BenchSuiteSchemaV1 || strings.TrimSpace(e.SampleID) == "" || strings.TrimSpace(e.RunID) == "" || strings.TrimSpace(e.OperatorID) == "" || strings.TrimSpace(e.StepVerdict) == "" {
			return m, fmt.Errorf("invalid evol sample schema for sample %q", e.SampleID)
		}
		switch e.Split {
		case "rlvr_confirmed", "failure_recovery", "kb_holdout_eval":
		default:
			return m, fmt.Errorf("invalid evol split %q for sample %s", e.Split, e.SampleID)
		}
		splitCounts[e.Split]++
		if e.OriginRegime != datarsi.OriginAutonomousAgent {
			return m, fmt.Errorf("contaminated evol sample %s has origin_regime=%q", e.SampleID, e.OriginRegime)
		}
		if e.CompletenessTier != datarsi.CompletenessFull || e.SourceSHA256 == "" || e.BlobRelPath == "" {
			return m, fmt.Errorf("incomplete evol sample %s missing verified source blob", e.SampleID)
		}
		if e.Split == "rlvr_confirmed" && e.RunVerdict != "CONFIRMED" {
			return m, fmt.Errorf("unconfirmed run verdict %q leaked into rlvr_confirmed sample %s", e.RunVerdict, e.SampleID)
		}
		if e.Split == "kb_holdout_eval" && !e.KBHoldoutSameTask {
			return m, fmt.Errorf("sample %s in kb_holdout_eval lacks kb_holdout_same_task=true", e.SampleID)
		}
		if verify.IsRestrictedArch(e.ArchTag) {
			return m, fmt.Errorf("restricted arch %q in evol sample %s", e.ArchTag, e.SampleID)
		}
	}
	for sp, want := range m.EvolBySplit {
		if splitCounts[sp] != want {
			return m, fmt.Errorf("evol split %s count=%d, manifest=%d", sp, splitCounts[sp], want)
		}
	}
	for sp, got := range splitCounts {
		if want, ok := m.EvolBySplit[sp]; !ok || want != got {
			return m, fmt.Errorf("evol split %s missing or mismatched in manifest (got=%d, manifest=%d)", sp, got, want)
		}
	}
	return m, nil
}

// verifyDataset checks a dataset against its catalog. A clone of the public repository has no CATALOG.json and no
// private partition. It has the document of ExportPublicCatalogDoc, which counts the public rows and has no table
// digests.
func verifyDataset(dir string) error {
	if _, err := os.Stat(filepath.Join(dir, datarsi.CorpusCatalogFile)); !errors.Is(err, fs.ErrNotExist) {
		return datarsi.VerifyCorpusIntegrity(dir)
	}
	b, err := os.ReadFile(filepath.Join(dir, publishedCatalogFile))
	if err != nil {
		return fmt.Errorf("no %s, which rsi harvest writes, and no catalog of the public repository: %w", datarsi.CorpusCatalogFile, err)
	}
	var doc PublicDatasetCatalogDoc
	if err := json.Unmarshal(b, &doc); err != nil {
		return fmt.Errorf("decode %s: %w", publishedCatalogFile, err)
	}
	if doc.CorpusSchema != datarsi.CorpusSchemaV1 {
		return fmt.Errorf("unexpected corpus schema %q in %s (want %q)", doc.CorpusSchema, publishedCatalogFile, datarsi.CorpusSchemaV1)
	}
	if err := datarsi.VerifyCorpusRows(dir, datarsi.CorpusCatalog{
		DedupedRuns: doc.PublicRuns, PublicRuns: doc.PublicRuns,
		TotalSteps: doc.PublicSteps, PublicSteps: doc.PublicSteps,
		TotalMeasurements: doc.PublicMeasurements, PublicMeasurements: doc.PublicMeasurements,
	}); err != nil {
		return fmt.Errorf("checked against %s: %w", publishedCatalogFile, err)
	}
	return nil
}

// ExportPublicCatalogDoc writes a git-safe, zero-leak summary document (docs/dataset-catalog.json)
// summarizing the public dataset partition and its three-track benchmark suite.
func ExportPublicCatalogDoc(datasetDir, suiteDir, outDocPath string) (PublicDatasetCatalogDoc, error) {
	cat, err := datarsi.LoadCorpusCatalog(datasetDir)
	if err != nil {
		return PublicDatasetCatalogDoc{}, err
	}
	suiteManifest, err := VerifyBenchmarkSuite(suiteDir)
	if err != nil {
		return PublicDatasetCatalogDoc{}, err
	}
	pubRuns, err := datarsi.ReadCorpusRuns(datasetDir, datarsi.VisibilityPublic)
	if err != nil {
		return PublicDatasetCatalogDoc{}, err
	}
	byKind := make(map[string]int)
	byOrigin := make(map[string]int)
	byArch := make(map[string]int)
	for _, r := range pubRuns {
		byKind[r.RecordKind]++
		byOrigin[r.OriginRegime]++
		ak := r.ArchTag
		if ak == "" {
			ak = "unspecified"
		}
		byArch[ak]++
	}

	tasks, err := proc.ReadJSONL[BenchCampaignTask](filepath.Join(suiteDir, filepath.FromSlash(CampaignTasksRel)))
	if err != nil {
		return PublicDatasetCatalogDoc{}, err
	}
	var core8IDs []string
	for _, t := range tasks {
		if t.Tier == "core8" {
			core8IDs = append(core8IDs, t.TaskID)
		}
	}
	sort.Strings(core8IDs)

	doc := PublicDatasetCatalogDoc{
		Schema:                    BenchSuiteSchemaV1,
		CorpusSchema:              cat.Schema,
		TotalFilesInspected:       cat.TotalFilesInspected,
		TarArchivesInspected:      cat.TarArchivesInspected,
		SQLiteDBsInspected:        cat.SQLiteDBsInspected,
		TotalDedupedRuns:          cat.DedupedRuns,
		PublicRuns:                cat.PublicRuns,
		PrivateRunsIsolated:       cat.PrivateRuns,
		InvalidRuns:               cat.InvalidRuns,
		TotalSteps:                cat.TotalSteps,
		PublicSteps:               cat.PublicSteps,
		TotalMeasurements:         cat.TotalMeasurements,
		PublicMeasurements:        cat.PublicMeasurements,
		TotalSourceBlobs:          cat.TotalSourceBlobs,
		PublicSourceBlobs:         cat.PublicSourceBlobs,
		DBInlineSourceCampaigns:   cat.DBInlineSourceCampaigns,
		BackfilledSourceCampaigns: cat.BackfilledSourceCampaigns,
		FullSourceCampaigns:       cat.FullSourceCampaigns,
		PublicByRecordKind:        byKind,
		PublicByOriginRegime:      byOrigin,
		PublicByArchTag:           byArch,
		BenchmarkSuite:            suiteManifest,
		Core8TaskIDs:              core8IDs,
	}
	if strings.TrimSpace(outDocPath) != "" {
		if err := proc.WriteJSON(outDocPath, doc, 0o644); err != nil {
			return doc, err
		}
	}
	return doc, nil
}
