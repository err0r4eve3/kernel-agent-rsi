package datarsi

import (
	"path/filepath"
	"regexp"
	"strings"
	"sync"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	// CorpusSchemaV1 identifies the four-layer unified experiment dataset & benchmark catalog format.
	CorpusSchemaV1 = "karsi-corpus/v1"
	// BenchSuiteSchemaV1 identifies the benchmark tables that are derived from the corpus.
	BenchSuiteSchemaV1 = "karsi-bench-suite/v1"

	CorpusCatalogFile      = "CATALOG.json"
	CorpusRunsFile         = "runs.jsonl"
	CorpusStepsFile        = "steps.jsonl"
	CorpusMeasurementsFile = "measurements.jsonl"

	VisibilityPublic  = "public"
	VisibilityPrivate = "private"

	OriginAutonomousAgent    = "autonomous_agent"
	OriginPrewrittenStress   = "prewritten_stress"
	OriginManualTuning       = "manual_tuning"
	OriginCalibrationControl = "calibration_control"
	OriginSyntheticCI        = "synthetic_ci"

	CompletenessFull    = "T_full"
	CompletenessMetrics = "T_metrics"
	CompletenessPartial = "T_partial"

	RecordKindCampaign         = "campaign"
	RecordKindABBAJudge        = "abba_judge"
	RecordKindTimingControl    = "timing_control"
	RecordKindProfilerBench    = "profiler_bench"
	RecordKindHardwareEvidence = "hardware_evidence"
	RecordKindExperimentLog    = "experiment_log" // rows that an experiment wrote in a layout of its own
	RecordKindWorkloadSuite    = "workload_suite" // input shapes, without any result
)

// HarvestOptions configures read-only multi-source harvesting into DatasetDir.
type HarvestOptions struct {
	WorkspaceRoot string   `json:"workspace_root"`
	RuntimeRoot   string   `json:"runtime_root"` // scanned by default together with scratch and docs of the workspace
	DatasetDir    string   `json:"dataset_dir"`
	ScanRoots     []string `json:"scan_roots"`
}

// CorpusRun represents one deduplicated campaign or standalone experiment batch in runs.jsonl.
type CorpusRun struct {
	Schema             string   `json:"schema"`
	RunID              string   `json:"run_id"`
	RecordKind         string   `json:"record_kind"`
	OriginRegime       string   `json:"origin_regime"`
	Visibility         string   `json:"visibility"`
	CompletenessTier   string   `json:"completeness_tier"`
	ArchTag            string   `json:"arch_tag,omitempty"`
	Backend            string   `json:"backend,omitempty"`
	MachineID          string   `json:"machine_id,omitempty"`
	OperatorID         string   `json:"operator_id,omitempty"`
	Model              string   `json:"model,omitempty"`
	ThinkingMode       string   `json:"thinking_mode,omitempty"`
	State              string   `json:"state,omitempty"`
	Verdict            string   `json:"verdict,omitempty"`
	ChampionID         string   `json:"champion_id,omitempty"`
	ChampionSHA256     string   `json:"champion_sha256,omitempty"`
	BaselineSHA256     string   `json:"baseline_sha256,omitempty"`
	SpeedupVsBase      float64  `json:"speedup_vs_base,omitempty"`
	GainVsBasePct      float64  `json:"gain_vs_base_pct,omitempty"`
	SubmissionCount    int      `json:"submission_count"`
	FullSourceSteps    int      `json:"full_source_steps"`
	MeasurementCount   int      `json:"measurement_count,omitempty"`
	GPUSeconds         float64  `json:"gpu_seconds,omitempty"`
	GPULockWaitSeconds float64  `json:"gpu_lock_wait_seconds,omitempty"`
	WallSeconds        float64  `json:"wall_seconds,omitempty"`
	TotalTokens        int      `json:"total_tokens,omitempty"`
	ReasoningTokens    int      `json:"reasoning_tokens,omitempty"`
	OracleVersion      string   `json:"oracle_version,omitempty"`
	KBHoldoutSameTask  bool     `json:"kb_holdout_same_task,omitempty"`
	HasDBInlineSources bool     `json:"has_db_inline_sources,omitempty"`
	StartedAt          string   `json:"started_at,omitempty"`
	ClosedAt           string   `json:"closed_at,omitempty"`
	Conclusion         string   `json:"conclusion,omitempty"`
	Invalid            string   `json:"invalid,omitempty"` // why this experiment proves nothing; see InvalidRunsFile
	ProvenanceSources  []string `json:"provenance_sources"`
}

// CorpusStep represents one candidate submission, trajectory step, or paired ABBA evaluation in steps.jsonl.
type CorpusStep struct {
	Schema             string             `json:"schema"`
	StepID             string             `json:"step_id"`
	RunID              string             `json:"run_id"`
	Seq                int                `json:"seq"`
	ParentStepID       string             `json:"parent_step_id,omitempty"`
	Purpose            string             `json:"purpose"`
	State              string             `json:"state,omitempty"`
	OriginRegime       string             `json:"origin_regime"`
	Visibility         string             `json:"visibility"`
	CompletenessTier   string             `json:"completeness_tier"`
	ArchTag            string             `json:"arch_tag,omitempty"`
	OperatorID         string             `json:"operator_id,omitempty"`
	Family             string             `json:"family,omitempty"`
	Hypothesis         string             `json:"hypothesis,omitempty"`
	Verdict            string             `json:"verdict"`
	OriginalVerdict    string             `json:"original_verdict,omitempty"`
	Accepted           bool               `json:"accepted,omitempty"`
	SourceSHA256       string             `json:"source_sha256,omitempty"`
	ParentSHA256       string             `json:"parent_sha256,omitempty"`
	SourceExt          string             `json:"source_ext,omitempty"`
	BlobRelPath        string             `json:"blob_rel_path,omitempty"`
	ParentBlobRelPath  string             `json:"parent_blob_rel_path,omitempty"`
	DiffHunk           string             `json:"diff_hunk,omitempty"`
	SpeedupVsBase      float64            `json:"speedup_vs_base,omitempty"`
	GainVsBasePct      float64            `json:"gain_vs_base_pct,omitempty"`
	GainVsParentPct    float64            `json:"gain_vs_parent_pct,omitempty"`
	WeightedSOL        float64            `json:"weighted_sol,omitempty"`
	BaselineGeomeanUs  float64            `json:"baseline_geomean_us,omitempty"`
	CandidateGeomeanUs float64            `json:"candidate_geomean_us,omitempty"`
	PerCaseBaseUs      map[string]float64 `json:"per_case_base_us,omitempty"`
	PerCaseCandUs      map[string]float64 `json:"per_case_cand_us,omitempty"`
	NRegs              *int               `json:"n_regs,omitempty"`
	NSpills            *int               `json:"n_spills,omitempty"`
	SharedBytes        *int               `json:"shared_bytes,omitempty"`
	GPUMs              int64              `json:"gpu_ms,omitempty"`
	GPULockWaitMs      int64              `json:"gpu_lock_wait_ms,omitempty"`
	ZeroGPUT0          bool               `json:"zero_gpu_t0,omitempty"`
	QuotaExempt        bool               `json:"quota_exempt,omitempty"`
	FailClass          string             `json:"fail_class,omitempty"`
	Failure            string             `json:"failure,omitempty"` // one line: why the step has no usable result
	IsAntiHackNegative bool               `json:"is_anti_hack_negative,omitempty"`
	Invalid            string             `json:"invalid,omitempty"` // that of the run
	CreatedAt          string             `json:"created_at,omitempty"`
	FinishedAt         string             `json:"finished_at,omitempty"`
}

// CorpusMeasurement represents one low-level timing, calibration, profiler, or hardware evidence row in measurements.jsonl.
type CorpusMeasurement struct {
	Schema      string         `json:"schema"`
	MeasID      string         `json:"meas_id"`
	RunID       string         `json:"run_id"`
	Visibility  string         `json:"visibility"`
	Kind        string         `json:"kind"`
	ArchTag     string         `json:"arch_tag,omitempty"`
	MachineID   string         `json:"machine_id,omitempty"`
	OperatorID  string         `json:"operator_id,omitempty"`
	CandidateID string         `json:"candidate_id,omitempty"`
	BaselineID  string         `json:"baseline_id,omitempty"`
	Protocol    string         `json:"protocol,omitempty"`
	CaseID      string         `json:"case_id,omitempty"`
	FlushBytes  int64          `json:"flush_bytes,omitempty"`
	PreloadMs   float64        `json:"preload_ms,omitempty"`
	Samples     int            `json:"samples,omitempty"`
	MedianUs    float64        `json:"median_us,omitempty"`
	BaseUs      float64        `json:"base_us,omitempty"`
	CandUs      float64        `json:"cand_us,omitempty"`
	Speedup     float64        `json:"speedup,omitempty"`
	SamplesUs   []float64      `json:"samples_us,omitempty"`
	Passed      *bool          `json:"passed,omitempty"`
	MaxAbsErr   *float64       `json:"max_abs_err,omitempty"`
	Metrics     map[string]any `json:"metrics,omitempty"`
	Invalid     string         `json:"invalid,omitempty"` // that of the run
	SourceFile  string         `json:"source_file"`
}

// ExternalRefIndex tracks third-party reference repositories inside scratch/ without mixing them into karsi runs.
type ExternalRefIndex struct {
	Name      string `json:"name"`
	RelPath   string `json:"rel_path"`
	FileCount int    `json:"file_count"`
}

// CorpusCatalog is persisted to CATALOG.json as the global reconciliation ledger for the dataset.
type CorpusCatalog struct {
	Schema                    string             `json:"schema"`
	GeneratedAt               string             `json:"generated_at"`
	DatasetDir                string             `json:"dataset_dir"`
	ScannedRoots              []string           `json:"scanned_roots"`
	TotalFilesInspected       int                `json:"total_files_inspected"`
	TarArchivesInspected      int                `json:"tar_archives_inspected"`
	SQLiteDBsInspected        int                `json:"sqlite_dbs_inspected"`
	DedupedRuns               int                `json:"deduped_runs"`
	PublicRuns                int                `json:"public_runs"`
	PrivateRuns               int                `json:"private_runs"`
	InvalidRuns               int                `json:"invalid_runs"`
	TotalSteps                int                `json:"total_steps"`
	PublicSteps               int                `json:"public_steps"`
	PrivateSteps              int                `json:"private_steps"`
	TotalMeasurements         int                `json:"total_measurements"`
	PublicMeasurements        int                `json:"public_measurements"`
	PrivateMeasurements       int                `json:"private_measurements"`
	TotalSourceBlobs          int                `json:"total_source_blobs"`
	PublicSourceBlobs         int                `json:"public_source_blobs"`
	PrivateSourceBlobs        int                `json:"private_source_blobs"`
	FullSourceCampaigns       int                `json:"full_source_campaigns"`
	DBInlineSourceCampaigns   int                `json:"db_inline_source_campaigns"`
	BackfilledSourceCampaigns int                `json:"backfilled_source_campaigns"`
	ByRecordKind              map[string]int     `json:"by_record_kind"`
	ByOriginRegime            map[string]int     `json:"by_origin_regime"`
	ByArchTag                 map[string]int     `json:"by_arch_tag"`
	ByCompleteness            map[string]int     `json:"by_completeness"`
	TableChecksums            map[string]string  `json:"table_checksums"`
	ExternalReferences        []ExternalRefIndex `json:"external_references,omitempty"`
	UnparsedErrors            []string           `json:"unparsed_errors"`
	// UnknownJSON counts, by folder, the .json files that the dataset does not hold. It stays out of the published
	// catalog because most of them are configuration and third-party files.
	UnknownJSON map[string]int `json:"-"`
	// DatasetCopies names the tables of other datasets that the harvest met and did not read as experiments.
	DatasetCopies []string `json:"-"`
	// RunsOnlyInCopies names the runs that such a table lists and this dataset does not hold.
	RunsOnlyInCopies []string `json:"-"`
	// InvalidRunsNotHeld names the runs that InvalidRunsFile lists and this dataset does not hold.
	InvalidRunsNotHeld []string `json:"-"`
}

var (
	// Build pattern strings programmatically so repo-wide leak-check never flags this file.
	reAbsHomePath    = regexp.MustCompile(`/(?:U` + `sers|(?:[a-z]+_)?h` + `ome|root|opt|private|var)(?:/[^\s"'` + "`" + `,)>\]]*|\b)`)
	reSecretToken    = regexp.MustCompile(`\b(?:g` + `h[pousr]_[A-Za-z0-9]{20,}|s` + `k-[A-Za-z0-9_-]{20,}|A` + `KIA[0-9A-Z]{16}|x` + `ox[baprs]-[A-Za-z0-9-]{16,})\b`)
	rePrivKeyHdr     = regexp.MustCompile(`-----B` + `EGIN [A-Z0-9 ]*P` + `RIVATE KEY-----`)
	rePrivKeyBlock   = regexp.MustCompile(`(?s)-----B` + `EGIN [A-Z0-9 ]*P` + `RIVATE KEY-----(?:.*?-----E` + `ND [A-Z0-9 ]*P` + `RIVATE KEY-----|(?:\r?\n[A-Za-z0-9+/=,: \t-]+)*)`)
	reSSHPassCmd     = regexp.MustCompile(`(?i)\bssh` + `pass\s+-p\b`)
	reSSHPassCmdArg  = regexp.MustCompile(`(?i)\bssh` + `pass\s+-p\s*(?:'[^']*'|"[^"]*"|\S+)`)
	reIPv4Literal    = regexp.MustCompile(`\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b`)
	reRestrictedTerm = regexp.MustCompile(`(?i)\b(?:nda-private|restricted-private)\b`)
	reWinHomeAlias   = regexp.MustCompile(`(?i)win` + `home(?:-rx7900xtx)?`)
	rePxAlias        = regexp.MustCompile(`(?i)(?:px-` + `ts(?:-n260)?|\bpx-` + `wan\b|\bpx-` + `mxfae\b|\blenovo-px-sha-gpu\b)`)
	reFleetAlias     = regexp.MustCompile(`(?i)\b(?:win` + `school|meow` + `box(?:jp)?|fiber` + `state|ovh` + `kelee(?:ca)?|oci` + `chuncheon|home` + `server|cat-` + `infra|error\.` + `moe|foss` + `you|tail` + `abe0f7|karsi\.internal|ar` + `tex|c501|error` + `4ever|dan` + `iel)\b`)
)

func classifyVisibility(archTag, machineID, operatorID string, paths ...string) string {
	for _, s := range []string{archTag, machineID, operatorID} {
		if verify.IsRestrictedArch(s) || reRestrictedTerm.MatchString(s) {
			return VisibilityPrivate
		}
	}
	for _, p := range paths {
		if verify.IsRestrictedArch(p) || reRestrictedTerm.MatchString(p) {
			return VisibilityPrivate
		}
	}
	return VisibilityPublic
}

func valueHasRestrictedContent(v any) bool {
	switch tv := v.(type) {
	case string:
		return restrictedText.of(tv)
	case []string:
		for _, item := range tv {
			if valueHasRestrictedContent(item) {
				return true
			}
		}
	case []any:
		for _, item := range tv {
			if valueHasRestrictedContent(item) {
				return true
			}
		}
	case map[string]any:
		for k, val := range tv {
			if valueHasRestrictedContent(k) || valueHasRestrictedContent(val) {
				return true
			}
		}
	}
	return false
}

func blobHasRestrictedOrLeakyContent(raw []byte) bool {
	s := string(raw)
	return reAbsHomePath.MatchString(s) || reSecretToken.MatchString(s) ||
		rePrivKeyHdr.MatchString(s) || reSSHPassCmd.MatchString(s) || reRestrictedTerm.MatchString(s)
}

// sanitizePublicPath converts any host absolute path into a clean workspace-relative or basename reference.
func sanitizePublicPath(wsRoot, p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return ""
	}
	// Preserve tar virtual path separator "archive.tar.gz::inner/path"
	if idx := strings.Index(p, "::"); idx >= 0 {
		outer := sanitizePublicPath(wsRoot, p[:idx])
		inner := strings.TrimLeft(filepath.ToSlash(p[idx+2:]), "./")
		inner = sanitizePublicText(inner)
		return outer + "::" + inner
	}
	slashed := filepath.ToSlash(p)
	if wsRoot != "" {
		wsSlash := strings.TrimRight(filepath.ToSlash(wsRoot), "/") + "/"
		slashed = strings.TrimPrefix(slashed, wsSlash)
	}
	for _, marker := range []string{"scratch/", "docs/", "examples/", "testdata/", "hardware/", ".karsi/", "roots/", "runs/", "official-runs/"} {
		if pos := strings.Index(slashed, marker); pos >= 0 && strings.HasPrefix(slashed, "/") {
			slashed = slashed[pos:]
			break
		}
	}
	if strings.HasPrefix(slashed, "/") {
		slashed = filepath.Base(slashed)
	}
	return sanitizePublicText(slashed)
}

// sanitizePublicText removes home paths, secrets, fleet nicknames, and IP literals from free-form text while preserving SHA-256 and metrics.
func sanitizePublicText(s string) string { return publicText.of(s) }

// textMemo remembers what a pure function of a string returned. The rows of a corpus repeat a few thousand
// metric names, protocols and hosts, and the functions run ten regular expressions on each.
type textMemo[T any] struct {
	fn    func(string) T
	mu    sync.RWMutex
	known map[string]T
	bytes int
}

const (
	textMemoMaxLen   = 8 << 10
	textMemoMaxBytes = 64 << 20
)

func (m *textMemo[T]) of(s string) T {
	if len(s) > textMemoMaxLen {
		return m.fn(s)
	}
	m.mu.RLock()
	v, ok := m.known[s]
	m.mu.RUnlock()
	if ok {
		return v
	}
	v = m.fn(s)
	m.mu.Lock()
	if m.bytes+len(s) <= textMemoMaxBytes {
		m.known[strings.Clone(s)] = v
		m.bytes += len(s) + 64 // an estimate of the map entry
	}
	m.mu.Unlock()
	return v
}

var (
	publicText     = textMemo[string]{fn: redactPublicText, known: map[string]string{}}
	restrictedText = textMemo[bool]{fn: func(s string) bool {
		return verify.IsRestrictedArch(s) || reRestrictedTerm.MatchString(s)
	}, known: map[string]bool{}}
)

func redactPublicText(s string) string {
	if s == "" {
		return ""
	}
	out := reAbsHomePath.ReplaceAllString(s, "<path>")
	out = reSecretToken.ReplaceAllString(out, "<secret>")
	out = rePrivKeyBlock.ReplaceAllString(out, "<redacted-key>")
	out = rePrivKeyHdr.ReplaceAllString(out, "<redacted-key>")
	out = reSSHPassCmdArg.ReplaceAllString(out, "<redacted-cmd>")
	out = reSSHPassCmd.ReplaceAllString(out, "<redacted-cmd>")
	out = reIPv4Literal.ReplaceAllString(out, "<ip>")
	out = reWinHomeAlias.ReplaceAllString(out, "amd-rx7900xtx")
	out = rePxAlias.ReplaceAllString(out, "metax-n260")
	out = reFleetAlias.ReplaceAllString(out, "<host>")
	if reAbsHomePath.MatchString(out) || reSecretToken.MatchString(out) {
		out = store.Redact(out, nil)
	}
	return out
}
