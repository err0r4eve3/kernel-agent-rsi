package datarsi

const (
	// SampleSchemaV2 identifies the multi-turn, SOL-annotated Data RSI JSONL record schema.
	SampleSchemaV2 = "karsi-datarsi-sample/v2"

	// Dataset arms matching the A/B/C/D post-training ablation protocol.
	ArmRaw       = "A_raw"
	ArmRegraded  = "B_regraded"
	ArmResampled = "C_resampled"
	ArmRewritten = "D_rewritten"
)

// Trajectory represents one normalized kernel optimization step stored in datarsi_trajectories.
type Trajectory struct {
	EpisodeID           string   `json:"episode_id"`
	CampaignID          string   `json:"campaign_id"`
	SubmissionID        string   `json:"submission_id,omitempty"`
	NodeID              string   `json:"node_id,omitempty"`
	SourceSHA256        string   `json:"source_sha256,omitempty"`
	ChainID             string   `json:"chain_id"`
	TurnIndex           int      `json:"turn_index"`
	ParentID            string   `json:"parent_id,omitempty"`
	Family              string   `json:"family,omitempty"`
	BottleneckTag       string   `json:"bottleneck_tag,omitempty"`
	ArchTag             string   `json:"arch_tag,omitempty"`
	OracleVersion       string   `json:"oracle_version,omitempty"`
	Verdict             string   `json:"verdict"`
	OriginalVerdict     string   `json:"original_verdict"`
	Regraded            bool     `json:"regraded"`
	SOLScore            float64  `json:"sol_score"`
	SOLDelta            float64  `json:"sol_delta"`
	SpeedupPct          float64  `json:"speedup_pct"`
	DiscountedSOLReturn float64  `json:"discounted_sol_return"`
	CompileRecovered    bool     `json:"compile_recovered"`
	IsAntiHackNegative  bool     `json:"is_anti_hack_negative"`
	MaskSample          bool     `json:"mask_sample,omitempty"`
	MaskReason          string   `json:"mask_reason,omitempty"`
	ProcessCredit       float64  `json:"process_credit,omitempty"`
	ChecklistGain       float64  `json:"checklist_gain,omitempty"`
	SemanticRegression  bool     `json:"semantic_regression,omitempty"`
	TemplateHash        string   `json:"template_hash"`
	DifficultyBucket    string   `json:"difficulty_bucket"`
	FailClass           string   `json:"fail_class,omitempty"`
	Cases               []string `json:"cases,omitempty"`
	BeforeSlice         string   `json:"before_slice,omitempty"`
	AfterSlice          string   `json:"after_slice,omitempty"`
	DiffHunk            string   `json:"diff_hunk,omitempty"`
	TraceExcerpt        string   `json:"trace_excerpt,omitempty"`
	Summary             string   `json:"summary,omitempty"`
	CreatedAt           string   `json:"created_at"`

	Evidence TrajectoryEvidence `json:"evidence"`

	raw *Trajectory // the row as first ingested, which no regrade changes; nil for older rows
}

// DatasetManifest records lineage and health stats for one exported A/B/C/D dataset arm.
type DatasetManifest struct {
	DatasetID       string         `json:"dataset_id"`
	Arm             string         `json:"arm"`
	OracleVersion   string         `json:"oracle_version,omitempty"`
	ParentDatasetID string         `json:"parent_dataset_id,omitempty"`
	OutPath         string         `json:"out_path"`
	SHA256          string         `json:"sha256"`
	TotalInput      int            `json:"total_input"`
	ExportedCount   int            `json:"exported_count"`
	DedupDropped    int            `json:"dedup_dropped"`
	ZeroVarDropped  int            `json:"zero_var_dropped"`
	RegradeFlipped  int            `json:"regrade_flipped"`
	AntiHackCount   int            `json:"anti_hack_count"`
	Stats           map[string]any `json:"stats,omitempty"`
	CreatedAt       string         `json:"created_at"`
}

// FailureCluster aggregates repeated failures sharing (fail_class, signature).
type FailureCluster struct {
	ClusterID    string   `json:"cluster_id"`
	CampaignID   string   `json:"campaign_id"`
	FailClass    string   `json:"fail_class"`
	Signature    string   `json:"signature"`
	Count        int      `json:"count"`
	EpisodeIDs   []string `json:"episode_ids"`
	SampleTraces []string `json:"sample_traces"`
	SampleDiffs  []string `json:"sample_diffs"`
	Escalated    bool     `json:"escalated"`
	UpdatedAt    string   `json:"updated_at"`
}

// QualityAudit summarizes dataset health checks distilled from AutoSFT and Meta-Autodata.
type QualityAudit struct {
	CampaignID                       string            `json:"campaign_id"`
	TotalTrajectories                int               `json:"total_trajectories"`
	PositiveCount                    int               `json:"positive_count"`
	NegativeCount                    int               `json:"negative_count"`
	AntiHackNegatives                int               `json:"anti_hack_negatives"`
	MaskedCount                      int               `json:"masked_count"`
	RegradedCount                    int               `json:"regraded_count"`
	ChainCount                       int               `json:"chain_count"`
	CompileRecoveries                int               `json:"compile_recoveries"`
	ChainRecoveryRate                float64           `json:"chain_recovery_rate"`
	TemplateDupClusters              int               `json:"template_dup_clusters"`
	TemplateDupExcess                int               `json:"template_dup_excess"`
	ZeroVarianceGroups               int               `json:"zero_variance_groups"`
	DifficultyCounts                 map[string]int    `json:"difficulty_counts"`
	TopFailureClusters               []FailureCluster  `json:"top_failure_clusters"`
	DatasetManifests                 []DatasetManifest `json:"dataset_manifests,omitempty"`
	HarnessVersionsCount             int               `json:"harness_versions_count,omitempty"`
	VerifiedProgressSteps            int               `json:"verified_progress_steps,omitempty"`
	FailedChainsWithVerifiedProgress int               `json:"failed_chains_with_verified_progress,omitempty"`
	SuccessChainsWithSemanticRegress int               `json:"successful_chains_with_semantic_regression,omitempty"`
	SuppressedSelfCertSteps          int               `json:"suppressed_self_cert_steps,omitempty"`
}

// TeacherDiagnosis stores the bounded, loss-masked InScribe concept diagnosis (arXiv:2612.30546 App. D.3).
type TeacherDiagnosis struct {
	FailureType        string `json:"failure_type"`        // localization | planning | implementation | verification
	Hypothesis         string `json:"hypothesis"`          // <= 320 chars
	OverlookedEvidence string `json:"overlooked_evidence"` // <= 240 chars
	NextDirection      string `json:"next_direction"`      // <= 320 chars
	SuccessCheck       string `json:"success_check"`       // <= 200 chars
	Confidence         string `json:"confidence"`          // low | medium | high
}

// DataSampleV2 is one redacted JSONL row emitted by ExportDatasetArm.
type DataSampleV2 struct {
	Schema              string            `json:"schema"`
	Arm                 string            `json:"arm"`
	DatasetID           string            `json:"dataset_id"`
	EpisodeID           string            `json:"episode_id"`
	CampaignID          string            `json:"campaign_id"`
	ChainID             string            `json:"chain_id"`
	TurnIndex           int               `json:"turn_index"`
	ParentID            string            `json:"parent_id,omitempty"`
	GroupKey            string            `json:"group_key"`
	Family              string            `json:"family,omitempty"`
	BottleneckTag       string            `json:"bottleneck_tag,omitempty"`
	ArchTag             string            `json:"arch_tag,omitempty"`
	OracleVersion       string            `json:"oracle_version,omitempty"`
	Verdict             string            `json:"verdict"`
	OriginalVerdict     string            `json:"original_verdict"`
	Regraded            bool              `json:"regraded,omitempty"`
	SOLScore            float64           `json:"sol_score"`
	SOLDelta            float64           `json:"sol_delta"`
	SpeedupPct          float64           `json:"speedup_pct"`
	DiscountedSOLReturn float64           `json:"discounted_sol_return"`
	CompileRecovered    bool              `json:"compile_recovered,omitempty"`
	IsAntiHackNegative  bool              `json:"is_anti_hack_negative"`
	MaskSample          bool              `json:"mask_sample,omitempty"`
	MaskReason          string            `json:"mask_reason,omitempty"`
	DifficultyBucket    string            `json:"difficulty_bucket"`
	FailClass           string            `json:"fail_class,omitempty"`
	Cases               []string          `json:"cases,omitempty"`
	BeforeSlice         string            `json:"before_slice,omitempty"`
	AfterSlice          string            `json:"after_slice,omitempty"`
	DiffHunk            string            `json:"diff_hunk,omitempty"`
	TraceExcerpt        string            `json:"trace_excerpt,omitempty"`
	Summary             string            `json:"summary"`
	ContrastiveHint     string            `json:"contrastive_hint,omitempty"`
	PitfallNote         string            `json:"pitfall_note,omitempty"`
	ChainTurnCount      int               `json:"chain_turn_count,omitempty"`
	HintVariant         string            `json:"hint_variant,omitempty"`     // clean | hinted
	HintLossMasked      bool              `json:"hint_loss_masked,omitempty"` // true on hinted records
	TeacherHint         *TeacherDiagnosis `json:"teacher_hint,omitempty"`
	StateProgress       float64           `json:"state_progress,omitempty"`
	ChecklistGain       float64           `json:"checklist_gain,omitempty"`
	ProcessCredit       float64           `json:"process_credit,omitempty"`
	SemanticRegression  bool              `json:"semantic_regression,omitempty"`
}
