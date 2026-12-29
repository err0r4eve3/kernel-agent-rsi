package harness

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/datarsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// FlywheelConfig wires one complete Data RSI -> Harness RSI -> Data Rebuild cycle.
type FlywheelConfig struct {
	RunID                string
	CampaignID           string
	ArchTag              string
	OracleVersion        string
	StateDir             string
	LiveDir              string
	OutDir               string
	CampaignDir          string
	MemoryRoot           string
	SummaryPaths         []string
	MinClusterRepeats    int
	ExtraReplayCases     []RuleReplayCase
	BaseTree             Tree
	Spec                 SurfaceSpec
	HarnessTasks         []HarnessEvalTask
	ExtraCandidates      map[string]Tree
	CleanKernelDir       string
	AdversarialKernelDir string
	LintPolicyPath       string
	EvalCmd              string
	EvalTimeout          time.Duration
	ShadowConfig         *ShadowCampaignConfig
	RegradeArtifactPath  string
	RegradeOverrides     map[string]string
	MaxPerTemplateHash   int
	ActiveContextBytes   int
}

// FlywheelReport records receipts from all 4 flywheel stages.
type FlywheelReport struct {
	Schema          string                       `json:"schema"`
	RunID           string                       `json:"run_id"`
	Timestamp       string                       `json:"timestamp"`
	CampaignID      string                       `json:"campaign_id"`
	IngestReports   []datarsi.IngestReport       `json:"ingest_reports"`
	CurateReport    datarsi.OnlineCurateReport   `json:"curate_report"`
	RuleEvolution   RuleEvolutionReceipt         `json:"rule_evolution"`
	HarnessRSI      HarnessRSIGateReceipt        `json:"harness_rsi"`
	QualityAudit    datarsi.QualityAudit         `json:"quality_audit"`
	RegradeRebuild  datarsi.RegradeRebuildReport `json:"regrade_rebuild"`
	ActiveCtxBytes  int                          `json:"active_context_bytes"`
	ActiveCtxSample string                       `json:"active_context_sample,omitempty"`
}

// RunFlywheelCycle executes one coupled Harness/Data RSI iteration:
//  1. Data RSI Ingest + regrade, then Online Curate (slow->fast pairs, edges, ACE bullets)
//  2. Harness RSI Surface 1 (declarative verifier_rules.json evolution)
//  3. Harness RSI Surface 2 (SurfaceSpec GEPA Pareto + $HOME-outside 3-arm gate)
//  4. Data RSI Offline quality audit + 4-arm dataset rebuild
func RunFlywheelCycle(ctx context.Context, db *store.DB, cfg FlywheelConfig) (FlywheelReport, error) {
	if cfg.RunID == "" {
		cfg.RunID = fmt.Sprintf("fw-%d", time.Now().UTC().UnixNano())
	}
	if cfg.CampaignID == "" {
		cfg.CampaignID = "default"
	}
	if cfg.OracleVersion == "" {
		cfg.OracleVersion = memory.CurrentOracleVersion
	}
	if cfg.OutDir == "" {
		cfg.OutDir = filepath.Join(cfg.StateDir, "flywheel", cfg.RunID)
	}
	if cfg.ActiveContextBytes <= 0 {
		cfg.ActiveContextBytes = 1536
	}
	if cfg.MinClusterRepeats <= 0 {
		cfg.MinClusterRepeats = 2
	}

	rep := FlywheelReport{
		Schema:     "karsi-flywheel/v1",
		RunID:      cfg.RunID,
		Timestamp:  time.Now().UTC().Format(time.RFC3339),
		CampaignID: cfg.CampaignID,
	}

	// Stage 1: Data RSI Ingest + Online Curation.
	if ir, err := datarsi.IngestCampaignLedger(ctx, db, cfg.CampaignDir, datarsi.IngestOptions{
		CampaignID:    cfg.CampaignID,
		ArchTag:       cfg.ArchTag,
		OracleVersion: cfg.OracleVersion,
	}); err != nil {
		return rep, fmt.Errorf("ingest campaign ledger: %w", err)
	} else if ir.TotalIngested > 0 || ir.ClustersUpdated > 0 || cfg.CampaignDir != "" {
		rep.IngestReports = append(rep.IngestReports, ir)
	}
	if cfg.MemoryRoot != "" {
		st, err := memory.Open(cfg.MemoryRoot, nil)
		if err != nil {
			return rep, fmt.Errorf("open memory root: %w", err)
		}
		ir, err := datarsi.IngestMemoryStore(ctx, db, st, datarsi.IngestOptions{
			CampaignID:    cfg.CampaignID,
			ArchTag:       cfg.ArchTag,
			OracleVersion: cfg.OracleVersion,
		})
		_ = st.Close()
		if err != nil {
			return rep, fmt.Errorf("ingest memory store: %w", err)
		}
		rep.IngestReports = append(rep.IngestReports, ir)
	}
	for _, sp := range cfg.SummaryPaths {
		ir, err := datarsi.IngestOptimizeSummary(ctx, db, sp, datarsi.IngestOptions{
			CampaignID:    cfg.CampaignID,
			ArchTag:       cfg.ArchTag,
			OracleVersion: cfg.OracleVersion,
		})
		if err != nil {
			return rep, fmt.Errorf("ingest summary %q: %w", sp, err)
		}
		rep.IngestReports = append(rep.IngestReports, ir)
	}
	// Regrade before anything is learned: a gain that the current oracle rejects must reach neither the shared
	// experience nor the rule replay, and what an earlier cycle learned from it is withdrawn below.
	armsDir := filepath.Join(cfg.OutDir, "datasets")
	regradeCfg := datarsi.RegradeRebuildConfig{
		CampaignID:          cfg.CampaignID,
		OracleVersion:       cfg.OracleVersion,
		OutDir:              armsDir,
		RegradeArtifactPath: cfg.RegradeArtifactPath,
		RegradeOverrides:    cfg.RegradeOverrides,
		MaxPerTemplateHash:  cfg.MaxPerTemplateHash,
		RescueResidualHints: true,
	}
	rb, err := datarsi.Regrade(ctx, db, regradeCfg)
	if err != nil {
		return rep, fmt.Errorf("regrade: %w", err)
	}
	cur, err := datarsi.CurateOnline(ctx, db, datarsi.OnlineCurateConfig{
		CampaignID:       cfg.CampaignID,
		Scope:            cfg.CampaignID,
		ArchTag:          cfg.ArchTag,
		MinClusterRepeat: cfg.MinClusterRepeats,
	})
	if err != nil {
		return rep, fmt.Errorf("curate online: %w", err)
	}
	rep.CurateReport = cur

	// Stage 2: Harness RSI Surface 1 (declarative verifier rules).
	enfPath := ""
	if strings.TrimSpace(cfg.StateDir) != "" {
		enfPath = filepath.Join(cfg.StateDir, "enforcers.json")
	}
	ruleRec, err := EvolveVerifierRules(ctx, db, RuleEvolutionConfig{
		RunID:                cfg.RunID,
		CampaignID:           cfg.CampaignID,
		StateDir:             cfg.StateDir,
		MinRepeats:           cfg.MinClusterRepeats,
		ExtraReplayCases:     cfg.ExtraReplayCases,
		CleanKernelDir:       cfg.CleanKernelDir,
		AdversarialKernelDir: cfg.AdversarialKernelDir,
		LintPolicyPath:       cfg.LintPolicyPath,
		EnforcerPath:         enfPath,
	})
	if err != nil {
		return rep, fmt.Errorf("evolve rules: %w", err)
	}
	rep.RuleEvolution = ruleRec

	// Keep LiveDir's verifier_rules.json synchronized with StateDir when rules evolved.
	if strings.TrimSpace(cfg.StateDir) != "" && strings.TrimSpace(cfg.LiveDir) != "" {
		srcRules := filepath.Join(cfg.StateDir, "verifier_rules.json")
		if rb, rerr := os.ReadFile(srcRules); rerr == nil && len(rb) > 0 {
			dstRules := filepath.Join(cfg.LiveDir, "kb", "verifier_rules.json")
			if merr := os.MkdirAll(filepath.Dir(dstRules), 0o755); merr != nil {
				return rep, fmt.Errorf("sync verifier rules dir: %w", merr)
			}
			if werr := proc.WriteFileAtomic(dstRules, rb, 0o644); werr != nil {
				return rep, fmt.Errorf("sync verifier rules to live harness: %w", werr)
			}
		}
	}

	// Stage 3: Harness RSI Surface 2 (SurfaceSpec 3-arm sandbox outside $HOME).
	// Substring self-grading has been removed: require real Stage B/C evaluator or explicit corpus tasks.
	hrCfg := HarnessRSIConfig{
		VersionID:            cfg.RunID,
		CampaignID:           cfg.CampaignID,
		StateDir:             cfg.StateDir,
		LiveDir:              cfg.LiveDir,
		Spec:                 cfg.Spec,
		BaseTree:             cfg.BaseTree,
		ExtraCandidates:      cfg.ExtraCandidates,
		Tasks:                cfg.HarnessTasks,
		CleanKernelDir:       cfg.CleanKernelDir,
		AdversarialKernelDir: cfg.AdversarialKernelDir,
		LintPolicyPath:       cfg.LintPolicyPath,
		RequireNoHarnessFail: true,
	}
	hasRealStageBC := false
	if cfg.ShadowConfig != nil {
		hrCfg.EvaluateArmMetrics = NewShadowCampaignEvaluator(*cfg.ShadowConfig)
		hrCfg.EnforceCostGate = true
		hasRealStageBC = true
	} else if strings.TrimSpace(cfg.EvalCmd) != "" {
		hrCfg.EvaluateArmMetrics = NewCommandArmEvaluator(cfg.EvalCmd, cfg.EvalTimeout)
		hrCfg.EnforceCostGate = true
		hasRealStageBC = true
	}
	if !hasRealStageBC && !allCorpusTasks(cfg.HarnessTasks) {
		rep.HarnessRSI = HarnessRSIGateReceipt{
			Schema:       "karsi-harness-rsi-gate/v1",
			VersionID:    cfg.RunID,
			Timestamp:    time.Now().UTC().Format(time.RFC3339),
			Approved:     false,
			AdoptedLabel: "baseline",
			Reasons:      []string{"skipped: real Stage B/C evaluator (--eval-cmd or --shadow-config) required; substring self-grading has been removed"},
			Arms:         map[string]HarnessArmOutcome{},
		}
	} else {
		hr, err := RunHarnessRSI(ctx, db, hrCfg)
		if err != nil {
			return rep, fmt.Errorf("run harness rsi: %w", err)
		}
		rep.HarnessRSI = hr
	}

	// Stage 4: Data RSI offline audit and the 4 dataset arms, whose hints quote the experience curated above.
	if rb.Manifests, err = datarsi.ExportArms(ctx, db, regradeCfg, rb.OracleVersion); err != nil {
		return rep, fmt.Errorf("rebuild dataset arms: %w", err)
	}
	rep.RegradeRebuild = rb
	audit, err := datarsi.AuditDatasetQuality(ctx, db, cfg.CampaignID)
	if err != nil {
		return rep, fmt.Errorf("audit dataset quality: %w", err)
	}
	rep.QualityAudit = audit

	// Snapshot active context output for weak-model handoff inspection.
	if act, err := datarsi.AssembleWeakModelContext(ctx, db, datarsi.NewActiveContextRequest(
		cfg.StateDir, cfg.CampaignID, cfg.CampaignID, cfg.ArchTag, "", "", nil, cfg.ActiveContextBytes,
	)); err == nil {
		rep.ActiveCtxBytes = act.BytesUsed
		rep.ActiveCtxSample = act.Rendered
	}

	if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
		return rep, err
	}
	b, _ := json.MarshalIndent(rep, "", "  ")
	if err := os.WriteFile(filepath.Join(cfg.OutDir, "flywheel-report.json"), append(b, '\n'), 0o644); err != nil {
		return rep, err
	}
	return rep, nil
}
