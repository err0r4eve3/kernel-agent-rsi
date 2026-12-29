package datarsi

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestComputeProcessAttributionPeakBonusAntiSelfCertAndSemReg(t *testing.T) {
	t.Parallel()
	trajs := []Trajectory{
		{
			EpisodeID: "c1-0", ChainID: "c1", TurnIndex: 0,
			Verdict: "GAIN", SOLScore: 0.70, SOLDelta: 0.20, SpeedupPct: 20.0,
			TemplateHash: "tpl-a", TraceExcerpt: "regs: 48->40 spill: 0",
		},
		{
			// Regresses after peak (semantic regression).
			EpisodeID: "c1-1", ChainID: "c1", TurnIndex: 1,
			Verdict: "INCORRECT", SOLScore: 0.0, SOLDelta: -0.50, SpeedupPct: 0.0,
			TemplateHash: "tpl-b",
		},
		{
			// Recovers partially, still below prior best (0.70, 20%): MUST be strictly less than breakthrough step.
			EpisodeID: "c1-2", ChainID: "c1", TurnIndex: 2,
			Verdict: "GAIN", SOLScore: 0.60, SOLDelta: 0.10, SpeedupPct: 8.0,
			TemplateHash: "tpl-c", TraceExcerpt: "profile: improved",
		},
		{
			// Repeats identical template hash (self-certification) right after another failure: must still get 0 checklistGain.
			EpisodeID: "c1-3", ChainID: "c1", TurnIndex: 3,
			Verdict: "COMPILE_ERROR", SOLScore: 0.0, SOLDelta: -0.50,
			TemplateHash: "tpl-d",
		},
		{
			EpisodeID: "c1-4", ChainID: "c1", TurnIndex: 4,
			Verdict: "GAIN", SOLScore: 0.60, SOLDelta: 0.10, SpeedupPct: 8.0,
			TemplateHash: "tpl-c", Summary: "looks much better now",
		},
	}

	pa := computeProcessAttribution(trajs)
	if pa.suppressedSelfCertSteps != 1 {
		t.Fatalf("expected 1 suppressed self-certification step, got %d", pa.suppressedSelfCertSteps)
	}
	if !pa.credits["c1-1"].semanticRegression {
		t.Fatalf("expected c1-1 to be flagged semanticRegression=true")
	}
	if pa.successChainsWithSemanticRegress != 1 {
		t.Fatalf("expected 1 successful chain with semantic regression, got %d", pa.successChainsWithSemanticRegress)
	}
	if !(pa.credits["c1-2"].stateProgress < pa.credits["c1-0"].stateProgress) {
		t.Fatalf("recovery step c1-2 (%v) must be strictly less than breakthrough step c1-0 (%v)", pa.credits["c1-2"].stateProgress, pa.credits["c1-0"].stateProgress)
	}
	if pa.credits["c1-4"].checklistGain != 0 {
		t.Fatalf("expected repeated template hash c1-4 after failure to earn 0 checklist gain, got %v", pa.credits["c1-4"].checklistGain)
	}
}

func TestProcessAttributionQuickFlipAndMultiHopSummary(t *testing.T) {
	t.Parallel()
	// 1. quick_screen_unconfirmed -> score INCORRECT triggers semanticRegression=true.
	quickTrajs := []Trajectory{
		{
			EpisodeID: "q-0", ChainID: "q", TurnIndex: 0,
			Verdict: "GAIN", SOLScore: 0.65, SOLDelta: 0.15, SpeedupPct: 15.0,
			TemplateHash: "tq-0", MaskSample: true, MaskReason: "quick_screen_unconfirmed",
		},
		{
			EpisodeID: "q-1", ChainID: "q", TurnIndex: 1,
			Verdict: "INCORRECT", SOLScore: 0.0, SOLDelta: -0.50,
			TemplateHash: "tq-1",
		},
	}
	pa := computeProcessAttribution(quickTrajs)
	if !pa.credits["q-1"].semanticRegression {
		t.Fatalf("expected score INCORRECT after quick_screen_unconfirmed to flag semanticRegression=true, got %+v", pa.credits["q-1"])
	}
	if pa.failedChainsWithVerifiedProgress != 1 {
		t.Fatalf("expected failedChainsWithVerifiedProgress=1, got %d", pa.failedChainsWithVerifiedProgress)
	}

	// 2. Multi-hop root -> s1 -> s2 -> s3 keeps single chain ancestry.
	subs := []store.Submission{
		{ID: "s1", ParentID: "root", Purpose: "score", State: store.SubmissionDone, SourceSHA256: "h1"},
		{ID: "s2", ParentID: "s1", Purpose: "score", State: store.SubmissionDone, SourceSHA256: "h2"},
		{ID: "s3", ParentID: "s2", Purpose: "score", State: store.SubmissionDone, SourceSHA256: "h2"},
	}
	parsed := []rawTrajectoryResult{
		{Verdict: "GAIN", GainVsBaselinePct: 10.0, Diagnostic: "regs: 32"},
		{Verdict: "INCORRECT", Diagnostic: "mismatch"},
		{Verdict: "GAIN", GainVsBaselinePct: 10.0},
	}
	stats := summarizeSubmissionProcessCredit(subs, parsed)
	if stats.SuppressedSelfCertSteps != 1 {
		t.Fatalf("expected multi-hop duplicate SHA s3 to be suppressed, got %+v", stats)
	}
	if stats.SuccessChainsWithSemanticRegress != 1 {
		t.Fatalf("expected multi-hop chain to detect semantic regression, got %+v", stats)
	}
}

func TestAuditAndExportEmitProcessCreditAndDistillIRFields(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	dir := t.TempDir()
	db, err := store.Open(filepath.Join(dir, "campaigns.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	trajs := []Trajectory{
		{
			EpisodeID: "ep-1", CampaignID: "c-pa", ChainID: "ch1", TurnIndex: 0,
			Verdict: "GAIN", SOLScore: 0.72, SOLDelta: 0.22, SpeedupPct: 22.0,
			TemplateHash: "th-1", TraceExcerpt: "regs: 48->40 spill: 0",
		},
		{
			EpisodeID: "ep-2", CampaignID: "c-pa", ChainID: "ch1", TurnIndex: 1,
			Verdict: "GAIN", SOLScore: 0.72, SOLDelta: 0.22, SpeedupPct: 22.0,
			TemplateHash: "th-1", Summary: "duplicate retry",
		},
	}
	if _, err := IngestTrajectories(ctx, db, trajs, IngestOptions{CampaignID: "c-pa"}); err != nil {
		t.Fatalf("IngestTrajectories: %v", err)
	}
	qa, err := AuditDatasetQuality(ctx, db, "c-pa")
	if err != nil {
		t.Fatalf("AuditDatasetQuality: %v", err)
	}
	if qa.VerifiedProgressSteps == 0 || qa.SuppressedSelfCertSteps != 1 {
		t.Fatalf("unexpected QualityAudit process fields: %+v", qa)
	}

	outPath := filepath.Join(dir, "arm_a.jsonl")
	if _, err := ExportDatasetArm(ctx, db, ExportArmOptions{
		CampaignID: "c-pa",
		Arm:        ArmRaw,
		OutPath:    outPath,
	}); err != nil {
		t.Fatalf("ExportDatasetArm: %v", err)
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 JSONL lines, got %d", len(lines))
	}
	var s0 DataSampleV2
	if err := json.Unmarshal([]byte(lines[0]), &s0); err != nil {
		t.Fatal(err)
	}
	if s0.ChecklistGain <= 0 || s0.ProcessCredit <= 0 {
		t.Fatalf("expected positive ChecklistGain & ProcessCredit on ep-1, got %+v", s0)
	}

	// Verify buildExtractedEvidence parses PAIR-V IR markers.
	evNoop := buildExtractedEvidence(Trajectory{
		Verdict:      "GAIN",
		TraceExcerpt: "ir-diff(amdgcn, family=interleave): noop=true realized=false false_dep_blocking=false",
	}, DistillEvidencePacket{MeasuredEvidence: map[string]float64{"speedup_median": 1.1}})
	if !evNoop.IRRealizationChecked || !evNoop.IRNoOp || evNoop.IRTransformationRealized {
		t.Fatalf("expected ir_noop parsed in buildExtractedEvidence, got %+v", evNoop)
	}
	evBlocked := buildExtractedEvidence(Trajectory{
		Verdict:      "REGRESSION",
		TraceExcerpt: "ir-diff(riscv-v, family=interleave): noop=false realized=true false_dep_blocking=true",
	}, DistillEvidencePacket{MeasuredEvidence: map[string]float64{"speedup_median": 0.85}})
	if !evBlocked.IRRealizationChecked || evBlocked.IRNoOp || !evBlocked.IRTransformationRealized || !evBlocked.PostRAFalseDepBlocked {
		t.Fatalf("expected false_dep_blocking parsed in buildExtractedEvidence, got %+v", evBlocked)
	}
}
