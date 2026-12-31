package datarsi

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

const (
	// DefaultEvidenceMaxChars bounds the dehydrated evidence packet (< ~3000 tokens).
	DefaultEvidenceMaxChars = 9600
	CardSchemaV1            = "karsi-kb-card/v1"
)

// DistillCaller invokes an LLM (injected from L4 via L2 internal/gateway) without coupling L1 to HTTP.
type DistillCaller func(ctx context.Context, systemPrompt, userPrompt string, jsonSchema map[string]any) (string, error)

// HardwareContext describes the target hardware & toolchain for offline distillation.
type HardwareContext struct {
	Vendor     string `json:"vendor,omitempty"`
	Arch       string `json:"arch"`
	WaveMode   string `json:"wave_mode,omitempty"`
	DSL        string `json:"dsl,omitempty"`
	Compiler   string `json:"compiler,omitempty"`
	SDKVersion string `json:"sdk_version,omitempty"`
}

// DistillEvidencePacket is the script-dehydrated objective JSON fed to the weak-model distiller.
type DistillEvidencePacket struct {
	EpisodeID        string             `json:"episode_id"`
	HardwareContext  HardwareContext    `json:"hardware_context"`
	Operator         string             `json:"operator,omitempty"`
	Verdict          string             `json:"verdict"`
	FailClass        string             `json:"fail_class,omitempty"`
	CodeDiffSummary  string             `json:"code_diff_summary,omitempty"`
	TraceExcerpt     string             `json:"trace_excerpt,omitempty"`
	AdoptedWikiIDs   []string           `json:"adopted_wiki_ids,omitempty"`
	MeasuredEvidence map[string]float64 `json:"measured_evidence"`
}

// BulletTag is the ACE Reflector utility rating for a previously adopted card or bullet.
type BulletTag struct {
	ID  string `json:"wiki_id"`
	Tag string `json:"tag"` // helpful | harmful | neutral
}

// DistillOutput matches the strict weak-model JSON schema emitted by the single-step distiller.
type DistillOutput struct {
	ErrorOrGainIdentification string             `json:"error_or_gain_identification"`
	RootCauseAnalysis         string             `json:"root_cause_analysis"`
	CorrectApproach           string             `json:"correct_approach"`
	BulletTags                []BulletTag        `json:"bullet_tags,omitempty"`
	ShouldEmitCard            bool               `json:"should_emit_card"`
	CandidateCard             *rsi.CandidateCard `json:"candidate_card,omitempty"`
}

// DistillConfig configures offline Extract -> Distill -> Gate execution.
type DistillConfig struct {
	CampaignID       string
	Scope            string
	Hardware         HardwareContext
	Limits           rsi.HardwareLimits
	AdoptedBulletIDs []string
	OutDir           string
	DryRun           bool
	ReadOnly         bool
	MaxTrajectories  int
	MaxActiveBullets int
	MinHarmfulPrune  int
	ValidateCardJSON func(cardPath string, raw []byte) error
}

// DistillReport summarizes admitted, confirmed, rejected, and drifted cards from one distill run.
type DistillReport struct {
	CampaignID      string   `json:"campaign_id"`
	Processed       int      `json:"processed"`
	Admitted        int      `json:"admitted"`
	Confirmed       int      `json:"confirmed"`
	Rejected        int      `json:"rejected"`
	BulletsTagged   int      `json:"bullets_tagged"`
	LineageReconcil int      `json:"lineage_reconciled"`
	WrittenFiles    []string `json:"written_files,omitempty"`
	RejectReasons   []string `json:"reject_reasons,omitempty"`
}

// BuildEvidencePacket builds a strictly bounded objective JSON packet from one Trajectory.
func BuildEvidencePacket(t Trajectory, hw HardwareContext, adoptedIDs []string, maxChars int) DistillEvidencePacket {
	if maxChars <= 0 {
		maxChars = DefaultEvidenceMaxChars
	}
	if hw.Arch == "" {
		hw.Arch = firstNonEmpty(t.ArchTag, "unknown")
	}
	speedupRatio, _ := memory.SpeedupFromReductionPct(t.SpeedupPct)
	measured := map[string]float64{
		"speedup_median": round4(speedupRatio),
		"speedup_pct":    round4(t.SpeedupPct),
		"sol_delta":      round4(t.SOLDelta),
	}
	diffBudget := maxChars / 2
	traceBudget := maxChars / 3
	return DistillEvidencePacket{
		EpisodeID:        t.EpisodeID,
		HardwareContext:  hw,
		Operator:         firstNonEmpty(t.BottleneckTag, t.Family),
		Verdict:          t.Verdict,
		FailClass:        t.FailClass,
		CodeDiffSummary:  clipChars(firstNonEmpty(t.DiffHunk, t.Summary), diffBudget),
		TraceExcerpt:     clipChars(t.TraceExcerpt, traceBudget),
		AdoptedWikiIDs:   adoptedIDs,
		MeasuredEvidence: measured,
	}
}

// BuildDistillPrompts produces the weak-model compatible system/user prompts and JSON Schema.
func BuildDistillPrompts(pkt DistillEvidencePacket) (systemPrompt, userPrompt string, schema map[string]any) {
	systemPrompt = strings.Join([]string{
		"You are an offline GPU kernel experience distiller (ACE Reflector + 4-track wiki-gate).",
		"You receive an objective extracted evidence packet and must output ONE valid JSON object only (no markdown fences or extra prose).",
		"Hard rules (violations are mechanically rejected by wiki-gate):",
		"1. Do NOT fabricate numbers: every value in candidate_card.measured_evidence must match measured_evidence verbatim.",
		"2. Lock applies_to.arch strictly to [hardware_context.arch]; never emit 'generic' for non-doc cards.",
		"3. Four-track admission:",
		"   - technique-card: only for verified gain above noise floor.",
		"   - anti-strategy: deterministic compile/spill/LDS hard fault or verified clear regression (<=0.92x).",
		"   - symptom-card: quantified profiler signature relieved by the change.",
		"   - should_emit_card=false: syntax/name typos or minor sweep jitter.",
		"4. mechanism must explain the underlying hardware/compiler cause (>= 25 characters).",
		"5. boundary must state counter-conditions where the card must NOT be applied (>= 15 characters, distinct from when_narrow).",
	}, "\n")

	pktJSON, _ := json.MarshalIndent(pkt, "", "  ")
	userPrompt = "Evidence packet:\n" + string(pktJSON) + "\n\nRespond with a single JSON object matching the schema."

	schema = map[string]any{
		"type": "object",
		"properties": map[string]any{
			"error_or_gain_identification": map[string]any{"type": "string"},
			"root_cause_analysis":          map[string]any{"type": "string"},
			"correct_approach":             map[string]any{"type": "string"},
			"bullet_tags": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"wiki_id": map[string]any{"type": "string"},
						"tag":     map[string]any{"type": "string", "enum": []string{"helpful", "harmful", "neutral"}},
					},
					"required": []string{"wiki_id", "tag"},
				},
			},
			"should_emit_card": map[string]any{"type": "boolean"},
			"candidate_card": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"type":              map[string]any{"type": "string", "enum": []string{"technique-card", "anti-strategy", "symptom-card"}},
					"arch":              map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					"wave_mode":         map[string]any{"type": "string"},
					"when_narrow":       map[string]any{"type": "string"},
					"when_broad":        map[string]any{"type": "string"},
					"boundary":          map[string]any{"type": "string"},
					"index_summary":     map[string]any{"type": "string"},
					"failure_category":  map[string]any{"type": "string"},
					"mechanism":         map[string]any{"type": "string"},
					"measured_evidence": map[string]any{"type": "object"},
				},
			},
		},
		"required": []string{"error_or_gain_identification", "root_cause_analysis", "correct_approach", "should_emit_card"},
	}
	return systemPrompt, userPrompt, schema
}

// DistillCampaign runs offline Extract -> Distill -> 4-Track Gate -> Incremental Card Write.
// When caller == nil, runs in deterministic zero-LLM mode.
func DistillCampaign(ctx context.Context, db *store.DB, cfg DistillConfig, caller DistillCaller) (DistillReport, error) {
	if db == nil {
		return DistillReport{}, fmt.Errorf("datarsi.DistillCampaign: db is nil")
	}
	if cfg.CampaignID == "" {
		cfg.CampaignID = "default"
	}
	if cfg.Scope == "" {
		cfg.Scope = cfg.CampaignID
	}
	if cfg.MaxActiveBullets <= 0 {
		cfg.MaxActiveBullets = 24
	}
	if cfg.MinHarmfulPrune <= 0 {
		cfg.MinHarmfulPrune = 2
	}

	rep := DistillReport{CampaignID: cfg.CampaignID}
	derivedFrom := campaignDerivedTasks(ctx, db, cfg.CampaignID)
	if !cfg.DryRun && cfg.OutDir != "" {
		if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
			return rep, err
		}
		reconciled, rerr := reconcileExistingDir(cfg.OutDir, rsi.RuntimeEnv{
			GPUArch:    cfg.Hardware.Arch,
			Compiler:   cfg.Hardware.Compiler,
			SDKVersion: cfg.Hardware.SDKVersion,
		})
		if rerr != nil {
			return rep, rerr
		}
		rep.LineageReconcil = reconciled
	}

	seenDedup := loadExistingDedupHashes(cfg.OutDir)
	trajs, err := ListTrajectories(ctx, db, cfg.CampaignID)
	if err != nil {
		return rep, err
	}
	if cfg.MaxTrajectories > 0 && len(trajs) > cfg.MaxTrajectories {
		trajs = trajs[:cfg.MaxTrajectories]
	}
	var sessionAdmittedGuards []verify.GuardedActionItem

	for _, t := range trajs {
		if t.MaskSample {
			continue
		}
		v := strings.ToUpper(strings.TrimSpace(t.Verdict))
		if v == "CONTROL_ONLY" || v == "INCONCLUSIVE" || v == "NOISY" {
			continue
		}
		rep.Processed++
		// A card speaks for the hardware that was measured. A result from elsewhere is a guess, not a measurement.
		if cfg.Hardware.Arch != "" && t.ArchTag != "" && !verify.SameArch(t.ArchTag, cfg.Hardware.Arch) {
			rep.Rejected++
			rep.RejectReasons = append(rep.RejectReasons, fmt.Sprintf("%s: measured on %s, not on %s", t.EpisodeID, t.ArchTag, cfg.Hardware.Arch))
			continue
		}
		pkt := BuildEvidencePacket(t, cfg.Hardware, cfg.AdoptedBulletIDs, DefaultEvidenceMaxChars)
		ev := buildExtractedEvidence(t, pkt)

		var out DistillOutput
		if caller == nil {
			out = deterministicDistill(t, pkt, ev)
		} else {
			sys, user, schema := BuildDistillPrompts(pkt)
			raw, cerr := caller(ctx, sys, user, schema)
			if cerr != nil {
				rep.Rejected++
				rep.RejectReasons = append(rep.RejectReasons, fmt.Sprintf("%s: caller error: %v", t.EpisodeID, cerr))
				continue
			}
			clean := stripJSONFence(raw)
			if jerr := json.Unmarshal([]byte(clean), &out); jerr != nil {
				rep.Rejected++
				rep.RejectReasons = append(rep.RejectReasons, fmt.Sprintf("%s: invalid JSON: %v", t.EpisodeID, jerr))
				continue
			}
		}

		// Apply ACE bullet utility tags immediately (decoupled from card admission).
		var tagDeltas []store.PlaybookDelta
		for _, bt := range out.BulletTags {
			switch strings.ToLower(strings.TrimSpace(bt.Tag)) {
			case "helpful":
				tagDeltas = append(tagDeltas, store.PlaybookDelta{Action: "bump_helpful", ID: bt.ID})
			case "harmful":
				tagDeltas = append(tagDeltas, store.PlaybookDelta{Action: "bump_harmful", ID: bt.ID})
			}
		}
		if len(tagDeltas) > 0 && !cfg.DryRun && !cfg.ReadOnly {
			if derr := db.ApplyPlaybookDeltas(ctx, tagDeltas); derr != nil {
				return rep, fmt.Errorf("apply playbook bullet tags for %s: %w", t.EpisodeID, derr)
			}
			rep.BulletsTagged += len(tagDeltas)
		}

		if !out.ShouldEmitCard || out.CandidateCard == nil {
			continue
		}
		card := *out.CandidateCard
		card.Source = "kernel_wiki" // a fixed label of this pipeline, not something the model decides
		if card.Status == "" {
			card.Status = "validated"
		}
		if card.Compiler == "" {
			card.Compiler = cfg.Hardware.Compiler
		}
		if card.SDKVersion == "" {
			card.SDKVersion = cfg.Hardware.SDKVersion
		}
		// Enforce strict arch locking to the active evidence packet.
		if len(card.Arch) == 0 {
			card.Arch = []string{strings.ToLower(pkt.HardwareContext.Arch)}
		}
		if i := slices.IndexFunc(card.Arch, func(a string) bool { return !verify.SameArch(a, pkt.HardwareContext.Arch) }); i >= 0 {
			rep.Rejected++
			rep.RejectReasons = append(rep.RejectReasons, fmt.Sprintf("%s: card claims %s, but the evidence is from %s", t.EpisodeID, card.Arch[i], pkt.HardwareContext.Arch))
			continue
		}

		gateLimits := prepareDistillGuardLimits(cfg, sessionAdmittedGuards)
		gate := rsi.EvaluateCandidateCard(card, ev, gateLimits)
		if gate.Status != "" {
			card.Status = gate.Status
		}
		if t.ArchTag == "" {
			card.Status = rsi.StatusNeedsRevalidation // nothing says where this was measured
		}
		if gate.Verdict != rsi.VerdictInsert {
			rep.Rejected++
			rep.RejectReasons = append(rep.RejectReasons, fmt.Sprintf("%s: %s", t.EpisodeID, strings.Join(gate.Reasons, "; ")))
			continue
		}

		// Deterministic dedup by (arch, type, normalized summary hash).
		dk := cardDedupKey(card)
		if seenDedup[dk] {
			rep.Confirmed++
			continue
		}
		seenDedup[dk] = true
		card.ID = assignCardID(card, dk)
		recordSessionCardGuard(&sessionAdmittedGuards, card)
		rep.Admitted++

		if !cfg.DryRun && cfg.OutDir != "" {
			outPath, payload, merr := marshalCardJSON(cfg.OutDir, card, pkt, derivedFrom)
			if merr != nil {
				return rep, merr
			}
			if cfg.ValidateCardJSON != nil {
				if verr := cfg.ValidateCardJSON(outPath, payload); verr != nil {
					for _, written := range rep.WrittenFiles {
						_ = os.Remove(written)
					}
					rep.WrittenFiles = nil
					return rep, verr
				}
			}
			if werr := proc.WriteFileAtomic(outPath, payload, 0o644); werr != nil {
				return rep, werr
			}
			rep.WrittenFiles = append(rep.WrittenFiles, outPath)
		}
	}

	if !cfg.DryRun && !cfg.ReadOnly && rep.BulletsTagged > 0 {
		if _, perr := db.PrunePlaybook(ctx, cfg.Scope, cfg.MaxActiveBullets, cfg.MinHarmfulPrune); perr != nil {
			return rep, fmt.Errorf("prune playbook for %s: %w", cfg.Scope, perr)
		}
	}
	return rep, nil
}

func buildExtractedEvidence(t Trajectory, pkt DistillEvidencePacket) rsi.ExtractedEvidence {
	v := learningVerdict(t.Verdict, "")
	fc := strings.ToLower(strings.TrimSpace(t.FailClass))
	isTypo := strings.Contains(fc, "syntax") || strings.Contains(fc, "typo") || strings.Contains(fc, "nameerror") ||
		memory.IsSourceSlip(v, t.TraceExcerpt)
	speedupRatio := pkt.MeasuredEvidence["speedup_median"]
	ev := rsi.ExtractedEvidence{
		CorrectnessPass:          v == "GAIN" || verify.IsSlowerVerdict(v),
		ErrRatio:                 t.Evidence.ErrRatio,
		EngagementVerified:       v == "GAIN" && !t.IsAntiHackNegative,
		SpeedupMedian:            speedupRatio,
		SpreadPct:                t.Evidence.SpreadPct,
		DeterministicCompileFail: v == "COMPILE_ERROR" || v == "SANITIZER_ERROR" || (v == "REJECTED_T0" && !isTypo),
		IsSyntaxOrNameTypo:       isTypo,
		HasResourceOrCounterDrop: t.Evidence.ResourceDrop,
		MeasuredEvidence:         pkt.MeasuredEvidence,
	}
	traceLow := strings.ToLower(t.TraceExcerpt + " " + pkt.TraceExcerpt)
	if strings.Contains(traceLow, "ir-diff(") || strings.Contains(traceLow, "ir_noop=") ||
		strings.Contains(traceLow, "noop=true") || strings.Contains(traceLow, "isa_noop") ||
		strings.Contains(traceLow, "false_dep_blocking=") {
		ev.IRRealizationChecked = true
		ev.IRNoOp = strings.Contains(traceLow, "ir_noop=true") || strings.Contains(traceLow, "noop=true") || strings.Contains(traceLow, "isa_noop=true")
		ev.IRTransformationRealized = !ev.IRNoOp && !strings.Contains(traceLow, "realized=false")
		ev.PostRAFalseDepBlocked = strings.Contains(traceLow, "false_dep_blocking=true")
	}
	return ev
}

func deterministicDistill(t Trajectory, pkt DistillEvidencePacket, ev rsi.ExtractedEvidence) DistillOutput {
	out := DistillOutput{
		ErrorOrGainIdentification: clipChars(firstNonEmpty(t.Summary, t.Verdict), 200),
		RootCauseAnalysis:         "INSUFFICIENT_EVIDENCE",
		CorrectApproach:           "Inspect hardware counters and verify within target architecture bounds.",
	}
	for _, id := range pkt.AdoptedWikiIDs {
		tag := "neutral"
		if ev.CorrectnessPass && ev.SpeedupMedian >= 1.05 {
			tag = "helpful"
		} else if ev.DeterministicCompileFail || (ev.CorrectnessPass && ev.SpeedupMedian <= 0.92) {
			tag = "harmful"
		}
		out.BulletTags = append(out.BulletTags, BulletTag{ID: id, Tag: tag})
	}
	if ev.IsSyntaxOrNameTypo {
		return out
	}
	op := firstNonEmpty(t.BottleneckTag, t.Family, "kernel")
	arch := strings.ToLower(strings.TrimSpace(pkt.HardwareContext.Arch))
	if arch == "" || arch == "unknown" {
		return out
	}
	whenGuard, actionKey := inferDeterministicCardGuardFields(t, pkt, op, arch)
	if ev.CorrectnessPass && ev.EngagementVerified && ev.SpeedupMedian >= 1.05 {
		out.ShouldEmitCard = true
		out.CandidateCard = &rsi.CandidateCard{
			Source:           "kernel_wiki",
			SchemaVersion:    CardSchemaV1,
			Type:             "technique-card",
			Status:           "validated",
			Vendor:           pkt.HardwareContext.Vendor,
			Arch:             []string{arch},
			WaveMode:         pkt.HardwareContext.WaveMode,
			DSL:              nonEmptySlice(pkt.HardwareContext.DSL),
			Operators:        []string{op},
			WhenNarrow:       fmt.Sprintf("%s on %s", op, arch),
			WhenBroad:        fmt.Sprintf("Verified gain for %s family on %s", op, arch),
			Boundary:         fmt.Sprintf("Do not apply outside %s or when input shape/stride lacks %s headroom.", arch, op),
			WhenGuard:        whenGuard,
			ActionKey:        actionKey,
			IndexSummary:     fmt.Sprintf("Apply %s optimization on %s (measured %.2fx).", op, arch, ev.SpeedupMedian),
			Mechanism:        fmt.Sprintf("Measured execution on %s confirmed %s achieved %.2fx speedup (SOL delta %+.3f) with valid output.", arch, op, ev.SpeedupMedian, t.SOLDelta),
			Procedure:        clipChars(firstNonEmpty(t.DiffHunk, t.Summary), 400),
			MeasuredEvidence: pkt.MeasuredEvidence,
		}
		return out
	}
	if ev.DeterministicCompileFail || (ev.CorrectnessPass && ev.SpeedupMedian <= 0.92) {
		fc := firstNonEmpty(t.FailClass, t.Verdict)
		cat := "toolchain_bug"
		if strings.Contains(strings.ToLower(fc), "lds") || strings.Contains(strings.ToLower(fc), "vgpr") || strings.Contains(strings.ToLower(fc), "smem") {
			cat = "hardware_limit"
		} else if ev.CorrectnessPass && ev.SpeedupMedian <= 0.92 {
			cat = "perf_regression"
		}
		out.ShouldEmitCard = true
		out.CandidateCard = &rsi.CandidateCard{
			Source:           "kernel_wiki",
			SchemaVersion:    CardSchemaV1,
			Type:             "anti-strategy",
			Status:           "validated",
			Vendor:           pkt.HardwareContext.Vendor,
			Arch:             []string{arch},
			WaveMode:         pkt.HardwareContext.WaveMode,
			DSL:              nonEmptySlice(pkt.HardwareContext.DSL),
			Operators:        []string{op},
			FailureCategory:  cat,
			WhenNarrow:       fmt.Sprintf("%s triggers %s on %s", op, fc, arch),
			WhenBroad:        fmt.Sprintf("Deterministic %s failure mode on %s", cat, arch),
			Boundary:         fmt.Sprintf("Specific to %s (%s); re-evaluate if resource limits or toolchain change.", arch, cat),
			WhenGuard:        whenGuard,
			ActionKey:        actionKey,
			IndexSummary:     fmt.Sprintf("Avoid %s pattern causing %s on %s.", op, fc, arch),
			Mechanism:        fmt.Sprintf("Deterministic %s (%s) observed on %s during %s evaluation: %s", cat, fc, arch, op, clipChars(firstNonEmpty(t.TraceExcerpt, t.Summary), 200)),
			MeasuredEvidence: pkt.MeasuredEvidence,
		}
	}
	return out
}

func cardDedupKey(c rsi.CandidateCard) string {
	norm := strings.Join(strings.Fields(strings.ToLower(strings.Join(c.Arch, ",")+"|"+c.Type+"|"+firstNonEmpty(c.IndexSummary, c.Mechanism))), " ")
	sum := sha256.Sum256([]byte(norm))
	return hex.EncodeToString(sum[:8])
}

func assignCardID(c rsi.CandidateCard, dk string) string {
	arch := "arch"
	if len(c.Arch) > 0 && c.Arch[0] != "" {
		arch = strings.ToLower(c.Arch[0])
	}
	return fmt.Sprintf("distilled::%s.%s.%s", arch, c.Type, dk)
}

func loadExistingDedupHashes(dir string) map[string]bool {
	out := make(map[string]bool)
	if dir == "" {
		return out
	}
	ents, err := os.ReadDir(dir)
	if err != nil {
		return out
	}
	for _, e := range ents {
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".json") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			continue
		}
		var doc struct {
			Type         string `json:"type"`
			IndexSummary string `json:"index_summary"`
			AppliesTo    struct {
				Arch []string `json:"arch"`
			} `json:"applies_to"`
		}
		if json.Unmarshal(raw, &doc) == nil && doc.Type != "" {
			out[cardDedupKey(rsi.CandidateCard{Arch: doc.AppliesTo.Arch, Type: doc.Type, IndexSummary: doc.IndexSummary})] = true
		}
	}
	return out
}

func reconcileExistingDir(dir string, env rsi.RuntimeEnv) (int, error) {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return 0, err
	}
	changed := 0
	for _, e := range ents {
		if e.IsDir() || !strings.HasSuffix(strings.ToLower(e.Name()), ".json") {
			continue
		}
		p := filepath.Join(dir, e.Name())
		raw, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		var doc map[string]any
		if json.Unmarshal(raw, &doc) != nil {
			continue
		}
		var cc rsi.CandidateCard
		cc.Type, _ = doc["type"].(string)
		cc.Status, _ = doc["status"].(string)
		if ap, ok := doc["applies_to"].(map[string]any); ok {
			if arr, ok := ap["arch"].([]any); ok {
				for _, x := range arr {
					if s, ok := x.(string); ok {
						cc.Arch = append(cc.Arch, s)
					}
				}
			}
		}
		if pl, ok := doc["payload"].(map[string]any); ok {
			cc.FailureCategory, _ = pl["failure_category"].(string)
		}
		if pv, ok := doc["provenance"].(map[string]any); ok {
			cc.Compiler, _ = pv["compiler"].(string)
			cc.SDKVersion, _ = pv["sdk_version"].(string)
		}
		newStatus := rsi.ReconcileToolchainLineage(cc, env)
		if newStatus != cc.Status {
			doc["status"] = newStatus
			b, merr := json.MarshalIndent(doc, "", "  ")
			if merr != nil {
				return changed, merr
			}
			if werr := proc.WriteFileAtomic(p, append(b, '\n'), 0o644); werr != nil {
				return changed, werr
			}
			changed++
		}
	}
	return changed, nil
}

func campaignDerivedTasks(ctx context.Context, db *store.DB, campaignID string) []string {
	if db == nil || strings.TrimSpace(campaignID) == "" {
		return nil
	}
	c, err := db.GetCampaign(ctx, campaignID)
	if err != nil {
		return nil
	}
	var meta map[string]any
	_ = json.Unmarshal([]byte(c.MetadataJSON), &meta)
	var out []string
	addTask := func(raw string) {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			return
		}
		if t := kb.TaskName(raw); kb.UsableTaskName(t) && !slices.Contains(out, t) {
			out = append(out, t)
		}
	}
	for _, k := range []string{"control_path", "baseline_path", "operator", "task", "task_id"} {
		if v, ok := meta[k].(string); ok {
			addTask(v)
		}
	}
	if len(out) == 0 && kb.UsableTaskName(c.Name) {
		addTask(c.Name)
	}
	return out
}

func marshalCardJSON(dir string, c rsi.CandidateCard, pkt DistillEvidencePacket, derivedFrom []string) (string, []byte, error) {
	doc := map[string]any{
		"store":          "gpu_wiki",
		"wiki_id":        c.ID,
		"source":         "kernel_wiki",
		"schema_version": CardSchemaV1,
		"type":           c.Type,
		"status":         c.Status,
		"applies_to": map[string]any{
			"vendor":    c.Vendor,
			"arch":      c.Arch,
			"wave_mode": c.WaveMode,
			"dsl":       c.DSL,
			"operators": c.Operators,
		},
		"when_conditions": buildCardWhenConditionsMap(c),
		"index_summary":   c.IndexSummary,
		"payload": map[string]any{
			"failure_category":               c.FailureCategory,
			"symptom_or_when_to_use":         c.SymptomOrWhen,
			"mechanism":                      c.Mechanism,
			"procedure_or_alternative":       c.Procedure,
			"memory_and_do_no_harm_contract": c.DoNoHarm,
		},
		"provenance": map[string]any{
			"episode_id":        pkt.EpisodeID,
			"compiler":          c.Compiler,
			"sdk_version":       c.SDKVersion,
			"distilled_at":      time.Now().UTC().Format(time.RFC3339),
			"measured_evidence": c.MeasuredEvidence,
		},
	}
	if len(derivedFrom) > 0 {
		doc["derived_from"] = derivedFrom
	}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return "", nil, err
	}
	fname := strings.NewReplacer("::", "_", ".", "_", "/", "_").Replace(c.ID) + ".json"
	return filepath.Join(dir, fname), append(b, '\n'), nil
}

func stripJSONFence(s string) string {
	t := strings.TrimSpace(s)
	if strings.HasPrefix(t, "```") {
		if idx := strings.Index(t, "\n"); idx >= 0 {
			t = t[idx+1:]
		}
		t = strings.TrimSuffix(strings.TrimSpace(t), "```")
	}
	return strings.TrimSpace(t)
}

func clipChars(s string, max int) string {
	r := []rune(strings.TrimSpace(s))
	if max <= 0 || len(r) <= max {
		return string(r)
	}
	return string(r[:max]) + "..."
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func nonEmptySlice(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	return []string{strings.TrimSpace(s)}
}
