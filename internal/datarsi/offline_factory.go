package datarsi

import (
	"cmp"
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/proc"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// hintedSuffix marks the copy of a trajectory that carries a teacher hint.
const hintedSuffix = ":hinted"

// ListTrajectories returns all datarsi_trajectories rows for campaignID (or all campaigns if empty).
func ListTrajectories(ctx context.Context, db *store.DB, campaignID string) ([]Trajectory, error) {
	if db == nil {
		return nil, fmt.Errorf("datarsi.ListTrajectories: db is nil")
	}
	var hasTable int
	if err := db.Raw().QueryRowContext(ctx, `SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'datarsi_trajectories'`).Scan(&hasTable); err != nil {
		return nil, err
	}
	if hasTable == 0 {
		return nil, nil
	}
	evidenceCols := "evidence_json, raw_json"
	var have int
	if err := db.Raw().QueryRowContext(ctx, `SELECT COUNT(*) FROM pragma_table_info('datarsi_trajectories') WHERE name = 'raw_json'`).Scan(&have); err != nil {
		return nil, err
	}
	if have == 0 {
		evidenceCols = "'{}', ''"
	}
	q := `SELECT episode_id, campaign_id, submission_id, node_id, source_sha256,
	             chain_id, turn_index, parent_id, family,
	             bottleneck_tag, arch_tag, oracle_version, verdict, original_verdict,
	             regraded, sol_score, sol_delta, speedup_pct, discounted_sol_return,
	             compile_recovered, is_anti_hack_negative, mask_sample, mask_reason,
	             process_credit, checklist_gain, semantic_regression,
	             template_hash, difficulty_bucket,
	             fail_class, cases_json, before_slice, after_slice, diff_hunk,
	             trace_excerpt, summary, created_at, ` + evidenceCols + `
	      FROM datarsi_trajectories`
	var args []any
	if campaignID != "" {
		q += " WHERE campaign_id = ?"
		args = append(args, campaignID)
	}
	q += " ORDER BY chain_id ASC, turn_index ASC, episode_id ASC"
	rows, err := db.Raw().QueryContext(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Trajectory
	for rows.Next() {
		var t Trajectory
		var reg, rec, anti, msk, semReg int
		var casesJSON, evidenceJSON, rawJSON string
		if err := rows.Scan(
			&t.EpisodeID, &t.CampaignID, &t.SubmissionID, &t.NodeID, &t.SourceSHA256,
			&t.ChainID, &t.TurnIndex, &t.ParentID, &t.Family,
			&t.BottleneckTag, &t.ArchTag, &t.OracleVersion, &t.Verdict, &t.OriginalVerdict,
			&reg, &t.SOLScore, &t.SOLDelta, &t.SpeedupPct, &t.DiscountedSOLReturn,
			&rec, &anti, &msk, &t.MaskReason,
			&t.ProcessCredit, &t.ChecklistGain, &semReg,
			&t.TemplateHash, &t.DifficultyBucket,
			&t.FailClass, &casesJSON, &t.BeforeSlice, &t.AfterSlice, &t.DiffHunk,
			&t.TraceExcerpt, &t.Summary, &t.CreatedAt, &evidenceJSON, &rawJSON,
		); err != nil {
			return nil, err
		}
		t.Regraded = reg != 0
		t.CompileRecovered = rec != 0
		t.IsAntiHackNegative = anti != 0
		t.MaskSample = msk != 0
		t.SemanticRegression = semReg != 0
		_ = json.Unmarshal([]byte(casesJSON), &t.Cases)
		if err := json.Unmarshal([]byte(evidenceJSON), &t.Evidence); err != nil {
			return nil, fmt.Errorf("evidence of %s: %w", t.EpisodeID, err)
		}
		if rawJSON != "" {
			t.raw = new(Trajectory)
			if err := json.Unmarshal([]byte(rawJSON), t.raw); err != nil {
				return nil, fmt.Errorf("raw labels of %s: %w", t.EpisodeID, err)
			}
		}
		out = append(out, t)
	}
	return out, rows.Err()
}

// ListFailureClusters returns failure clusters filtered by campaign, minCount, and escalation flag.
func ListFailureClusters(ctx context.Context, db *store.DB, campaignID string, minCount int, onlyUnescalated bool) ([]FailureCluster, error) {
	if db == nil {
		return nil, fmt.Errorf("datarsi.ListFailureClusters: db is nil")
	}
	var conds []string
	var args []any
	if campaignID != "" {
		conds = append(conds, "campaign_id = ?")
		args = append(args, campaignID)
	}
	if minCount > 0 {
		conds = append(conds, "count >= ?")
		args = append(args, minCount)
	}
	if onlyUnescalated {
		conds = append(conds, "escalated = 0")
	}
	q := `SELECT cluster_id, campaign_id, fail_class, signature, count,
	             episode_ids_json, sample_traces_json, sample_diffs_json, escalated, updated_at
	      FROM datarsi_failure_clusters`
	if len(conds) > 0 {
		q += " WHERE " + strings.Join(conds, " AND ")
	}
	q += " ORDER BY count DESC, cluster_id ASC"
	rows, err := db.Raw().QueryContext(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []FailureCluster
	for rows.Next() {
		var c FailureCluster
		var epJ, trJ, dfJ string
		var esc int
		if err := rows.Scan(&c.ClusterID, &c.CampaignID, &c.FailClass, &c.Signature, &c.Count, &epJ, &trJ, &dfJ, &esc, &c.UpdatedAt); err != nil {
			return nil, err
		}
		_ = json.Unmarshal([]byte(epJ), &c.EpisodeIDs)
		_ = json.Unmarshal([]byte(trJ), &c.SampleTraces)
		_ = json.Unmarshal([]byte(dfJ), &c.SampleDiffs)
		c.Escalated = esc != 0
		out = append(out, c)
	}
	return out, rows.Err()
}

// MarkClusterEscalated marks a failure cluster as escalated to a declarative rule or enforcer.
func MarkClusterEscalated(ctx context.Context, db *store.DB, clusterID string) error {
	if db == nil {
		return fmt.Errorf("datarsi.MarkClusterEscalated: db is nil")
	}
	return db.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `UPDATE datarsi_failure_clusters SET escalated = 1, updated_at = ? WHERE cluster_id = ?`, nowUTC(), clusterID)
		return err
	})
}

func groupKeyFor(t Trajectory) string {
	cases := append([]string(nil), t.Cases...)
	sort.Strings(cases)
	return t.ParentID + "|" + strings.Join(cases, ",")
}

// AuditDatasetQuality inspects template duplicates (AutoSFT), GRPO zero-variance groups
// (Meta-Autodata), chain recovery rate, and difficulty buckets.
func AuditDatasetQuality(ctx context.Context, db *store.DB, campaignID string) (QualityAudit, error) {
	trajs, err := ListTrajectories(ctx, db, campaignID)
	if err != nil {
		return QualityAudit{}, err
	}
	audit := QualityAudit{
		CampaignID:       campaignID,
		DifficultyCounts: map[string]int{},
	}
	tplCounts := map[string]int{}
	byGroup := map[string][]float64{}
	chains := map[string]bool{}
	recoveredChains := map[string]bool{}

	for _, t := range trajs {
		audit.TotalTrajectories++
		if t.Verdict == "GAIN" {
			audit.PositiveCount++
		} else {
			audit.NegativeCount++
		}
		if t.IsAntiHackNegative {
			audit.AntiHackNegatives++
		}
		if t.MaskSample {
			audit.MaskedCount++
		}
		if t.Regraded {
			audit.RegradedCount++
		}
		chains[t.ChainID] = true
		if t.CompileRecovered {
			audit.CompileRecoveries++
			recoveredChains[t.ChainID] = true
		}
		audit.DifficultyCounts[t.DifficultyBucket]++
		if t.TemplateHash != "" {
			tplCounts[t.TemplateHash]++
		}
		gk := groupKeyFor(t)
		byGroup[gk] = append(byGroup[gk], t.DiscountedSOLReturn)
	}
	audit.ChainCount = len(chains)
	if len(chains) > 0 {
		audit.ChainRecoveryRate = float64(len(recoveredChains)) / float64(len(chains))
	}
	for _, n := range tplCounts {
		if n > 1 {
			audit.TemplateDupClusters++
			audit.TemplateDupExcess += n - 1
		}
	}
	for _, rs := range byGroup {
		if len(rs) == 0 {
			continue
		}
		minR, maxR := rs[0], rs[0]
		for _, r := range rs[1:] {
			if r < minR {
				minR = r
			}
			if r > maxR {
				maxR = r
			}
		}
		if maxR-minR <= 1e-9 {
			audit.ZeroVarianceGroups++
		}
	}
	clusters, err := ListFailureClusters(ctx, db, campaignID, 1, false)
	if err == nil {
		if len(clusters) > 10 {
			clusters = clusters[:10]
		}
		audit.TopFailureClusters = clusters
	}
	if manifests, merr := ListDatasetManifests(ctx, db); merr == nil && len(manifests) > 0 {
		audit.DatasetManifests = manifests
	}
	if hvs, herr := db.ListHarnessVersions(ctx); herr == nil {
		audit.HarnessVersionsCount = len(hvs)
	}
	pa := computeProcessAttribution(trajs)
	audit.VerifiedProgressSteps = pa.verifiedProgressSteps
	audit.FailedChainsWithVerifiedProgress = pa.failedChainsWithVerifiedProgress
	audit.SuccessChainsWithSemanticRegress = pa.successChainsWithSemanticRegress
	audit.SuppressedSelfCertSteps = pa.suppressedSelfCertSteps
	return audit, nil
}

// ListDatasetManifests reads recorded export manifests from datarsi_dataset_manifests.
func ListDatasetManifests(ctx context.Context, db *store.DB) ([]DatasetManifest, error) {
	if db == nil {
		return nil, fmt.Errorf("datarsi.ListDatasetManifests: db is nil")
	}
	rows, err := db.Raw().QueryContext(ctx, `
		SELECT dataset_id, arm, oracle_version, parent_dataset_id, out_path, sha256,
		       total_input, exported_count, dedup_dropped, zero_var_dropped,
		       regrade_flipped, anti_hack_count, stats_json, created_at
		FROM datarsi_dataset_manifests ORDER BY created_at ASC, dataset_id ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []DatasetManifest
	for rows.Next() {
		var m DatasetManifest
		var statsJSON string
		if err := rows.Scan(
			&m.DatasetID, &m.Arm, &m.OracleVersion, &m.ParentDatasetID, &m.OutPath, &m.SHA256,
			&m.TotalInput, &m.ExportedCount, &m.DedupDropped, &m.ZeroVarDropped,
			&m.RegradeFlipped, &m.AntiHackCount, &statsJSON, &m.CreatedAt,
		); err != nil {
			return nil, err
		}
		if statsJSON != "" {
			_ = json.Unmarshal([]byte(statsJSON), &m.Stats)
		}
		out = append(out, m)
	}
	return out, rows.Err()
}

// ExportArmOptions controls one A/B/C/D dataset export.
type ExportArmOptions struct {
	CampaignID          string
	Arm                 string // A_raw | B_regraded | C_resampled | D_rewritten
	DatasetID           string
	ParentDatasetID     string
	OracleVersion       string
	OutPath             string
	RegradeArtifactPath string
	MaxPerTemplateHash  int     // default 2 for C_resampled / D_rewritten
	DiscountGamma       float64 // default 0.75
	SOLFloorFactor      float64 // default 0.45
	RescueResidualHints bool    // InScribe §3.3: emit 1:1 clean+hinted pairs for all-failure zero-variance groups
}

var (
	secretBearerRe = regexp.MustCompile(`(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}`)
	secretKeyRe    = regexp.MustCompile(`(?i)(sk-[A-Za-z0-9_\-]{12,}|api[_-]?key["']?\s*[:=]\s*["']?[A-Za-z0-9_\-]{10,})`)
	homePathRe     = regexp.MustCompile(`/(Users|home)/[A-Za-z0-9._\-]+`)
)

// redactText fails when the verifier cannot redact, because the patterns below know fewer kinds of secret.
func redactText(s string, verifier *verify.Client) (string, error) {
	if s == "" {
		return "", nil
	}
	if verifier == nil {
		return "", errors.New("redact secrets: no verifier")
	}
	s, _, err := verifier.RedactSecrets(s)
	if err != nil {
		return "", fmt.Errorf("redact secrets: %w", err)
	}
	s = secretBearerRe.ReplaceAllString(s, "${1}[REDACTED]")
	s = secretKeyRe.ReplaceAllString(s, "[REDACTED_SECRET]")
	return homePathRe.ReplaceAllString(s, "/$1/[REDACTED_USER]"), nil
}

func loadRegradeOverrides(path string) (map[string]string, string, error) {
	out := make(map[string]string)
	ver := ""
	if path != "" {
		b, err := os.ReadFile(path)
		if err != nil {
			return nil, "", fmt.Errorf("read regrade artifact %q: %w", path, err)
		}
		var art memory.RegradeArtifact
		if err := json.Unmarshal(b, &art); err != nil {
			return nil, "", fmt.Errorf("parse regrade artifact %q: %w", path, err)
		}
		ver = art.OracleVersion
		for k, v := range art.NewVerdicts {
			out[k] = strings.ToUpper(strings.TrimSpace(v))
		}
	}
	return out, ver, nil
}

func sha256HexBytes(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// ExportDatasetArm writes a redacted karsi-datarsi-sample/v2 JSONL dataset plus manifest and SQLite row.
func ExportDatasetArm(ctx context.Context, db *store.DB, opts ExportArmOptions) (DatasetManifest, error) {
	vc, err := verify.NewClient("")
	if err != nil {
		return DatasetManifest{}, fmt.Errorf("redact the dataset: %w", err)
	}
	defer vc.Close()
	return exportArm(ctx, db, opts, vc)
}

func exportArm(ctx context.Context, db *store.DB, opts ExportArmOptions, vc *verify.Client) (DatasetManifest, error) {
	if opts.OutPath == "" {
		return DatasetManifest{}, fmt.Errorf("OutPath is required")
	}
	switch opts.Arm {
	case ArmRaw, ArmRegraded, ArmResampled, ArmRewritten:
	default:
		return DatasetManifest{}, fmt.Errorf("invalid arm %q (expected A_raw|B_regraded|C_resampled|D_rewritten)", opts.Arm)
	}
	if opts.MaxPerTemplateHash <= 0 {
		opts.MaxPerTemplateHash = 2
	}
	if opts.DiscountGamma <= 0 || opts.DiscountGamma > 1.0 {
		opts.DiscountGamma = defaultDiscountGamma
	}
	if opts.SOLFloorFactor <= 0 || opts.SOLFloorFactor >= 1.0 {
		opts.SOLFloorFactor = defaultSOLFloorFactor
	}
	if opts.DatasetID == "" {
		opts.DatasetID = fmt.Sprintf("ds-%s-%s", opts.Arm, time.Now().UTC().Format("2006-01-02T150405.000000000"))
	}

	trajs, err := ListTrajectories(ctx, db, opts.CampaignID)
	if err != nil {
		return DatasetManifest{}, err
	}
	overrides, artVer, err := loadRegradeOverrides(opts.RegradeArtifactPath)
	if err != nil {
		return DatasetManifest{}, err
	}
	oracleVer := firstNonEmpty(opts.OracleVersion, artVer)

	totalInput := len(trajs)
	regradeFlipped := 0

	// Arm B/C/D apply non-destructive regrade overrides in memory (or use already-regraded rows).
	working := make([]Trajectory, len(trajs))
	copy(working, trajs)
	for i := range working {
		t := &working[i]
		if opts.Arm == ArmRaw {
			*t = t.rawLabels(opts.SOLFloorFactor)
			continue
		}
		if nv := overrides[t.EpisodeID]; nv != "" {
			if !strings.EqualFold(t.Verdict, nv) {
				regradeFlipped++
			}
			t.regrade(nv, oracleVer, opts.SOLFloorFactor)
			continue
		}
		if t.Regraded {
			if !strings.EqualFold(t.Verdict, t.OriginalVerdict) {
				regradeFlipped++
			}
			t.MaskSample, t.MaskReason = maskAfterRegrade(t.rawLabels(opts.SOLFloorFactor), t.Verdict)
		} else if !t.MaskSample {
			t.MaskSample, t.MaskReason = ClassifyMaskSample(t.Verdict, t.TraceExcerpt, t.Summary, t.DiffHunk, false, false)
		}
	}
	computeChainReturns(working, opts.DiscountGamma)
	procAttr := computeProcessAttribution(working)

	maskedDropped := 0
	// Training arms B/C/D fail-closed drop samples flagged mask_sample=true (infra/stream faults,
	// undecided noise, broken parent lineage); A_raw preserves every row with mask_sample annotated.
	if opts.Arm != ArmRaw {
		var clean []Trajectory
		for _, t := range working {
			if t.MaskSample {
				maskedDropped++
				continue
			}
			clean = append(clean, t)
		}
		working = clean
	}

	dedupDropped := 0
	zeroVarDropped := 0
	rescuedGroups := 0
	type hintMeta struct {
		groupKey   string
		variant    string
		lossMasked bool
		hint       *TeacherDiagnosis
	}
	hintMetaByID := map[string]hintMeta{}

	// Arm C/D apply AutoSFT template deduplication and Meta-Autodata zero-variance group filtering.
	if opts.Arm == ArmResampled || opts.Arm == ArmRewritten {
		// Sort so highest-value samples survive dedup first.
		sort.SliceStable(working, func(i, j int) bool {
			if working[i].IsAntiHackNegative != working[j].IsAntiHackNegative {
				return working[i].IsAntiHackNegative // keep anti-hack examples
			}
			if working[i].DiscountedSOLReturn != working[j].DiscountedSOLReturn {
				return working[i].DiscountedSOLReturn > working[j].DiscountedSOLReturn
			}
			pi := procAttr.credits[working[i].EpisodeID].processCredit
			pj := procAttr.credits[working[j].EpisodeID].processCredit
			if pi != pj {
				return pi > pj
			}
			return working[i].EpisodeID < working[j].EpisodeID
		})
		tplSeen := map[string]int{}
		var deduped []Trajectory
		for _, t := range working {
			if t.TemplateHash != "" && tplSeen[t.TemplateHash] >= opts.MaxPerTemplateHash {
				dedupDropped++
				continue
			}
			if t.TemplateHash != "" {
				tplSeen[t.TemplateHash]++
			}
			deduped = append(deduped, t)
		}
		working = deduped

		// Filter zero-variance GRPO groups ONLY when >=2 groups exist so small campaigns still keep signal.
		byGrp := map[string][]Trajectory{}
		for _, t := range working {
			gk := groupKeyFor(t)
			byGrp[gk] = append(byGrp[gk], t)
		}
		keepGrp := map[string]bool{}
		rescuedGrp := map[string]bool{}
		var rescued []Trajectory
		for gk, items := range byGrp {
			minR, maxR := items[0].DiscountedSOLReturn, items[0].DiscountedSOLReturn
			p0 := procAttr.credits[items[0].EpisodeID].processCredit
			minP, maxP := p0, p0
			hasGain := false
			for _, it := range items {
				if it.DiscountedSOLReturn < minR {
					minR = it.DiscountedSOLReturn
				}
				if it.DiscountedSOLReturn > maxR {
					maxR = it.DiscountedSOLReturn
				}
				pc := procAttr.credits[it.EpisodeID].processCredit
				if pc < minP {
					minP = pc
				}
				if pc > maxP {
					maxP = pc
				}
				if it.Verdict == "GAIN" {
					hasGain = true
				}
			}
			if maxR-minR > 1e-9 || maxP-minP > 1e-9 {
				keepGrp[gk] = true
				continue
			}
			if opts.RescueResidualHints && !hasGain {
				if diag, herr := SynthesizeResidualDiagnosis(items, vc); herr == nil {
					emittedForGrp := 0
					for _, rep := range items {
						if rep.MaskSample || strings.EqualFold(rep.Verdict, "CONTROL_ONLY") || strings.HasSuffix(rep.EpisodeID, ":root") {
							continue
						}
						clean := rep
						hinted := rep
						hinted.EpisodeID = rep.EpisodeID + hintedSuffix
						hintMetaByID[clean.EpisodeID] = hintMeta{groupKey: gk + "|clean", variant: "clean"}
						diagCopy := diag
						hintMetaByID[hinted.EpisodeID] = hintMeta{groupKey: gk + "|hinted", variant: "hinted", lossMasked: true, hint: &diagCopy}
						rescued = append(rescued, clean, hinted)
						emittedForGrp += 2
					}
					if emittedForGrp > 0 {
						rescuedGrp[gk] = true
						rescuedGroups++
					}
				}
			}
		}
		if len(keepGrp) > 0 || len(rescued) > 0 {
			var filtered []Trajectory
			for _, t := range working {
				gk := groupKeyFor(t)
				if keepGrp[gk] || (len(keepGrp) == 0 && !rescuedGrp[gk]) {
					filtered = append(filtered, t)
				} else if !rescuedGrp[gk] {
					zeroVarDropped++
				}
			}
			working = append(filtered, rescued...)
		}
	}

	// Build contrastive hint & pitfall lookup for Arm D rewrite enrichment.
	contrastiveByBN := map[string]string{}
	pitfallByBN := map[string]string{}
	chainCounts := map[string]int{}
	for _, t := range working {
		chainCounts[t.ChainID]++
	}
	if opts.Arm == ArmRewritten {
		// A row that is missing here is a hint that the dataset silently lacks.
		pairs, err := db.QuerySlowFastPairs(ctx, opts.CampaignID, "", "", math.MaxInt)
		if err != nil {
			return DatasetManifest{}, fmt.Errorf("read contrastive pairs: %w", err)
		}
		for _, p := range pairs {
			if _, ok := contrastiveByBN[p.BottleneckTag]; !ok {
				contrastiveByBN[p.BottleneckTag] = fmt.Sprintf("slow->fast (%s): %+.1f%% / SOL %+.3f", p.BottleneckTag, p.SpeedupPct, p.SOLDelta)
			}
		}
		edges, err := db.QueryExperienceEdges(ctx, opts.CampaignID, "", "fail", math.MaxInt)
		if err != nil {
			return DatasetManifest{}, fmt.Errorf("read pitfalls: %w", err)
		}
		for _, e := range edges {
			if _, ok := pitfallByBN[e.BottleneckTag]; !ok && e.FailClass != "" {
				pitfallByBN[e.BottleneckTag] = fmt.Sprintf("avoid %s via %s", e.FailClass, e.Strategy)
			}
		}
	}

	// Emit deterministic JSONL.
	sort.Slice(working, func(i, j int) bool {
		if working[i].ChainID != working[j].ChainID {
			return working[i].ChainID < working[j].ChainID
		}
		if working[i].TurnIndex != working[j].TurnIndex {
			return working[i].TurnIndex < working[j].TurnIndex
		}
		return working[i].EpisodeID < working[j].EpisodeID
	})

	var sb strings.Builder
	antiHackCnt := 0
	posCnt := 0
	var redactErr error
	redact := func(s string) string {
		clean, err := redactText(s, vc)
		redactErr = cmp.Or(redactErr, err)
		return clean
	}
	for _, t := range working {
		if t.IsAntiHackNegative {
			antiHackCnt++
		}
		if t.Verdict == "GAIN" {
			posCnt++
		}
		rec := DataSampleV2{
			Schema:              SampleSchemaV2,
			Arm:                 opts.Arm,
			DatasetID:           opts.DatasetID,
			EpisodeID:           t.EpisodeID,
			CampaignID:          t.CampaignID,
			ChainID:             t.ChainID,
			TurnIndex:           t.TurnIndex,
			ParentID:            t.ParentID,
			GroupKey:            groupKeyFor(t),
			Family:              t.Family,
			BottleneckTag:       t.BottleneckTag,
			ArchTag:             t.ArchTag,
			OracleVersion:       t.OracleVersion,
			Verdict:             t.Verdict,
			OriginalVerdict:     t.OriginalVerdict,
			Regraded:            t.Regraded,
			SOLScore:            t.SOLScore,
			SOLDelta:            t.SOLDelta,
			SpeedupPct:          t.SpeedupPct,
			DiscountedSOLReturn: t.DiscountedSOLReturn,
			CompileRecovered:    t.CompileRecovered,
			IsAntiHackNegative:  t.IsAntiHackNegative,
			MaskSample:          t.MaskSample,
			MaskReason:          redact(t.MaskReason),
			DifficultyBucket:    t.DifficultyBucket,
			FailClass:           t.FailClass,
			Cases:               t.Cases,
			BeforeSlice:         redact(t.BeforeSlice),
			AfterSlice:          redact(t.AfterSlice),
			DiffHunk:            redact(t.DiffHunk),
			TraceExcerpt:        redact(t.TraceExcerpt),
			Summary:             redact(t.Summary),
			ChainTurnCount:      chainCounts[t.ChainID],
		}
		if opts.Arm == ArmRewritten {
			rec.ContrastiveHint = redact(contrastiveByBN[t.BottleneckTag])
			rec.PitfallNote = redact(pitfallByBN[t.BottleneckTag])
		}
		if hm, ok := hintMetaByID[t.EpisodeID]; ok {
			rec.GroupKey = hm.groupKey
			rec.HintVariant = hm.variant
			rec.HintLossMasked = hm.lossMasked
			rec.TeacherHint = hm.hint
		}
		if pc, ok := procAttr.credits[strings.TrimSuffix(t.EpisodeID, hintedSuffix)]; ok {
			rec.StateProgress = pc.gatedStateProgress
			rec.ChecklistGain = pc.checklistGain
			rec.ProcessCredit = pc.processCredit
			rec.SemanticRegression = pc.semanticRegression
		}
		if redactErr != nil {
			return DatasetManifest{}, redactErr
		}
		line, jerr := json.Marshal(rec)
		if jerr != nil {
			return DatasetManifest{}, jerr
		}
		sb.Write(line)
		sb.WriteByte('\n')
	}

	rawJSONL := []byte(sb.String())
	if err := proc.WriteFileDurable(opts.OutPath, rawJSONL, 0o644); err != nil {
		return DatasetManifest{}, err
	}
	now := nowUTC()
	manifest := DatasetManifest{
		DatasetID:       opts.DatasetID,
		Arm:             opts.Arm,
		OracleVersion:   oracleVer,
		ParentDatasetID: opts.ParentDatasetID,
		OutPath:         opts.OutPath,
		SHA256:          sha256HexBytes(rawJSONL),
		TotalInput:      totalInput,
		ExportedCount:   len(working),
		DedupDropped:    dedupDropped,
		ZeroVarDropped:  zeroVarDropped,
		RegradeFlipped:  regradeFlipped,
		AntiHackCount:   antiHackCnt,
		Stats: map[string]any{
			"positive_count":          posCnt,
			"negative_count":          len(working) - posCnt,
			"masked_dropped":          maskedDropped,
			"residual_groups_rescued": rescuedGroups,
			"residual_pairs_emitted":  len(hintMetaByID),
		},
		CreatedAt: now,
	}

	statsJSON, _ := json.Marshal(manifest.Stats)
	if err := db.WithTx(ctx, func(conn *sql.Conn) error {
		_, err := conn.ExecContext(ctx, `
			INSERT INTO datarsi_dataset_manifests (
				dataset_id, arm, oracle_version, parent_dataset_id, out_path, sha256,
				total_input, exported_count, dedup_dropped, zero_var_dropped,
				regrade_flipped, anti_hack_count, stats_json, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(dataset_id) DO UPDATE SET
				arm = excluded.arm,
				oracle_version = excluded.oracle_version,
				parent_dataset_id = excluded.parent_dataset_id,
				out_path = excluded.out_path,
				sha256 = excluded.sha256,
				total_input = excluded.total_input,
				exported_count = excluded.exported_count,
				dedup_dropped = excluded.dedup_dropped,
				zero_var_dropped = excluded.zero_var_dropped,
				regrade_flipped = excluded.regrade_flipped,
				anti_hack_count = excluded.anti_hack_count,
				stats_json = excluded.stats_json,
				created_at = excluded.created_at`,
			manifest.DatasetID, manifest.Arm, manifest.OracleVersion, manifest.ParentDatasetID,
			manifest.OutPath, manifest.SHA256, manifest.TotalInput, manifest.ExportedCount,
			manifest.DedupDropped, manifest.ZeroVarDropped, manifest.RegradeFlipped,
			manifest.AntiHackCount, string(statsJSON), manifest.CreatedAt,
		)
		return err
	}); err != nil {
		return DatasetManifest{}, err
	}

	return manifest, proc.WriteJSONDurable(opts.OutPath+".manifest.json", manifest, 0o644)
}

// RegradeRebuildConfig triggers non-destructive oracle regrading and chained A/B/C/D dataset rebuild.
type RegradeRebuildConfig struct {
	CampaignID          string
	OracleVersion       string
	OutDir              string
	RegradeArtifactPath string
	MaxPerTemplateHash  int
	DiscountGamma       float64
	SOLFloorFactor      float64
	RescueResidualHints bool
}

// RegradeRebuildReport summarizes flipped verdicts and all 4 lineage-chained dataset manifests.
type RegradeRebuildReport struct {
	OracleVersion      string            `json:"oracle_version"`
	TotalTrajectories  int               `json:"total_trajectories"`
	FlippedCount       int               `json:"flipped_count"`
	GainToInvalidFlips int               `json:"gain_to_invalid_flips"`
	Flips              map[string]string `json:"flips,omitempty"`
	Manifests          []DatasetManifest `json:"manifests"`
}

// RegradeAndRebuild runs Regrade and exports the chained A/B/C/D arms.
func RegradeAndRebuild(ctx context.Context, db *store.DB, cfg RegradeRebuildConfig) (RegradeRebuildReport, error) {
	if cfg.OutDir == "" {
		return RegradeRebuildReport{}, fmt.Errorf("OutDir is required")
	}
	rep, err := Regrade(ctx, db, cfg)
	if err != nil {
		return RegradeRebuildReport{}, err
	}
	rep.Manifests, err = ExportArms(ctx, db, cfg, rep.OracleVersion)
	if err != nil {
		return RegradeRebuildReport{}, err
	}
	return rep, nil
}

// Regrade applies tightened oracle verdicts in datarsi_trajectories, keeping the raw labels beside them, updates
// the discounted SOL returns, and withdraws the shared experience that rested on an overturned gain.
func Regrade(ctx context.Context, db *store.DB, cfg RegradeRebuildConfig) (RegradeRebuildReport, error) {
	if db == nil {
		return RegradeRebuildReport{}, fmt.Errorf("datarsi.Regrade: db is nil")
	}
	if cfg.DiscountGamma <= 0 || cfg.DiscountGamma > 1.0 {
		cfg.DiscountGamma = defaultDiscountGamma
	}
	if cfg.SOLFloorFactor <= 0 || cfg.SOLFloorFactor >= 1.0 {
		cfg.SOLFloorFactor = defaultSOLFloorFactor
	}
	overrides, artVer, err := loadRegradeOverrides(cfg.RegradeArtifactPath)
	if err != nil {
		return RegradeRebuildReport{}, err
	}
	oracleVer := firstNonEmpty(cfg.OracleVersion, artVer, memory.CurrentOracleVersion)

	trajs, err := ListTrajectories(ctx, db, cfg.CampaignID)
	if err != nil {
		return RegradeRebuildReport{}, err
	}
	rep := RegradeRebuildReport{
		OracleVersion:     oracleVer,
		TotalTrajectories: len(trajs),
		Flips:             map[string]string{},
	}

	// Update rows non-destructively if the artifact has overrides.
	if len(overrides) > 0 {
		var changed []int
		for i := range trajs {
			nv, ok := overrides[trajs[i].EpisodeID]
			if !ok || nv == "" {
				continue
			}
			oldV := trajs[i].Verdict
			if !strings.EqualFold(oldV, nv) {
				rep.FlippedCount++
				rep.Flips[trajs[i].EpisodeID] = fmt.Sprintf("%s -> %s", oldV, nv)
				if oldV == "GAIN" && verify.IsDisqualified(nv, "") {
					rep.GainToInvalidFlips++
				}
			}
			trajs[i].regrade(nv, oracleVer, cfg.SOLFloorFactor)
			changed = append(changed, i)
		}
		now := nowUTC()
		if err := db.WithTx(ctx, func(conn *sql.Conn) error {
			for _, i := range changed {
				t := trajs[i]
				rawJSON, merr := json.Marshal(t.rawLabels(cfg.SOLFloorFactor))
				if merr != nil {
					return merr
				}
				if _, uerr := conn.ExecContext(ctx, `
					UPDATE datarsi_trajectories
					SET verdict = ?, regraded = 1, oracle_version = ?, sol_score = ?, sol_delta = ?,
					    is_anti_hack_negative = ?, mask_sample = ?, mask_reason = ?,
					    difficulty_bucket = ?, fail_class = ?,
					    raw_json = CASE WHEN raw_json = '' THEN ? ELSE raw_json END
					WHERE episode_id = ?`,
					t.Verdict, t.OracleVersion, t.SOLScore, t.SOLDelta,
					boolToInt(t.IsAntiHackNegative), boolToInt(t.MaskSample), t.MaskReason,
					t.DifficultyBucket, t.FailClass, string(rawJSON), t.EpisodeID,
				); uerr != nil {
					return uerr
				}
			}
			if rerr := rebuildReturnsTx(ctx, conn, cfg.CampaignID, cfg.DiscountGamma); rerr != nil {
				return rerr
			}
			_, rerr := rebuildFailureClustersTx(ctx, conn, cfg.CampaignID, now)
			return rerr
		}); err != nil {
			return RegradeRebuildReport{}, err
		}
		if err := withdrawOverturned(ctx, db, trajs); err != nil {
			return RegradeRebuildReport{}, err
		}
	}

	return rep, nil
}

// ExportArms writes the chained arms A_raw -> B_regraded -> C_resampled -> D_rewritten to cfg.OutDir.
func ExportArms(ctx context.Context, db *store.DB, cfg RegradeRebuildConfig, oracleVer string) ([]DatasetManifest, error) {
	if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
		return nil, err
	}
	vc, err := verify.NewClient("")
	if err != nil {
		return nil, fmt.Errorf("redact the datasets: %w", err)
	}
	defer vc.Close()
	var manifests []DatasetManifest
	// byte-cut: an RFC 3339 time is ASCII
	stamp := strings.ReplaceAll(nowUTC()[:19], ":", "")
	arms := []struct {
		arm  string
		file string
	}{
		{ArmRaw, "A_raw.jsonl"},
		{ArmRegraded, "B_regraded.jsonl"},
		{ArmResampled, "C_resampled.jsonl"},
		{ArmRewritten, "D_rewritten.jsonl"},
	}
	parentID := ""
	for _, a := range arms {
		dsID := fmt.Sprintf("%s-%s-%s", firstNonEmpty(cfg.CampaignID, "all"), a.arm, stamp)
		m, eerr := exportArm(ctx, db, ExportArmOptions{
			CampaignID:          cfg.CampaignID,
			Arm:                 a.arm,
			DatasetID:           dsID,
			ParentDatasetID:     parentID,
			OracleVersion:       oracleVer,
			OutPath:             filepath.Join(cfg.OutDir, a.file),
			MaxPerTemplateHash:  cfg.MaxPerTemplateHash,
			DiscountGamma:       cfg.DiscountGamma,
			SOLFloorFactor:      cfg.SOLFloorFactor,
			RescueResidualHints: cfg.RescueResidualHints,
		}, vc)
		if eerr != nil {
			return nil, eerr
		}
		manifests = append(manifests, m)
		parentID = m.DatasetID
	}
	return manifests, nil
}
