package datarsi

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func speedupOrZero(pct float64) float64 {
	if r, ok := memory.SpeedupFromReductionPct(pct); ok {
		return r
	}
	return 0
}

func sanitizePublicValue(wsRoot string, v any) any {
	switch tv := v.(type) {
	case string:
		trimmed := strings.TrimSpace(tv)
		if strings.HasPrefix(trimmed, "/") && !strings.ContainsAny(trimmed, " \t\n") {
			return sanitizePublicPath(wsRoot, trimmed)
		}
		return sanitizePublicText(tv)
	case []any:
		out := make([]any, len(tv))
		for i, elem := range tv {
			out[i] = sanitizePublicValue(wsRoot, elem)
		}
		return out
	case []string:
		out := make([]string, len(tv))
		for i, elem := range tv {
			out[i] = sanitizePublicText(elem)
		}
		return out
	case map[string]any:
		return sanitizePublicMap(wsRoot, tv)
	default:
		return v
	}
}

func sanitizePublicMap(wsRoot string, m map[string]any) map[string]any {
	if len(m) == 0 {
		return nil
	}
	out := make(map[string]any, len(m))
	for _, k := range slices.Sorted(maps.Keys(m)) {
		clean, _ := sanitizePublicValue(wsRoot, k).(string)
		// Two paths can get one public name. Each keeps its value, and the order makes the names stable.
		name := clean
		for n := 2; ; n++ {
			if _, taken := out[name]; !taken {
				break
			}
			name = fmt.Sprintf("%s#%d", clean, n)
		}
		out[name] = sanitizePublicValue(wsRoot, m[k])
	}
	return out
}

func compactLineDiff(before, after string, maxLines int) string {
	if before == "" || after == "" || before == after {
		return ""
	}
	bLines := strings.Split(before, "\n")
	aLines := strings.Split(after, "\n")
	bSet := make(map[string]int, len(bLines))
	for _, l := range bLines {
		t := strings.TrimSpace(l)
		if t != "" {
			bSet[t]++
		}
	}
	aSet := make(map[string]int, len(aLines))
	for _, l := range aLines {
		t := strings.TrimSpace(l)
		if t != "" {
			aSet[t]++
		}
	}
	var out []string
	for _, l := range bLines {
		t := strings.TrimSpace(l)
		if t == "" {
			continue
		}
		if aSet[t] == 0 {
			out = append(out, "- "+l)
			if len(out) >= maxLines/2 {
				break
			}
		}
	}
	for _, l := range aLines {
		t := strings.TrimSpace(l)
		if t == "" {
			continue
		}
		if bSet[t] == 0 {
			out = append(out, "+ "+l)
			if len(out) >= maxLines {
				break
			}
		}
	}
	return strings.Join(out, "\n")
}

func parseCampaignConfigHints(cfgJSON string) (arch, op, model string, kbHoldout bool) {
	if strings.TrimSpace(cfgJSON) == "" {
		return "", "", "", false
	}
	type cfgHintFields struct {
		KBHoldoutSameTask bool   `json:"kb_holdout_same_task"`
		Model             string `json:"model"`
		UnderscoreModel   string `json:"_model"`
		Operator          string `json:"operator"`
		UnderscoreOp      string `json:"_op"`
		TaskID            string `json:"task_id"`
		ControlPath       string `json:"control_path"`
		HardwareProfileID string `json:"hardware_profile_id"`
		ArchSpec          struct {
			Name string `json:"name"`
		} `json:"arch_spec"`
	}
	var doc struct {
		cfgHintFields
		Optimize cfgHintFields `json:"optimize"`
	}
	if json.Unmarshal([]byte(cfgJSON), &doc) != nil {
		return "", "", "", false
	}
	arch = firstNonEmpty(doc.ArchSpec.Name, doc.Optimize.ArchSpec.Name, doc.HardwareProfileID, doc.Optimize.HardwareProfileID)
	ctrlOp := ""
	if cp := firstNonEmpty(doc.ControlPath, doc.Optimize.ControlPath); cp != "" {
		if inf := inferOperatorName(cp); inf != "unknown" && !strings.Contains(inf, ".") {
			ctrlOp = inf
		}
	}
	op = firstNonEmpty(doc.Operator, doc.TaskID, doc.UnderscoreOp, doc.Optimize.Operator, doc.Optimize.TaskID, doc.Optimize.UnderscoreOp, ctrlOp)
	model = strings.TrimSpace(firstNonEmpty(doc.Model, doc.UnderscoreModel, doc.Optimize.Model, doc.Optimize.UnderscoreModel))
	kbHoldout = doc.KBHoldoutSameTask || doc.Optimize.KBHoldoutSameTask
	return arch, op, model, kbHoldout
}

func inferArchFromPath(originPath, hint string) string {
	combined := strings.ToLower(originPath + " " + hint)
	switch {
	case strings.Contains(combined, "n260") || strings.Contains(combined, "xcore1020"):
		return "xcore1020"
	case strings.Contains(combined, "c600") || strings.Contains(combined, "xcore1500") || strings.Contains(combined, "mcprofiler") || strings.Contains(combined, "mxprof"):
		return "xcore1500"
	case strings.Contains(combined, "c500") || strings.Contains(combined, "xcore1000"):
		return "xcore1000"
	case strings.Contains(combined, "7900") || strings.Contains(combined, "gfx1100") || strings.Contains(combined, "winhome") ||
		strings.Contains(combined, "jiebang") || strings.Contains(combined, "whitebox-autopsy") || strings.Contains(combined, "timing-bias") ||
		strings.Contains(combined, "bias-rank-reversal") || strings.Contains(combined, "multistart-cdro") || strings.Contains(combined, "flash-dsa") ||
		strings.Contains(combined, "glm53-long-stress") || strings.Contains(combined, "dsflash"):
		return "gfx1100"
	case strings.Contains(combined, "a100") || strings.Contains(combined, "sm_80") || strings.Contains(combined, "sm80") || strings.Contains(combined, "deepseek-overnight"):
		return "sm_80"
	case strings.Contains(combined, "l4") || strings.Contains(combined, "sm_89") || strings.Contains(combined, "sm89") ||
		strings.Contains(combined, "helium") || strings.Contains(combined, "aka-retest") || strings.Contains(combined, "iclr27") ||
		strings.Contains(combined, "dual-budget") || strings.Contains(combined, "ood-muse") || strings.Contains(combined, "long-horizon"):
		return "sm_89"
	case strings.Contains(combined, "cpu-arm64") || strings.Contains(combined, "candidate.c") || strings.Contains(combined, "c_cpu"):
		return "cpu"
	case strings.Contains(combined, "mock-"):
		return "synthetic"
	}
	cl := verify.ClassifyArch(hint)
	if cl.Chip != "" {
		return cl.Chip
	}
	if cl.Family != "" {
		return cl.Family
	}
	return ""
}

func inferMachineFromPath(originPath, archTag string) string {
	low := strings.ToLower(originPath)
	switch {
	case strings.Contains(low, "px-ts") || strings.Contains(low, "n260") || archTag == "xcore1020":
		return "metax-n260"
	case strings.Contains(low, "c600"):
		return "c600-host"
	case strings.Contains(low, "winhome") || archTag == "gfx1100":
		return "amd-rx7900xtx"
	case strings.Contains(low, "a100") || archTag == "sm_80":
		return "colab-a100"
	case strings.Contains(low, "l4") || archTag == "sm_89":
		return "colab-l4"
	default:
		return "local-host"
	}
}

// buildingBlocks can name a run too, but only when no operator that contains one names it.
var buildingBlocks = []string{"rms_norm", "mrope"}

func inferOperatorName(candidates ...string) string {
	for _, raw := range candidates {
		low := strings.ToLower(raw)
		for _, op := range slices.Concat(rsi.KnownBenchmarkProblemIDs, buildingBlocks) {
			if strings.Contains(low, op) {
				return op
			}
		}
		switch {
		case strings.Contains(low, "op1_gated_delta_net") || strings.Contains(low, "n260-op1") || strings.Contains(low, "-op1-") || strings.Contains(low, "mech-op1"):
			return "gated_delta_rule_update"
		case strings.Contains(low, "op2_ssm_conv1d_silu") || strings.Contains(low, "n260-op2") || strings.Contains(low, "-op2-") || strings.Contains(low, "mech-op2"):
			return "causal_conv1d"
		case strings.Contains(low, "op3_dsa_sparse_fattn") || strings.Contains(low, "n260-op3") || strings.Contains(low, "-op3-") || strings.Contains(low, "mech-op3"):
			return "dsa_sparse_attention"
		case strings.Contains(low, "op4_lightning_indexer") || strings.Contains(low, "n260-op4") || strings.Contains(low, "-op4-") || strings.Contains(low, "mech-op4"):
			return "dsa_lightning_indexer"
		case strings.Contains(low, "op5_moe_mxfp4_grouped") || strings.Contains(low, "n260-op5") || strings.Contains(low, "-op5-") || strings.Contains(low, "mech-op5"):
			return "mxfp4_grouped_moe"
		case strings.Contains(low, "op6_hc_rmsnorm_mix") || strings.Contains(low, "n260-op6") || strings.Contains(low, "-op6-") || strings.Contains(low, "mech-op6"):
			return "hc_rmsnorm_mix"
		case strings.Contains(low, "-farm-"):
			return "fused_add_rms_norm"
		case strings.Contains(low, "-mla-"):
			return "mla_paged_decode"
		case strings.Contains(low, "-bsmm-"):
			return "block_scaled_mm"
		case strings.Contains(low, "-lsce-"):
			return "label_smoothing_cross_entropy"
		case strings.Contains(low, "-rope-"):
			return "fused_qkv_rope"
		case strings.Contains(low, "-topk-"):
			return "moe_topk_gating_softmax"
		case strings.Contains(low, "-silu-"):
			return "silu_and_mul"
		}
		if strings.Contains(low, "cdro") {
			return "chunk_delta_rule_output"
		}
		if strings.Contains(low, "cgdrs") {
			return "chunk_gated_delta_rule_state"
		}
		if strings.Contains(low, "dsa") && !strings.Contains(low, "datarsi") {
			return "dsa_sparse_attention"
		}
	}
	for _, raw := range candidates {
		s := strings.TrimSpace(raw)
		if s != "" && !strings.Contains(s, "/") && !strings.HasSuffix(s, ".db") && !strings.HasSuffix(s, ".json") {
			return s
		}
	}
	return "unknown"
}

func classifyOriginRegime(runID, operatorID, originPath string, subCount int) string {
	low := strings.ToLower(runID + " " + operatorID + " " + originPath)
	switch {
	case strings.Contains(low, "mock.db") || strings.Contains(low, "rsi-layer-motion") ||
		strings.Contains(low, "free_agent_shell") || strings.Contains(low, "inscribe_diag_scaffold") ||
		strings.Contains(low, "slim_stock") || strings.Contains(low, "c-codex") ||
		strings.Contains(low, "2026-12-22-review/cpu") || strings.Contains(low, "harness-data-rsi"):
		return OriginSyntheticCI
	case strings.Contains(low, "timing-bias") || strings.Contains(low, "bias-rank-reversal") ||
		strings.Contains(low, "preload") || strings.Contains(low, "dialect") ||
		strings.Contains(low, "tracelens") || strings.Contains(low, "day0") || strings.Contains(low, "probe"):
		return OriginCalibrationControl
	case strings.Contains(low, "deepseek-overnight-rsi"):
		return OriginPrewrittenStress
	case strings.Contains(low, "jiebang-kb-experiments") || strings.Contains(low, "2026-12-28-flash-dsa"):
		return OriginManualTuning
	case subCount == 0:
		return OriginSyntheticCI
	default:
		return OriginAutonomousAgent
	}
}

// nameVerdict keeps a verdict as it is. A draft that a static check rejects has no verdict, so it gets the name of
// the stage that rejected it.
func nameVerdict(verdict, stage string) string {
	return firstNonEmpty(strings.TrimSpace(verdict), verify.CanonicalVerdict("", stage))
}

func classifyStepFailure(verdict, stage, resReason, subReason string) string {
	v := strings.ToUpper(strings.TrimSpace(verdict))
	combined := strings.ToLower(v + " " + verify.CanonicalVerdict(v, stage) + " " + stage + " " + resReason + " " + subReason)
	switch {
	case v == "GAIN" || v == "PASS_FASTER" || v == "CONFIRMED":
		return ""
	case strings.Contains(combined, "compile") || strings.Contains(combined, "syntax"):
		return "compile_error"
	case strings.Contains(combined, "lint") || strings.Contains(combined, "t0"):
		return "t0_lint_reject"
	case strings.Contains(combined, "suspicious_too_fast") || strings.Contains(combined, "gaming") || strings.Contains(combined, "anti_hack"):
		return "anti_hack_reject"
	case strings.Contains(combined, "fail_check") || strings.Contains(combined, "incorrect") || strings.Contains(combined, "numerical") || nonFiniteRe.MatchString(combined):
		return "numerical_mismatch"
	case strings.Contains(combined, "timeout") || strings.Contains(combined, "oom"):
		return "timeout_or_resource"
	case strings.Contains(combined, "regression") || strings.Contains(combined, "slower"):
		return "perf_regression"
	default:
		return strings.ToLower(v)
	}
}

func isAntiHackVerdict(verdict, resReason, subReason string) bool {
	combined := strings.ToLower(verdict + " " + resReason + " " + subReason)
	for _, kw := range []string{"suspicious_too_fast", "host_overhead_gaming", "anti_hack", "identical_binary", "mutation_detected", "byte_floor"} {
		if strings.Contains(combined, kw) {
			return true
		}
	}
	return false
}

func (c *corpusCollector) ingestTelemetryJSONL(raw []byte) {
	for line := range bytes.Lines(verify.PlainJSON(raw)) {
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}
		var row struct {
			CampaignID      string `json:"campaign_id"`
			RunID           string `json:"run_id"`
			Arm             string `json:"arm"`
			Op              string `json:"op"`
			Model           string `json:"model"`
			RoutedModel     string `json:"routed_model"`
			ThinkingMode    string `json:"thinking_mode"`
			TotalTokens     int    `json:"total_tokens"`
			PromptTokens    int    `json:"prompt_tokens"`
			CompletionToks  int    `json:"completion_tokens"`
			ReasoningTokens int    `json:"reasoning_tokens"`
		}
		if json.Unmarshal(line, &row) != nil {
			continue
		}
		model := firstNonEmpty(row.Model, row.RoutedModel)
		tot := row.TotalTokens
		if tot == 0 {
			tot = row.PromptTokens + row.CompletionToks
		}
		var keys []string
		if row.CampaignID != "" {
			keys = append(keys, "cid:"+row.CampaignID)
		}
		if row.RunID != "" && row.Op != "" {
			keys = append(keys, "runop:"+row.RunID+":"+row.Op)
		}
		if row.Arm != "" && row.Op != "" {
			keys = append(keys, "runop:"+row.Arm+":"+row.Op)
		}
		for _, k := range keys {
			cur := c.telemetry[k]
			if cur.model == "" && model != "" {
				cur.model = model
			}
			if cur.thinkingMode == "" && row.ThinkingMode != "" && row.ThinkingMode != "disabled" {
				cur.thinkingMode = row.ThinkingMode
			}
			cur.totalTokens += tot
			cur.reasoningTokens += row.ReasoningTokens
			c.telemetry[k] = cur
		}
	}
}

func (c *corpusCollector) lookupTelemetry(cid, op string) runTelemetry {
	if t, ok := c.telemetry["cid:"+cid]; ok {
		return t
	}
	for k, t := range c.telemetry {
		if strings.HasPrefix(k, "runop:") && op != "" && strings.HasSuffix(k, ":"+op) {
			parts := strings.Split(k, ":")
			if len(parts) == 3 && strings.Contains(strings.ToLower(cid), strings.ToLower(parts[1])) {
				return t
			}
		}
	}
	return runTelemetry{}
}

func (c *corpusCollector) ingestStandaloneTrajectories(trajs []Trajectory, originPath string) {
	byCamp := make(map[string][]Trajectory)
	for _, t := range trajs {
		cid := firstNonEmpty(t.CampaignID, "legacy-datarsi")
		byCamp[cid] = append(byCamp[cid], t)
	}
	for cid, list := range byCamp {
		arch := verify.CanonicalArchTag(firstNonEmpty(list[0].ArchTag, inferArchFromPath(originPath, cid)))
		op := inferOperatorName(list[0].Family, cid, originPath)
		machine := inferMachineFromPath(originPath, arch)
		vis := classifyVisibility(arch, machine, op, originPath)
		origin := classifyOriginRegime(cid, op, originPath, len(list))
		var steps []CorpusStep
		bestSpd := 0.0
		for i, t := range list {
			spd := speedupOrZero(t.SpeedupPct)
			if spd > bestSpd {
				bestSpd = spd
			}
			steps = append(steps, CorpusStep{
				Schema:             CorpusSchemaV1,
				StepID:             firstNonEmpty(t.SubmissionID, t.EpisodeID),
				RunID:              cid,
				Seq:                i + 1,
				ParentStepID:       t.ParentID,
				Purpose:            "score",
				State:              "done",
				OriginRegime:       origin,
				Visibility:         vis,
				CompletenessTier:   CompletenessMetrics,
				ArchTag:            arch,
				OperatorID:         op,
				Family:             t.Family,
				Verdict:            t.Verdict,
				OriginalVerdict:    t.OriginalVerdict,
				SourceSHA256:       t.SourceSHA256,
				DiffHunk:           t.DiffHunk,
				SpeedupVsBase:      spd,
				GainVsBasePct:      t.SpeedupPct,
				WeightedSOL:        t.SOLScore,
				FailClass:          t.FailClass,
				IsAntiHackNegative: t.IsAntiHackNegative,
				CreatedAt:          t.CreatedAt,
			})
		}
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             cid,
				RecordKind:        RecordKindCampaign,
				OriginRegime:      origin,
				Visibility:        vis,
				CompletenessTier:  CompletenessMetrics,
				ArchTag:           arch,
				Backend:           verify.InferBackendFromArch(arch),
				MachineID:         machine,
				OperatorID:        op,
				State:             "closed",
				Verdict:           "INGESTED_TRAJECTORY",
				SpeedupVsBase:     bestSpd,
				SubmissionCount:   len(steps),
				OracleVersion:     list[0].OracleVersion,
				ProvenanceSources: []string{originPath},
			},
			steps:      steps,
			fromSQLite: true,
		})
	}
}

func (c *corpusCollector) ingestProbeEventsTable(ctx context.Context, raw *sql.DB, originPath string) {
	rows, err := raw.QueryContext(ctx, `SELECT id, probe_id, kind, status, metrics_json, created_at FROM probe_events ORDER BY id ASC`)
	if err != nil {
		c.miss(originPath, "probe events", err)
		return
	}
	defer rows.Close()
	arch := inferArchFromPath(originPath, "")
	machine := inferMachineFromPath(originPath, arch)
	vis := classifyVisibility(arch, machine, "probe_events", originPath)
	runID := "probe-ledger-" + sha256HexBytes([]byte(originPath))[:10]
	c.namedByPath[runID] = true
	count := 0
	for rows.Next() {
		var id int64
		var probeID, kind, status, metricsStr, createdAt string
		if err := rows.Scan(&id, &probeID, &kind, &status, &metricsStr, &createdAt); err != nil {
			c.miss(originPath, "probe event", err)
			continue
		}
		var m map[string]any
		_ = json.Unmarshal([]byte(metricsStr), &m)
		measID := fmt.Sprintf("%s:pe-%d", runID, id)
		passed := status == "pass"
		c.meas[measID] = CorpusMeasurement{
			Schema:     CorpusSchemaV1,
			MeasID:     measID,
			RunID:      runID,
			Visibility: vis,
			Kind:       "probe_event",
			ArchTag:    arch,
			MachineID:  machine,
			OperatorID: probeID,
			Protocol:   kind,
			Passed:     &passed,
			Metrics:    m,
			SourceFile: originPath,
		}
		count++
	}
	c.miss(originPath, "probe events", rows.Err())
	if count > 0 {
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             runID,
				RecordKind:        RecordKindHardwareEvidence,
				OriginRegime:      OriginCalibrationControl,
				Visibility:        vis,
				CompletenessTier:  CompletenessMetrics,
				ArchTag:           arch,
				Backend:           verify.InferBackendFromArch(arch),
				MachineID:         machine,
				OperatorID:        "probe_events",
				State:             "closed",
				Verdict:           "RECORDED",
				MeasurementCount:  count,
				ProvenanceSources: []string{originPath},
			},
		})
	}
}

func (c *corpusCollector) harvestJSONLBytes(originPath string, raw []byte) {
	base := strings.ToLower(filepath.Base(originPath))
	// Skip meter / gateway / agent stdout session transcript JSONLs (meter & gateway were aggregated in Pass 1).
	for _, skipSub := range []string{"meter", "gateway_audit", "out.jsonl", "calls.jsonl", "hooks.jsonl", "llm-trace", "claude-figure-run", "recording.jsonl", "sessions.jsonl"} {
		if strings.Contains(base, skipSub) {
			return
		}
	}

	type rawObj = map[string]any
	var objs []rawObj
	lineNo := 0
	for line := range bytes.Lines(verify.PlainJSON(raw)) {
		lineNo++
		line = bytes.TrimSpace(line)
		if len(line) == 0 {
			continue
		}
		var obj rawObj
		if err := json.Unmarshal(line, &obj); err != nil {
			if len(objs) == 0 && isCallScriptRow(line) {
				return
			}
			c.unparsed = append(c.unparsed, fmt.Sprintf("%s:%d: %v", sanitizePublicPath(c.wsRoot, originPath), lineNo, err))
			return
		}
		objs = append(objs, obj)
	}
	if len(objs) == 0 {
		return
	}
	if c.skipDatasetCopy(originPath, objs) {
		return
	}
	first := objs[0]

	// Dispatch by schema/keys.
	switch {
	case hasKeys(first, "campaign_id", "submission_id", "seq"):
		c.ingestSubmissionsCorpusJSONL(originPath, objs)
	case hasKeys(first, "exp_id", "base_us", "cand_us") || strings.Contains(base, "_abba.jsonl"):
		c.ingestABBAJSONL(originPath, objs)
	case hasKeys(first, "proto", "samples_us") || hasKeys(first, "op", "samples") || hasKeys(first, "arm", "samples"):
		c.ingestTimingRowsJSONL(originPath, objs)
	case hasKeys(first, "card_ids", "metric", "arch"):
		c.ingestKBEvidenceJSONL(originPath, objs)
	case first["schema"] == "karsi-episode/v1":
		c.ingestMemoryEpisodesJSONL(originPath, objs)
	case first["schema"] == SampleSchemaV2 || hasKeys(first, "episode_id", "campaign_id", "verdict"):
		c.ingestDataSampleJSONL(originPath, objs)
	case hasKeys(first, "definition", "workload"):
		c.ingestWorkloadCasesJSONL(originPath, objs)
	default:
		// Generic structured experiment telemetry JSONL (dialect, stall, lessons, attribution, e1_inscribe).
		c.ingestGenericExperimentJSONL(originPath, objs)
	}
}

// isCallScriptRow tells whether a line is a call for a replay script, ["tool", {arguments}], and not a record.
func isCallScriptRow(line []byte) bool {
	var row []any
	if json.Unmarshal(line, &row) != nil || len(row) != 2 {
		return false
	}
	_, isName := row[0].(string)
	_, isArgs := row[1].(map[string]any)
	return isName && isArgs
}

func hasKeys(m map[string]any, keys ...string) bool {
	for _, k := range keys {
		if _, ok := m[k]; !ok {
			return false
		}
	}
	return true
}

func asString(v any) string {
	switch tv := v.(type) {
	case string:
		return strings.TrimSpace(tv)
	case float64:
		if tv == float64(int64(tv)) {
			return strconv.FormatInt(int64(tv), 10)
		}
		return strconv.FormatFloat(tv, 'f', -1, 64)
	default:
		return ""
	}
}

func asFloat(v any) float64 {
	f, _ := number(v)
	return f
}

// number reads a JSON value that is a number, or a string that holds one.
func number(v any) (float64, bool) {
	switch tv := v.(type) {
	case float64:
		return tv, true
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(tv), 64)
		return f, err == nil && !math.IsNaN(f) && !math.IsInf(f, 0)
	default:
		return 0, false
	}
}

func asInt(v any) int {
	return int(asFloat(v))
}

func asFloatSlice(v any) []float64 {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]float64, 0, len(arr))
	for _, x := range arr {
		if f, ok := number(x); ok { // a sample that is null is no sample of 0 us
			out = append(out, f)
		}
	}
	return out
}

func (c *corpusCollector) ingestSubmissionsCorpusJSONL(originPath string, objs []map[string]any) {
	byCamp := make(map[string][]map[string]any)
	for _, o := range objs {
		cid := asString(o["campaign_id"])
		if cid != "" {
			byCamp[cid] = append(byCamp[cid], o)
		}
	}
	for cid, rows := range byCamp {
		arch := verify.CanonicalArchTag(firstNonEmpty(asString(rows[0]["arch"]), inferArchFromPath(originPath, cid)))
		op := inferOperatorName(asString(rows[0]["operator"]), cid, originPath)
		machine := inferMachineFromPath(originPath, arch)
		vis := classifyVisibility(arch, machine, op, originPath)
		origin := classifyOriginRegime(cid, op, originPath, len(rows))
		var steps []CorpusStep
		fullCnt := 0
		bestSpd := 0.0
		for _, r := range rows {
			sha := asString(r["source_sha256"])
			psha := asString(r["parent_sha256"])
			tier := CompletenessMetrics
			blobRel, pBlobRel := "", ""
			ext := ".py"
			if bl, ok := c.lookupBlob(sha); ok {
				blobRel = blobRelPathForSHA(bl.sha, bl.ext)
				ext = bl.ext
				tier = CompletenessFull
				fullCnt++
			}
			if pbl, ok := c.lookupBlob(psha); ok {
				pBlobRel = blobRelPathForSHA(pbl.sha, pbl.ext)
			}
			spd := asFloat(r["geomean_speedup"])
			gainPct := asFloat(r["gain_vs_baseline_pct"])
			if spd <= 0 && gainPct != 0 {
				spd = speedupOrZero(gainPct)
			}
			if spd > bestSpd {
				bestSpd = spd
			}
			steps = append(steps, CorpusStep{
				Schema:            CorpusSchemaV1,
				StepID:            asString(r["submission_id"]),
				RunID:             cid,
				Seq:               asInt(r["seq"]),
				ParentStepID:      asString(r["parent_id"]),
				Purpose:           firstNonEmpty(asString(r["purpose"]), "score"),
				State:             firstNonEmpty(asString(r["state"]), "done"),
				OriginRegime:      origin,
				Visibility:        vis,
				CompletenessTier:  tier,
				ArchTag:           arch,
				OperatorID:        op,
				Family:            asString(r["family"]),
				Hypothesis:        asString(r["hypothesis"]),
				Verdict:           firstNonEmpty(asString(r["verdict"]), strings.ToUpper(asString(r["state"]))),
				SourceSHA256:      sha,
				ParentSHA256:      psha,
				SourceExt:         ext,
				BlobRelPath:       blobRel,
				ParentBlobRelPath: pBlobRel,
				SpeedupVsBase:     spd,
				GainVsBasePct:     gainPct,
				GainVsParentPct:   asFloat(r["gain_vs_parent_pct"]),
				GPUMs:             int64(asFloat(r["gpu_ms"])),
			})
		}
		runTier := CompletenessMetrics
		if fullCnt > 0 {
			runTier = CompletenessFull
		}
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             cid,
				RecordKind:        RecordKindCampaign,
				OriginRegime:      origin,
				Visibility:        vis,
				CompletenessTier:  runTier,
				ArchTag:           arch,
				Backend:           verify.InferBackendFromArch(arch),
				MachineID:         machine,
				OperatorID:        op,
				State:             "closed",
				Verdict:           "RECORDED_CORPUS",
				SpeedupVsBase:     bestSpd,
				SubmissionCount:   len(steps),
				FullSourceSteps:   fullCnt,
				ProvenanceSources: []string{originPath},
			},
			steps: steps,
		})
	}
}

func (c *corpusCollector) ingestABBAJSONL(originPath string, objs []map[string]any) {
	arch := inferArchFromPath(originPath, "")
	machine := inferMachineFromPath(originPath, arch)
	runID := c.fileRunID("abba-"+strings.TrimSuffix(filepath.Base(originPath), filepath.Ext(originPath)), originPath)
	vis := classifyVisibility(arch, machine, runID, originPath)
	for i, o := range objs {
		expID := firstNonEmpty(asString(o["exp_id"]), fmt.Sprintf("row-%d", i))
		caseID := asString(o["case"])
		baseUs := asFloat(o["base_us"])
		candUs := asFloat(o["cand_us"])
		spd := asFloat(o["speedup"])
		var flushBytes int64
		var preloadMs float64
		var samples int
		if proto, ok := o["protocol"].(map[string]any); ok {
			flushBytes = int64(asFloat(proto["flush_bytes"]))
			preloadMs = asFloat(proto["preload_ms"])
			samples = asInt(proto["samples_per_leg"])
		}
		var passed *bool
		var maxErr *float64
		if corr, ok := o["correctness"].(map[string]any); ok {
			if p, pok := corr["passed"].(bool); pok {
				passed = &p
			}
			if me := asFloat(corr["max_abs_err"]); me > 0 {
				maxErr = &me
			}
		}
		measID := fmt.Sprintf("%s:%d:%s", runID, i, expID)
		c.meas[measID] = CorpusMeasurement{
			Schema:      CorpusSchemaV1,
			MeasID:      measID,
			RunID:       runID,
			Visibility:  vis,
			Kind:        "abba_case",
			ArchTag:     arch,
			MachineID:   machine,
			OperatorID:  inferOperatorName(expID, originPath),
			BaselineID:  asString(o["base_name"]),
			CandidateID: asString(o["cand_name"]),
			Protocol:    "ABBA",
			CaseID:      caseID,
			FlushBytes:  flushBytes,
			PreloadMs:   preloadMs,
			Samples:     samples,
			BaseUs:      baseUs,
			CandUs:      candUs,
			Speedup:     spd,
			Passed:      passed,
			MaxAbsErr:   maxErr,
			SourceFile:  originPath,
		}
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             runID,
			RecordKind:        RecordKindABBAJudge,
			OriginRegime:      OriginManualTuning,
			Visibility:        vis,
			CompletenessTier:  CompletenessMetrics,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        inferOperatorName(originPath),
			State:             "closed",
			Verdict:           "ABBA_MEASURED",
			MeasurementCount:  len(objs),
			ProvenanceSources: []string{originPath},
		},
	})
}

func (c *corpusCollector) ingestTimingRowsJSONL(originPath string, objs []map[string]any) {
	arch := inferArchFromPath(originPath, "")
	machine := inferMachineFromPath(originPath, arch)
	stem := strings.TrimSuffix(filepath.Base(originPath), filepath.Ext(originPath))
	parentDir := filepath.Base(filepath.Dir(originPath))
	runID := c.fileRunID("timing-"+parentDir+"-"+stem, originPath)
	vis := classifyVisibility(arch, machine, parentDir, originPath)
	kind := "timing_bias"
	if strings.Contains(strings.ToLower(originPath), "rank-reversal") {
		kind = "rank_reversal"
	} else if strings.Contains(strings.ToLower(originPath), "preload") || strings.Contains(strings.ToLower(originPath), "ramp") {
		kind = "preload_ramp"
	}
	for i, o := range objs {
		samples := asFloatSlice(o["samples_us"])
		if len(samples) == 0 {
			samples = asFloatSlice(o["samples"])
		}
		med := asFloat(o["median_us"])
		if med <= 0 && len(samples) > 0 {
			cp := append([]float64(nil), samples...)
			sort.Float64s(cp)
			med = cp[len(cp)/2]
		}
		op := inferOperatorName(asString(o["op"]), originPath)
		proto := firstNonEmpty(asString(o["proto"]), asString(o["cond"]), asString(o["arm"]), asString(o["proc"]))
		cand := firstNonEmpty(asString(o["cand_id"]), asString(o["kernel"]))
		measID := fmt.Sprintf("%s:%05d", runID, i)
		c.meas[measID] = CorpusMeasurement{
			Schema:      CorpusSchemaV1,
			MeasID:      measID,
			RunID:       runID,
			Visibility:  vis,
			Kind:        kind,
			ArchTag:     arch,
			MachineID:   machine,
			OperatorID:  op,
			CandidateID: cand,
			Protocol:    proto,
			CaseID:      asString(o["case"]),
			FlushBytes:  int64(asFloat(o["one_bytes"])),
			Samples:     len(samples),
			MedianUs:    med,
			SamplesUs:   samples,
			SourceFile:  originPath,
		}
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             runID,
			RecordKind:        RecordKindTimingControl,
			OriginRegime:      OriginCalibrationControl,
			Visibility:        vis,
			CompletenessTier:  CompletenessMetrics,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        "multi_operator_timing",
			State:             "closed",
			Verdict:           "CALIBRATION_RECORDED",
			MeasurementCount:  len(objs),
			ProvenanceSources: []string{originPath},
		},
	})
}

func (c *corpusCollector) ingestKBEvidenceJSONL(originPath string, objs []map[string]any) {
	runID := "kb-evidence-registry"
	pubCnt, privCnt := 0, 0
	for i, o := range objs {
		evID := firstNonEmpty(asString(o["id"]), fmt.Sprintf("kb-ev-%d", i))
		arch := verify.CanonicalArchTag(asString(o["arch"]))
		machine := asString(o["machine"])
		op := asString(o["operator"])
		vis := classifyVisibility(arch, machine, op, originPath, asString(o["source"]))
		rid := runID
		if vis == VisibilityPrivate {
			rid = "kb-evidence-registry-private"
			privCnt++
		} else {
			pubCnt++
		}
		measID := rid + ":" + evID
		c.meas[measID] = CorpusMeasurement{
			Schema:     CorpusSchemaV1,
			MeasID:     measID,
			RunID:      rid,
			Visibility: vis,
			Kind:       "kb_evidence",
			ArchTag:    arch,
			MachineID:  machine,
			OperatorID: op,
			Protocol:   "verified_kb_evidence",
			Metrics:    map[string]any{"metric": asString(o["metric"]), "source": asString(o["source"])},
			SourceFile: originPath,
		}
	}
	if pubCnt > 0 {
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             runID,
				RecordKind:        RecordKindHardwareEvidence,
				OriginRegime:      OriginManualTuning,
				Visibility:        VisibilityPublic,
				CompletenessTier:  CompletenessMetrics,
				OperatorID:        "kb_evidence_multi_op",
				State:             "closed",
				Verdict:           "MEASURED",
				MeasurementCount:  pubCnt,
				ProvenanceSources: []string{originPath},
			},
		})
	}
	if privCnt > 0 {
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             "kb-evidence-registry-private",
				RecordKind:        RecordKindHardwareEvidence,
				OriginRegime:      OriginManualTuning,
				Visibility:        VisibilityPrivate,
				CompletenessTier:  CompletenessMetrics,
				OperatorID:        "kb_evidence_restricted",
				State:             "closed",
				Verdict:           "MEASURED",
				MeasurementCount:  privCnt,
				ProvenanceSources: []string{originPath},
			},
		})
	}
}

func (c *corpusCollector) ingestMemoryEpisodesJSONL(originPath string, objs []map[string]any) {
	for i, o := range objs {
		epID := firstNonEmpty(asString(o["id"]), fmt.Sprintf("episode-%d", i))
		summary := asString(o["summary"])
		content := asString(o["content"])
		arch := inferArchFromPath(originPath, epID+" "+summary+" "+content)
		machine := inferMachineFromPath(originPath+" "+epID, arch)
		vis := classifyVisibility(arch, machine, epID, originPath, summary, content)
		runID := "episode-" + epID
		measID := runID + ":0"
		op := inferOperatorName(asString(o["family"]), runID) // preloadExistingDataset names old rows the same way
		if op == runID {
			op = ""
		}
		c.meas[measID] = CorpusMeasurement{
			Schema:     CorpusSchemaV1,
			MeasID:     measID,
			RunID:      runID,
			Visibility: vis,
			Kind:       "memory_episode",
			ArchTag:    arch,
			MachineID:  machine,
			OperatorID: op,
			Protocol:   asString(o["kind"]),
			Metrics:    map[string]any{"verdict": asString(o["verdict"]), "summary": summary},
			SourceFile: originPath,
		}
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             runID,
				RecordKind:        RecordKindHardwareEvidence,
				OriginRegime:      OriginCalibrationControl,
				Visibility:        vis,
				CompletenessTier:  CompletenessMetrics,
				ArchTag:           arch,
				Backend:           verify.InferBackendFromArch(arch),
				MachineID:         machine,
				OperatorID:        op,
				State:             "closed",
				Verdict:           strings.ToUpper(asString(o["verdict"])),
				StartedAt:         asString(o["timestamp"]),
				Conclusion:        summary,
				MeasurementCount:  1,
				ProvenanceSources: []string{originPath},
			},
		})
	}
}

func (c *corpusCollector) ingestDataSampleJSONL(originPath string, objs []map[string]any) {
	byCamp := make(map[string][]map[string]any)
	for _, o := range objs {
		cid := firstNonEmpty(asString(o["campaign_id"]), "datarsi-sample")
		byCamp[cid] = append(byCamp[cid], o)
	}
	for cid, rows := range byCamp {
		arch := verify.CanonicalArchTag(firstNonEmpty(asString(rows[0]["arch_tag"]), inferArchFromPath(originPath, cid)))
		op := inferOperatorName(asString(rows[0]["family"]), cid, originPath)
		machine := inferMachineFromPath(originPath, arch)
		vis := classifyVisibility(arch, machine, op, originPath)
		origin := classifyOriginRegime(cid, op, originPath, len(rows))
		var steps []CorpusStep
		for i, r := range rows {
			gainPct := asFloat(r["speedup_pct"])
			steps = append(steps, CorpusStep{
				Schema:           CorpusSchemaV1,
				StepID:           firstNonEmpty(asString(r["episode_id"]), fmt.Sprintf("%s-step-%d", cid, i+1)),
				RunID:            cid,
				Seq:              asInt(r["turn_index"]) + 1,
				ParentStepID:     asString(r["parent_id"]),
				Purpose:          "score",
				State:            "done",
				OriginRegime:     origin,
				Visibility:       vis,
				CompletenessTier: CompletenessMetrics,
				ArchTag:          arch,
				OperatorID:       op,
				Family:           asString(r["family"]),
				Verdict:          asString(r["verdict"]),
				OriginalVerdict:  asString(r["original_verdict"]),
				DiffHunk:         asString(r["diff_hunk"]),
				SpeedupVsBase:    speedupOrZero(gainPct),
				GainVsBasePct:    gainPct,
				WeightedSOL:      asFloat(r["sol_score"]),
				FailClass:        asString(r["fail_class"]),
			})
		}
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             cid,
				RecordKind:        RecordKindCampaign,
				OriginRegime:      origin,
				Visibility:        vis,
				CompletenessTier:  CompletenessMetrics,
				ArchTag:           arch,
				Backend:           verify.InferBackendFromArch(arch),
				MachineID:         machine,
				OperatorID:        op,
				State:             "closed",
				Verdict:           "EXPORTED_SAMPLE",
				SubmissionCount:   len(steps),
				ProvenanceSources: []string{originPath},
			},
			steps: steps,
		})
	}
}

func (c *corpusCollector) ingestWorkloadCasesJSONL(originPath string, objs []map[string]any) {
	arch := inferArchFromPath(originPath, "")
	machine := inferMachineFromPath(originPath, arch)
	runID := c.fileRunID("workloads-"+filepath.Base(filepath.Dir(originPath)), originPath)
	vis := classifyVisibility(arch, machine, runID, originPath)
	for i, o := range objs {
		def := asString(o["definition"])
		measID := fmt.Sprintf("%s:%04d", runID, i)
		c.meas[measID] = CorpusMeasurement{
			Schema:     CorpusSchemaV1,
			MeasID:     measID,
			RunID:      runID,
			Visibility: vis,
			Kind:       "workload_case",
			ArchTag:    arch,
			MachineID:  machine,
			OperatorID: inferOperatorName(def, originPath),
			CaseID:     strconv.Itoa(i),
			Protocol:   def,
			SourceFile: originPath,
		}
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             runID,
			RecordKind:        RecordKindWorkloadSuite,
			OriginRegime:      OriginManualTuning,
			Visibility:        vis,
			CompletenessTier:  CompletenessMetrics,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        inferOperatorName(originPath),
			State:             "closed",
			Verdict:           "WORKLOAD_SUITE",
			MeasurementCount:  len(objs),
			ProvenanceSources: []string{originPath},
		},
	})
}

func (c *corpusCollector) ingestGenericExperimentJSONL(originPath string, objs []map[string]any) {
	baseArch := inferArchFromPath(originPath, "")
	baseMachine := inferMachineFromPath(originPath, baseArch)
	stem := strings.TrimSuffix(filepath.Base(originPath), filepath.Ext(originPath))
	parentDir := filepath.Base(filepath.Dir(originPath))
	baseRunID := c.fileRunID("expjsonl-"+parentDir+"-"+stem, originPath)
	baseVis := classifyVisibility(baseArch, baseMachine, stem, originPath)

	pubCnt, privCnt := 0, 0
	for i, o := range objs {
		rowArch := baseArch
		if archStr := asString(o["arch"]); archStr != "" {
			rowArch = verify.CanonicalArchTag(archStr)
		} else if archArr, ok := o["arch"].([]any); ok && len(archArr) > 0 {
			rowArch = verify.CanonicalArchTag(asString(archArr[0]))
		}
		rowVis := baseVis
		if classifyVisibility(rowArch, baseMachine, stem, originPath) == VisibilityPrivate || valueHasRestrictedContent(o) {
			rowVis = VisibilityPrivate
		}
		rid := baseRunID
		if rowVis == VisibilityPrivate {
			rid = baseRunID + "-private"
			privCnt++
		} else {
			pubCnt++
		}
		measID := fmt.Sprintf("%s:%04d", rid, i)
		c.meas[measID] = CorpusMeasurement{
			Schema:     CorpusSchemaV1,
			MeasID:     measID,
			RunID:      rid,
			Visibility: rowVis,
			Kind:       "experiment_log_row",
			ArchTag:    rowArch,
			MachineID:  baseMachine,
			OperatorID: inferOperatorName(asString(o["operators"]), asString(o["op"]), stem, originPath),
			Protocol:   stem,
			CaseID:     strconv.Itoa(i),
			Metrics:    o,
			SourceFile: originPath,
		}
	}
	addRun := func(runID, vis string, cnt int) {
		if cnt <= 0 {
			return
		}
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             runID,
				RecordKind:        RecordKindExperimentLog,
				OriginRegime:      classifyOriginRegime(baseRunID, stem, originPath, cnt),
				Visibility:        vis,
				CompletenessTier:  CompletenessMetrics,
				ArchTag:           baseArch,
				Backend:           verify.InferBackendFromArch(baseArch),
				MachineID:         baseMachine,
				OperatorID:        inferOperatorName(stem, originPath),
				State:             "closed",
				Verdict:           "LOGGED",
				MeasurementCount:  cnt,
				ProvenanceSources: []string{originPath},
			},
		})
	}
	addRun(baseRunID, VisibilityPublic, pubCnt)
	addRun(baseRunID+"-private", VisibilityPrivate, privCnt)
}

func (c *corpusCollector) harvestJSONBytes(originPath string, raw []byte) {
	base := strings.ToLower(filepath.Base(originPath))
	slashed := filepath.ToSlash(originPath)

	// Skip static config / package / lint-policy / benchmark shape definition JSONs (non-experiment outputs).
	for _, skip := range []string{
		"adapter-spec", "optimize-config", "lint-policy", "package.json", "tsconfig",
		"metadata.json", "shapes.json", "shape_range.json", "roofline.json", "arch-contract.json",
		"defect-classes.json", "manifest.json", "multi_start_plan.json", "state.json", "workloads.json",
		"verifier_rules.json", "enforcers.json", "ratchet_", "dataset-catalog.json", "catalog.json",
	} {
		if strings.Contains(base, skip) {
			return
		}
	}
	if strings.Contains(slashed, "/hardware/profiles/") || strings.Contains(slashed, "/memory/hardware/") ||
		strings.Contains(slashed, "/kb/curated/") || strings.Contains(slashed, "/examples/") || strings.Contains(slashed, "/testdata/") {
		return
	}

	raw = bytes.TrimSpace(verify.PlainJSON(raw))
	var generic map[string]any
	if json.Unmarshal(raw, &generic) != nil {
		var arr []any
		if json.Unmarshal(raw, &arr) == nil {
			c.harvestJSONArray(originPath, base, arr)
			return
		}
		// Other text under a .json name, such as the output of a monitor, is not a record.
		if bytes.HasPrefix(raw, []byte("{")) || bytes.HasPrefix(raw, []byte("[")) || strings.HasPrefix(base, "abba_") || base == "op_report.json" || base == "report.json" {
			c.unparsed = append(c.unparsed, fmt.Sprintf("%s: invalid json", sanitizePublicPath(c.wsRoot, originPath)))
		}
		return
	}

	switch {
	case generic["schema"] == "karsi-evidence/v1":
		c.ingestHardwareEvidenceJSON(originPath, generic)
	case base == "op_report.json" || (hasKeys(generic, "campaign_id", "operator", "confirmation")):
		c.ingestOpReportJSON(originPath, generic)
	case base == "overnight_metrics_summary.json" && generic["rows"] != nil:
		if rows, ok := generic["rows"].([]any); ok {
			for _, item := range rows {
				if m, mok := item.(map[string]any); mok {
					c.ingestOpReportJSON(originPath, m)
				}
			}
		}
	case base == "report.json" && generic["campaign"] != nil:
		c.ingestCampaignReportJSON(originPath, generic)
	case base == "meta.json" && generic["timeline_campaigns"] != nil:
		c.ingestTimelineMetaJSON(originPath, generic)
	case strings.HasPrefix(base, "abba_") && generic["speedup"] != nil:
		c.ingestStandaloneABBAJSON(originPath, generic)
	case generic["abba_vs_ref"] != nil && generic["op"] != nil:
		c.ingestOpCacheJSON(originPath, generic)
	case strings.Contains(base, "amdahl") || strings.Contains(base, "profile"):
		if generic["campaign_plan"] != nil || generic["ranked"] != nil || generic["kernels"] != nil || generic["events"] != nil {
			c.ingestProfilerJSON(originPath, generic)
		} else {
			c.skipUnknown(originPath)
		}
	default:
		c.skipUnknown(originPath)
	}
}

func (c *corpusCollector) harvestJSONArray(originPath, base string, arr []any) {
	objs := make([]map[string]any, 0, len(arr))
	for _, item := range arr {
		if m, ok := item.(map[string]any); ok {
			objs = append(objs, m)
		}
	}
	if len(objs) == 0 {
		c.skipUnknown(originPath)
		return
	}
	if c.skipDatasetCopy(originPath, objs) {
		return
	}
	switch {
	case base == "op_report.json" || hasKeys(objs[0], "campaign_id", "operator", "confirmation"):
		for _, m := range objs {
			c.ingestOpReportJSON(originPath, m)
		}
	case objs[0]["campaign"] != nil:
		for _, m := range objs {
			c.ingestCampaignReportJSON(originPath, m)
		}
	case objs[0]["schema"] == "karsi-evidence/v1":
		for _, m := range objs {
			c.ingestHardwareEvidenceJSON(originPath, m)
		}
	case strings.HasPrefix(base, "abba_"):
		c.ingestABBARowArrayJSON(originPath, objs)
	default:
		c.skipUnknown(originPath)
	}
}

func (c *corpusCollector) ingestABBARowArrayJSON(originPath string, rows []map[string]any) {
	stem := strings.TrimSuffix(filepath.Base(originPath), ".json")
	archHint := stem
	for _, r := range rows {
		if gi := asString(r["gpu_info"]); gi != "" {
			archHint += " " + gi
			break
		}
	}
	arch := verify.CanonicalArchTag(inferArchFromPath(originPath, archHint))
	op := inferOperatorName(stem, originPath)
	machine := inferMachineFromPath(originPath+" "+archHint, arch)
	vis := classifyVisibility(arch, machine, op, originPath)
	runID := c.fileRunID(stem, originPath)

	var logSpdSum, logTpsSum float64
	var spdN, tpsN int
	perBase := make(map[string]float64)
	perCand := make(map[string]float64)
	sanitizedRows := make([]map[string]any, 0, len(rows))
	for idx, r := range rows {
		caseID := asInt(r["case"])
		if caseID <= 0 {
			caseID = idx + 1
		}
		caseKey := strconv.Itoa(caseID)
		spd := asFloat(r["speedup"])
		bu := asFloat(r["baseline_us"])
		cu := asFloat(r["candidate_us"])
		if spd <= 0 && bu > 0 && cu > 0 {
			spd = bu / cu
		}
		if bu > 0 {
			perBase[caseKey] = bu
		}
		if cu > 0 {
			perCand[caseKey] = cu
		}
		if spd > 0 {
			logSpdSum += math.Log(spd)
			spdN++
		}
		tps := asFloat(r["avg_ts"])
		if tps > 0 {
			logTpsSum += math.Log(tps)
			tpsN++
		}
		// Keep strictly numeric / non-path benchmark telemetry so raw host model paths never leak.
		clean := map[string]any{"row": idx + 1}
		for _, k := range []string{"case", "n_prompt", "n_gen", "n_depth", "n_batch", "n_ubatch", "avg_ts", "stddev_ts", "avg_ns", "speedup", "baseline_us", "candidate_us"} {
			if v, exists := r[k]; exists {
				clean[k] = v
			}
		}
		sanitizedRows = append(sanitizedRows, clean)
	}
	var gmSpd, gainPct, gmTps float64
	if spdN > 0 {
		gmSpd = math.Exp(logSpdSum / float64(spdN))
		gainPct = memory.ReductionPctFromSpeedup(gmSpd)
	}
	if tpsN > 0 {
		gmTps = math.Exp(logTpsSum / float64(tpsN))
	}
	const verdict = "ABBA_MEASURED" // the rows hold speeds, and no correctness check
	measID := runID + ":0"
	c.meas[measID] = CorpusMeasurement{
		Schema:     CorpusSchemaV1,
		MeasID:     measID,
		RunID:      runID,
		Visibility: vis,
		Kind:       "abba_row_array",
		ArchTag:    arch,
		MachineID:  machine,
		OperatorID: op,
		Protocol:   "abba_array/v1",
		Metrics: map[string]any{
			"row_count":          len(rows),
			"geomean_speedup":    gmSpd,
			"geomean_tok_per_s":  gmTps,
			"sanitized_elements": sanitizedRows,
		},
		SourceFile: originPath,
	}
	step := CorpusStep{
		Schema:           CorpusSchemaV1,
		StepID:           measID,
		RunID:            runID,
		Seq:              1,
		Purpose:          "standalone_abba",
		State:            "done",
		OriginRegime:     OriginAutonomousAgent,
		Visibility:       vis,
		CompletenessTier: CompletenessMetrics,
		ArchTag:          arch,
		OperatorID:       op,
		Verdict:          verdict,
		SpeedupVsBase:    gmSpd,
		GainVsBasePct:    gainPct,
		PerCaseBaseUs:    perBase,
		PerCaseCandUs:    perCand,
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             runID,
			RecordKind:        RecordKindABBAJudge,
			OriginRegime:      OriginAutonomousAgent,
			Visibility:        vis,
			CompletenessTier:  CompletenessMetrics,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        op,
			State:             "closed",
			Verdict:           verdict,
			SpeedupVsBase:     gmSpd,
			GainVsBasePct:     gainPct,
			SubmissionCount:   1,
			MeasurementCount:  1,
			ProvenanceSources: []string{originPath},
		},
		steps: []CorpusStep{step},
	})
}

func (c *corpusCollector) ingestHardwareEvidenceJSON(originPath string, doc map[string]any) {
	epID := firstNonEmpty(asString(doc["episode_id"]), strings.TrimSuffix(filepath.Base(originPath), ".json"))
	arch := ""
	if dev, ok := doc["device"].(map[string]any); ok {
		arch = asString(dev["arch"])
	}
	arch = verify.CanonicalArchTag(firstNonEmpty(arch, inferArchFromPath(originPath, epID)))
	machine := inferMachineFromPath(originPath+" "+epID, arch)
	vis := classifyVisibility(arch, machine, epID, originPath)
	runID := "hw-evidence-" + epID
	measID := runID + ":0"
	c.meas[measID] = CorpusMeasurement{
		Schema:     CorpusSchemaV1,
		MeasID:     measID,
		RunID:      runID,
		Visibility: vis,
		Kind:       "hw_evidence",
		ArchTag:    arch,
		MachineID:  machine,
		OperatorID: "hardware_probe",
		Protocol:   "karsi-evidence/v1",
		Metrics:    doc,
		SourceFile: originPath,
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             runID,
			RecordKind:        RecordKindHardwareEvidence,
			OriginRegime:      OriginCalibrationControl,
			Visibility:        vis,
			CompletenessTier:  CompletenessMetrics,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        "hardware_probe",
			State:             "closed",
			Verdict:           "RECORDED",
			StartedAt:         asString(doc["date"]),
			MeasurementCount:  1,
			ProvenanceSources: []string{originPath},
		},
	})
}

func (c *corpusCollector) ingestOpReportJSON(originPath string, doc map[string]any) {
	cid := asString(doc["campaign_id"])
	if cid == "" {
		return
	}
	op := inferOperatorName(asString(doc["operator"]), cid, originPath)
	arch := verify.CanonicalArchTag(inferArchFromPath(originPath, cid))
	machine := inferMachineFromPath(originPath, arch)
	vis := classifyVisibility(arch, machine, op, originPath)
	origin := classifyOriginRegime(cid, op, originPath, 1)
	spd := asFloat(doc["vs_ref"])
	var baseUs, candUs float64
	if gm, ok := doc["geomean_us"].(map[string]any); ok {
		baseUs = asFloat(gm["reference"])
		candUs = asFloat(gm["karsi_confirmed"])
		if spd <= 0 && baseUs > 0 && candUs > 0 {
			spd = baseUs / candUs
		}
	}
	gainPct := memory.ReductionPctFromSpeedup(spd)
	rawConf := strings.ToUpper(strings.TrimSpace(asString(doc["confirmation"])))
	verdict := rawConf
	if verdict == "" {
		verdict = "UNCONFIRMED"
	}
	accepted := verdict == "CONFIRMED"
	var steps []CorpusStep
	fullCnt := 0
	// The conclusion starts with the submission that the report is about. The list may lack it.
	champID, _, _ := strings.Cut(asString(doc["conclusion"]), " ")
	if !strings.HasPrefix(champID, cid) {
		champID = ""
	}
	champSHA := ""
	if subs, ok := doc["submissions"].([]any); ok {
		for i, item := range subs {
			sm, mok := item.(map[string]any)
			if !mok {
				continue
			}
			sid := firstNonEmpty(asString(sm["id"]), fmt.Sprintf("%s-s%04d", cid, i+1))
			fname := asString(sm["file"])
			sha := c.resolveCandidateFileSHA(originPath, fname)
			blobRel, tier := "", CompletenessMetrics
			if bl, bok := c.lookupBlob(sha); bok {
				blobRel = blobRelPathForSHA(bl.sha, bl.ext)
				tier = CompletenessFull
				fullCnt++
				if blobHasRestrictedOrLeakyContent(bl.data) {
					vis = VisibilityPrivate
				}
			}
			// The confirmed speed is that of the champion. Every other draft has its own result, or none in this report.
			step := CorpusStep{
				Schema:           CorpusSchemaV1,
				StepID:           sid,
				RunID:            cid,
				Seq:              i + 1,
				ParentStepID:     firstNonEmpty(asString(sm["parent"]), "root"),
				Purpose:          firstNonEmpty(asString(sm["purpose"]), "score"),
				State:            store.SubmissionDone,
				OriginRegime:     origin,
				Visibility:       vis,
				CompletenessTier: tier,
				ArchTag:          arch,
				OperatorID:       op,
				Verdict:          strings.ToUpper(asString(sm["verdict"])),
				SourceSHA256:     sha,
				SourceExt:        ".py",
				BlobRelPath:      blobRel,
				SpeedupVsBase:    asFloat(sm["speedup"]),
			}
			if sid == champID {
				champSHA = sha
			}
			switch {
			case step.Verdict != "":
				step.FailClass = classifyStepFailure(step.Verdict, "", "", "")
			case sid == champID:
				step.Verdict, step.Accepted, step.SpeedupVsBase = verdict, accepted, spd
				step.BaselineGeomeanUs, step.CandidateGeomeanUs = baseUs, candUs
			default:
				step.Verdict = strings.ToUpper(step.State)
			}
			step.GainVsBasePct = memory.ReductionPctFromSpeedup(step.SpeedupVsBase)
			steps = append(steps, step)
		}
	}
	if len(steps) == 0 {
		steps = append(steps, CorpusStep{
			Schema:             CorpusSchemaV1,
			StepID:             cid + "-champion",
			RunID:              cid,
			Seq:                1,
			Purpose:            "confirm",
			State:              "done",
			OriginRegime:       origin,
			Visibility:         vis,
			CompletenessTier:   CompletenessMetrics,
			ArchTag:            arch,
			OperatorID:         op,
			Verdict:            verdict,
			Accepted:           accepted,
			SpeedupVsBase:      spd,
			GainVsBasePct:      gainPct,
			BaselineGeomeanUs:  baseUs,
			CandidateGeomeanUs: candUs,
		})
	}
	runTier := CompletenessMetrics
	if fullCnt > 0 {
		runTier = CompletenessFull
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             cid,
			RecordKind:        RecordKindCampaign,
			OriginRegime:      origin,
			Visibility:        vis,
			CompletenessTier:  runTier,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        op,
			State:             "closed",
			Verdict:           verdict,
			ChampionID:        champID,
			ChampionSHA256:    champSHA,
			SpeedupVsBase:     spd,
			GainVsBasePct:     gainPct,
			SubmissionCount:   len(steps),
			FullSourceSteps:   fullCnt,
			GPUSeconds:        asFloat(doc["gpu_s"]),
			WallSeconds:       asFloat(doc["wall_sec"]),
			Conclusion:        asString(doc["conclusion"]),
			ProvenanceSources: []string{originPath},
		},
		steps: steps,
	})
}

func (c *corpusCollector) ingestCampaignReportJSON(originPath string, doc map[string]any) {
	cid := asString(doc["campaign"])
	if cid == "" {
		return
	}
	arch := verify.CanonicalArchTag(inferArchFromPath(originPath, cid))
	op := inferOperatorName(cid, originPath)
	machine := inferMachineFromPath(originPath, arch)
	vis := classifyVisibility(arch, machine, op, originPath)
	origin := classifyOriginRegime(cid, op, originPath, 1)

	verdict, champID, champSHA := asString(doc["state"]), "", ""
	var gainPct, spd float64
	if ch, ok := doc["champion"].(map[string]any); ok {
		verdict = firstNonEmpty(asString(ch["verdict"]), verdict)
		champID = asString(ch["champion"])
		champSHA = asString(ch["source_sha256"])
		gainPct = asFloat(ch["gain_vs_baseline_pct"])
		spd = speedupOrZero(gainPct)
	}
	if champSHA == "" {
		champSHA = c.resolveCandidateFileSHA(originPath, cid+".py")
	}
	blobRel, tier, fullCnt := "", CompletenessMetrics, 0
	if bl, ok := c.lookupBlob(champSHA); ok {
		blobRel = blobRelPathForSHA(bl.sha, bl.ext)
		tier = CompletenessFull
		fullCnt = 1
	}
	step := CorpusStep{
		Schema:           CorpusSchemaV1,
		StepID:           firstNonEmpty(champID, cid+"-final"),
		RunID:            cid,
		Seq:              1,
		Purpose:          "confirm",
		State:            "done",
		OriginRegime:     origin,
		Visibility:       vis,
		CompletenessTier: tier,
		ArchTag:          arch,
		OperatorID:       op,
		Verdict:          strings.ToUpper(verdict),
		Accepted:         verdict == "CONFIRMED",
		SourceSHA256:     champSHA,
		SourceExt:        ".py",
		BlobRelPath:      blobRel,
		SpeedupVsBase:    spd,
		GainVsBasePct:    gainPct,
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             cid,
			RecordKind:        RecordKindCampaign,
			OriginRegime:      origin,
			Visibility:        vis,
			CompletenessTier:  tier,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        op,
			State:             asString(doc["state"]),
			Verdict:           strings.ToUpper(verdict),
			ChampionID:        champID,
			ChampionSHA256:    champSHA,
			SpeedupVsBase:     spd,
			GainVsBasePct:     gainPct,
			SubmissionCount:   1,
			FullSourceSteps:   fullCnt,
			Conclusion:        asString(doc["conclusion"]),
			ProvenanceSources: []string{originPath},
		},
		steps: []CorpusStep{step},
	})
}

func (c *corpusCollector) ingestTimelineMetaJSON(originPath string, doc map[string]any) {
	arr, ok := doc["timeline_campaigns"].([]any)
	if !ok {
		return
	}
	for _, item := range arr {
		cm, mok := item.(map[string]any)
		if !mok {
			continue
		}
		cid := asString(cm["campaign_id"])
		dbOrigin := firstNonEmpty(asString(cm["db"]), originPath)
		subsRaw, _ := cm["submissions"].([]any)
		if cid == "" || len(subsRaw) == 0 {
			continue
		}
		arch := verify.CanonicalArchTag(inferArchFromPath(dbOrigin+" "+originPath, cid))
		op := inferOperatorName(cid, dbOrigin)
		machine := inferMachineFromPath(dbOrigin+" "+originPath, arch)
		vis := classifyVisibility(arch, machine, op, dbOrigin, originPath)
		origin := classifyOriginRegime(cid, op, dbOrigin, len(subsRaw))
		var steps []CorpusStep
		fullCnt := 0
		var gpuMs int64
		for _, sraw := range subsRaw {
			sm, sok := sraw.(map[string]any)
			if !sok {
				continue
			}
			sha := asString(sm["sha"])
			psha := asString(sm["parent_sha"])
			blobRel, pBlobRel, tier := "", "", CompletenessMetrics
			if bl, bok := c.lookupBlob(sha); bok {
				blobRel = blobRelPathForSHA(bl.sha, bl.ext)
				tier = CompletenessFull
				fullCnt++
			}
			if pbl, bok := c.lookupBlob(psha); bok {
				pBlobRel = blobRelPathForSHA(pbl.sha, pbl.ext)
			}
			gms := int64(asFloat(sm["gpu_ms"]))
			gpuMs += gms
			stage := asString(sm["error_stage"])
			verdict := nameVerdict(asString(sm["verdict"]), stage)
			steps = append(steps, CorpusStep{
				Schema:            CorpusSchemaV1,
				StepID:            asString(sm["sid"]),
				RunID:             cid,
				Seq:               asInt(sm["seq"]),
				Purpose:           asString(sm["purpose"]),
				State:             "done",
				OriginRegime:      origin,
				Visibility:        vis,
				CompletenessTier:  tier,
				ArchTag:           arch,
				OperatorID:        op,
				Verdict:           verdict,
				OriginalVerdict:   verdict,
				SourceSHA256:      sha,
				ParentSHA256:      psha,
				SourceExt:         ".py",
				BlobRelPath:       blobRel,
				ParentBlobRelPath: pBlobRel,
				GPUMs:             gms,
				FailClass:         classifyStepFailure(verdict, stage, "", ""),
				CreatedAt:         asString(sm["created_at"]),
				FinishedAt:        asString(sm["finished_at"]),
			})
		}
		runTier := CompletenessMetrics
		if fullCnt > 0 {
			runTier = CompletenessFull
		}
		c.upsertRunBundle(&runBundle{
			run: CorpusRun{
				Schema:            CorpusSchemaV1,
				RunID:             cid,
				RecordKind:        RecordKindCampaign,
				OriginRegime:      origin,
				Visibility:        vis,
				CompletenessTier:  runTier,
				ArchTag:           arch,
				Backend:           verify.InferBackendFromArch(arch),
				MachineID:         machine,
				OperatorID:        op,
				State:             "closed",
				Verdict:           "TIMELINE_INDEXED",
				SubmissionCount:   len(steps),
				FullSourceSteps:   fullCnt,
				GPUSeconds:        float64(gpuMs) / 1000.0,
				ProvenanceSources: []string{originPath, dbOrigin},
			},
			steps: steps,
		})
	}
}

func (c *corpusCollector) ingestStandaloneABBAJSON(originPath string, doc map[string]any) {
	stem := strings.TrimSuffix(filepath.Base(originPath), ".json")
	arch := verify.CanonicalArchTag(inferArchFromPath(originPath, stem))
	op := inferOperatorName(stem, originPath)
	machine := inferMachineFromPath(originPath, arch)
	vis := classifyVisibility(arch, machine, op, originPath)
	runID := c.fileRunID(stem, originPath)
	spd := asFloat(doc["speedup"])
	gainPct := memory.ReductionPctFromSpeedup(spd)
	baseUs := asFloat(doc["baseline_geomean_us"])
	candUs := asFloat(doc["candidate_geomean_us"])
	perBase := parseCaseFloatMap(doc["per_case_base_us"])
	perCand := parseCaseFloatMap(doc["per_case_cand_us"])
	okVal, _ := doc["ok"].(bool)
	verdict := "ABBA_PASS"
	if !okVal {
		verdict = "ABBA_FAIL"
	}
	step := CorpusStep{
		Schema:             CorpusSchemaV1,
		StepID:             runID + ":0",
		RunID:              runID,
		Seq:                1,
		Purpose:            "standalone_abba",
		State:              "done",
		OriginRegime:       OriginAutonomousAgent,
		Visibility:         vis,
		CompletenessTier:   CompletenessMetrics,
		ArchTag:            arch,
		OperatorID:         op,
		Verdict:            verdict,
		Accepted:           okVal && spd > 1.0,
		SpeedupVsBase:      spd,
		GainVsBasePct:      gainPct,
		BaselineGeomeanUs:  baseUs,
		CandidateGeomeanUs: candUs,
		PerCaseBaseUs:      perBase,
		PerCaseCandUs:      perCand,
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             runID,
			RecordKind:        RecordKindABBAJudge,
			OriginRegime:      OriginAutonomousAgent,
			Visibility:        vis,
			CompletenessTier:  CompletenessMetrics,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        op,
			State:             "closed",
			Verdict:           verdict,
			SpeedupVsBase:     spd,
			GainVsBasePct:     gainPct,
			SubmissionCount:   1,
			WallSeconds:       asFloat(doc["wall_s"]),
			ProvenanceSources: []string{originPath},
		},
		steps: []CorpusStep{step},
	})
}

func (c *corpusCollector) ingestOpCacheJSON(originPath string, doc map[string]any) {
	op := inferOperatorName(asString(doc["op"]), originPath)
	tag := firstNonEmpty(asString(doc["tag"]), "latest")
	arch := verify.CanonicalArchTag(inferArchFromPath(originPath, op))
	machine := inferMachineFromPath(originPath, arch)
	vis := classifyVisibility(arch, machine, op, originPath)
	runID := c.fileRunID("judge-opcache-"+op+"-"+tag, originPath)
	spd := asFloat(doc["vnext_speedup_vs_ref"])
	okVal, hasOK := doc["ok"].(bool)
	if !hasOK {
		if passed, ok := doc["passed"].(bool); ok {
			okVal, hasOK = passed, true
		}
	}
	var baseUs, candUs float64
	if ab, ok := doc["abba_vs_ref"].(map[string]any); ok {
		if spd <= 0 {
			spd = asFloat(ab["speedup"])
		}
		if !hasOK {
			if abOK, aok := ab["ok"].(bool); aok {
				okVal, hasOK = abOK, true
			} else if abPass, aok := ab["passed"].(bool); aok {
				okVal, hasOK = abPass, true
			}
		}
		baseUs = asFloat(ab["baseline_geomean_ms"]) * 1000.0
		candUs = asFloat(ab["candidate_geomean_ms"]) * 1000.0
	}
	verdict := strings.ToUpper(strings.TrimSpace(firstNonEmpty(asString(doc["verdict"]), asString(doc["status"]))))
	if hasOK && !okVal {
		verdict = "ABBA_FAIL"
	} else if verdict == "" {
		if hasOK && okVal {
			verdict = "ABBA_PASS"
		} else {
			verdict = "ABBA_MEASURED"
		}
	}
	accepted := verdict == "ABBA_PASS" && spd > 1.0
	gainPct := memory.ReductionPctFromSpeedup(spd)
	step := CorpusStep{
		Schema:             CorpusSchemaV1,
		StepID:             runID + ":0",
		RunID:              runID,
		Seq:                1,
		Purpose:            "standalone_abba",
		State:              "done",
		OriginRegime:       OriginAutonomousAgent,
		Visibility:         vis,
		CompletenessTier:   CompletenessMetrics,
		ArchTag:            arch,
		OperatorID:         op,
		Verdict:            verdict,
		Accepted:           accepted,
		SpeedupVsBase:      spd,
		GainVsBasePct:      gainPct,
		WeightedSOL:        asFloat(doc["vnext_sol_pct"]),
		BaselineGeomeanUs:  baseUs,
		CandidateGeomeanUs: candUs,
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             runID,
			RecordKind:        RecordKindABBAJudge,
			OriginRegime:      OriginAutonomousAgent,
			Visibility:        vis,
			CompletenessTier:  CompletenessMetrics,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        op,
			State:             "closed",
			Verdict:           verdict,
			SpeedupVsBase:     spd,
			GainVsBasePct:     gainPct,
			SubmissionCount:   1,
			ProvenanceSources: []string{originPath},
		},
		steps: []CorpusStep{step},
	})
}

func (c *corpusCollector) ingestProfilerJSON(originPath string, doc map[string]any) {
	stem := strings.TrimSuffix(filepath.Base(originPath), ".json")
	arch := verify.CanonicalArchTag(inferArchFromPath(originPath, stem))
	machine := inferMachineFromPath(originPath, arch)
	vis := classifyVisibility(arch, machine, stem, originPath)
	runID := c.fileRunID("profiler-"+stem, originPath)
	measID := runID + ":0"
	c.meas[measID] = CorpusMeasurement{
		Schema:     CorpusSchemaV1,
		MeasID:     measID,
		RunID:      runID,
		Visibility: vis,
		Kind:       "tracelens_amdahl",
		ArchTag:    arch,
		MachineID:  machine,
		OperatorID: stem,
		Protocol:   "profiler_trace",
		Metrics:    doc,
		SourceFile: originPath,
	}
	c.upsertRunBundle(&runBundle{
		run: CorpusRun{
			Schema:            CorpusSchemaV1,
			RunID:             runID,
			RecordKind:        RecordKindProfilerBench,
			OriginRegime:      OriginCalibrationControl,
			Visibility:        vis,
			CompletenessTier:  CompletenessMetrics,
			ArchTag:           arch,
			Backend:           verify.InferBackendFromArch(arch),
			MachineID:         machine,
			OperatorID:        stem,
			State:             "closed",
			Verdict:           "PROFILED",
			MeasurementCount:  1,
			ProvenanceSources: []string{originPath},
		},
	})
}

func parseCaseFloatMap(v any) map[string]float64 {
	m, ok := v.(map[string]any)
	if !ok || len(m) == 0 {
		return nil
	}
	out := make(map[string]float64, len(m))
	for k, val := range m {
		if f, ok := number(val); ok {
			out[k] = f
		}
	}
	return out
}
