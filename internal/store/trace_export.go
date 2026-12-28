package store

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// TraceSpan carries W3C Trace Context identifiers across Go layers without external OTel SDK deps.
type TraceSpan struct {
	TraceID      string `json:"trace_id"`
	SpanID       string `json:"span_id"`
	ParentSpanID string `json:"parent_span_id,omitempty"`
}

type traceSpanCtxKey struct{}

// DeterministicCampaignTraceID derives a stable 16-byte (32-hex) W3C trace ID for a campaign.
func DeterministicCampaignTraceID(campaignID string) string {
	id := strings.TrimSpace(campaignID)
	if id == "" {
		return randomHex(16)
	}
	sum := sha256.Sum256([]byte("karsi-trace/v1:" + id))
	return hex.EncodeToString(sum[:16])
}

func deterministicSpanID(seed string) string {
	sum := sha256.Sum256([]byte("karsi-span/v1:" + seed))
	return hex.EncodeToString(sum[:8])
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	if _, err := rand.Read(b); err != nil {
		return deterministicSpanID(fmt.Sprintf("fallback-%d", time.Now().UnixNano()))
	}
	return hex.EncodeToString(b)
}

func isLowerHex(s string, wantLen int) bool {
	if len(s) != wantLen {
		return false
	}
	allZero := true
	for i := 0; i < len(s); i++ {
		c := s[i]
		ok := (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')
		if !ok {
			return false
		}
		if c != '0' {
			allZero = false
		}
	}
	return !allZero
}

// WithCampaignSpan binds a deterministic campaign/submission W3C TraceSpan onto ctx.
func WithCampaignSpan(ctx context.Context, campaignID, seed string) (context.Context, TraceSpan) {
	if ctx == nil {
		ctx = context.Background()
	}
	traceID := DeterministicCampaignTraceID(campaignID)
	spanSeed := strings.TrimSpace(campaignID) + ":" + strings.TrimSpace(seed)
	var parentID string
	if strings.TrimSpace(seed) != "" && strings.TrimSpace(seed) != "root" {
		parentID = deterministicSpanID(strings.TrimSpace(campaignID) + ":root")
	}
	sp := TraceSpan{
		TraceID:      traceID,
		SpanID:       deterministicSpanID(spanSeed),
		ParentSpanID: parentID,
	}
	return context.WithValue(ctx, traceSpanCtxKey{}, sp), sp
}

// StartChildSpan derives a child TraceSpan inheriting the caller's W3C trace_id when present.
func StartChildSpan(ctx context.Context, campaignID string) (context.Context, TraceSpan) {
	if ctx == nil {
		ctx = context.Background()
	}
	parent := TraceSpanFromContext(ctx)
	traceID := parent.TraceID
	if !isLowerHex(traceID, 32) {
		traceID = DeterministicCampaignTraceID(campaignID)
	}
	parentID := parent.SpanID
	if parentID == "" && strings.TrimSpace(campaignID) != "" {
		parentID = deterministicSpanID(strings.TrimSpace(campaignID) + ":root")
	}
	sp := TraceSpan{
		TraceID:      traceID,
		SpanID:       randomHex(8),
		ParentSpanID: parentID,
	}
	return context.WithValue(ctx, traceSpanCtxKey{}, sp), sp
}

// StartJobSpan binds a deterministic scheduler job span onto ctx matching BuildCampaignTrace ("job:"+jobID).
func StartJobSpan(ctx context.Context, campaignID, jobID string) (context.Context, TraceSpan) {
	if ctx == nil {
		ctx = context.Background()
	}
	parent := TraceSpanFromContext(ctx)
	traceID := parent.TraceID
	if !isLowerHex(traceID, 32) {
		traceID = DeterministicCampaignTraceID(campaignID)
	}
	parentID := parent.SpanID
	if parentID == "" && strings.TrimSpace(campaignID) != "" {
		parentID = deterministicSpanID(strings.TrimSpace(campaignID) + ":root")
	}
	sid := randomHex(8)
	if strings.TrimSpace(jobID) != "" {
		sid = deterministicSpanID("job:" + jobID)
	}
	sp := TraceSpan{
		TraceID:      traceID,
		SpanID:       sid,
		ParentSpanID: parentID,
	}
	return context.WithValue(ctx, traceSpanCtxKey{}, sp), sp
}

// TraceSpanFromContext returns the active TraceSpan stored in ctx, or a zero struct.
func TraceSpanFromContext(ctx context.Context) TraceSpan {
	if ctx == nil {
		return TraceSpan{}
	}
	if sp, ok := ctx.Value(traceSpanCtxKey{}).(TraceSpan); ok {
		return sp
	}
	return TraceSpan{}
}

// FormatTraceparent renders a W3C traceparent header value ("00-<32hex>-<16hex>-01").
func FormatTraceparent(sp TraceSpan) string {
	tid := sp.TraceID
	if !isLowerHex(tid, 32) {
		tid = randomHex(16)
	}
	sid := sp.SpanID
	if !isLowerHex(sid, 16) {
		sid = randomHex(8)
	}
	return "00-" + tid + "-" + sid + "-01"
}

// ParseTraceparent validates and parses a W3C traceparent header.
func ParseTraceparent(hdr string) (TraceSpan, bool) {
	parts := strings.Split(strings.TrimSpace(strings.ToLower(hdr)), "-")
	if len(parts) != 4 || parts[0] != "00" {
		return TraceSpan{}, false
	}
	if !isLowerHex(parts[1], 32) || !isLowerHex(parts[2], 16) || len(parts[3]) != 2 {
		return TraceSpan{}, false
	}
	return TraceSpan{
		TraceID: parts[1],
		SpanID:  parts[2],
	}, true
}

// WithParentSpan attaches an inbound W3C parent TraceSpan verbatim onto ctx (preserving TraceID and SpanID).
func WithParentSpan(ctx context.Context, parent TraceSpan) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, traceSpanCtxKey{}, parent)
}

// TraceSpanRecord is one normalized span ready for OTLP-JSON or Chrome/Perfetto Trace export.
type TraceSpanRecord struct {
	TraceID      string         `json:"trace_id"`
	SpanID       string         `json:"span_id"`
	ParentSpanID string         `json:"parent_span_id,omitempty"`
	Name         string         `json:"name"`
	Category     string         `json:"category"`
	StartTimeNs  int64          `json:"start_time_ns"`
	EndTimeNs    int64          `json:"end_time_ns"`
	Status       string         `json:"status"`
	Attributes   map[string]any `json:"attributes,omitempty"`
	ExemplarRef  string         `json:"exemplar_ref,omitempty"`
}

// TraceSummary aggregates cross-layer latency totals for quick inspection.
type TraceSummary struct {
	CampaignID      string `json:"campaign_id"`
	TraceID         string `json:"trace_id"`
	TotalSpans      int    `json:"total_spans"`
	SubmissionSpans int    `json:"submission_spans"`
	SchedulerSpans  int    `json:"scheduler_spans"`
	ProbeSpans      int    `json:"probe_spans"`
	GatewaySpans    int    `json:"gateway_spans"`
	ExemplarCount   int    `json:"exemplar_count"`
}

// CampaignTraceBundle holds a complete synthesized W3C span tree for one campaign.
type CampaignTraceBundle struct {
	CampaignID string            `json:"campaign_id"`
	TraceID    string            `json:"trace_id"`
	Spans      []TraceSpanRecord `json:"spans"`
	Summary    TraceSummary      `json:"summary"`
}

func parseTimeNs(raw string) (int64, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 0, false
	}
	for _, layout := range []string{time.RFC3339Nano, time.RFC3339, "2006-01-02T15:04:05.999999999Z", "2006-01-02 15:04:05"} {
		if t, err := time.Parse(layout, s); err == nil {
			return t.UTC().UnixNano(), true
		}
	}
	return 0, false
}

// BuildCampaignTrace synthesizes a cross-layer W3C span tree from existing Schema 12 tables
// (campaigns, campaign_submissions, scheduler_jobs, probe_events) and optional gateway_audit.jsonl.
func (d *DB) BuildCampaignTrace(ctx context.Context, campaignID string, gatewayAuditLogPaths ...string) (CampaignTraceBundle, error) {
	if d == nil || d.sql == nil {
		return CampaignTraceBundle{}, fmt.Errorf("store.BuildCampaignTrace: db is nil")
	}
	camp, err := d.GetCampaign(ctx, campaignID)
	if err != nil {
		return CampaignTraceBundle{}, err
	}
	traceID := DeterministicCampaignTraceID(campaignID)
	rootSpanID := deterministicSpanID(campaignID + ":root")

	rootStartNs, ok := parseTimeNs(camp.CreatedAt)
	if !ok {
		rootStartNs = time.Now().UTC().UnixNano()
	}
	rootEndNs := rootStartNs
	if camp.ClosedAt != nil && *camp.ClosedAt != "" {
		if ce, ok := parseTimeNs(*camp.ClosedAt); ok && ce >= rootStartNs {
			rootEndNs = ce
		}
	}

	var spans []TraceSpanRecord
	summary := TraceSummary{
		CampaignID: campaignID,
		TraceID:    traceID,
	}

	subs, _ := d.ListSubmissions(ctx, campaignID, "")
	subSpanByID := make(map[string]string, len(subs))
	for _, s := range subs {
		sid := deterministicSpanID(campaignID + ":" + s.ID)
		subSpanByID[s.ID] = sid
		stNs, ok := parseTimeNs(s.StartedAt)
		if !ok {
			stNs, _ = parseTimeNs(s.CreatedAt)
		}
		if stNs == 0 {
			stNs = rootStartNs
		}
		enNs := stNs
		if s.FinishedAt != "" {
			if fns, fok := parseTimeNs(s.FinishedAt); fok && fns >= stNs {
				enNs = fns
			}
		}
		if s.GPUMillis > 0 && enNs-stNs < s.GPUMillis*1_000_000 {
			enNs = stNs + s.GPUMillis*1_000_000
		}
		if enNs > rootEndNs {
			rootEndNs = enNs
		}
		attrs := map[string]any{
			"karsi.submission_id": s.ID,
			"karsi.purpose":       s.Purpose,
			"karsi.state":         s.State,
			"karsi.gpu_ms":        s.GPUMillis,
		}
		if s.Family != "" {
			attrs["karsi.family"] = s.Family
		}
		if s.ResultJSON != "" && s.ResultJSON != "{}" {
			var resMap map[string]any
			if json.Unmarshal([]byte(s.ResultJSON), &resMap) == nil {
				if v, ok := resMap["verdict"].(string); ok && v != "" {
					attrs["karsi.verdict"] = v
				}
				if gain, ok := resMap["gain_vs_baseline_pct"].(float64); ok {
					attrs["karsi.gain_vs_baseline_pct"] = gain
				}
			}
		}
		status := "OK"
		if s.State == SubmissionInfra || s.State == SubmissionVoid {
			status = "ERROR"
		}
		spans = append(spans, TraceSpanRecord{
			TraceID:      traceID,
			SpanID:       sid,
			ParentSpanID: rootSpanID,
			Name:         "submission." + s.ID,
			Category:     "submission",
			StartTimeNs:  stNs,
			EndTimeNs:    enNs,
			Status:       status,
			Attributes:   attrs,
		})
		summary.SubmissionSpans++
	}

	knownSpanIDs := map[string]bool{rootSpanID: true}
	for _, sid := range subSpanByID {
		knownSpanIDs[sid] = true
	}

	jobs, _ := d.ListSchedulerJobs(ctx, campaignID, 500)
	for _, j := range jobs {
		parentID := rootSpanID
		for subID, sid := range subSpanByID {
			if strings.HasPrefix(j.JobID, subID+"-") {
				parentID = sid
				break
			}
		}
		jobSpanID := deterministicSpanID("job:" + j.JobID)
		knownSpanIDs[jobSpanID] = true
		endNs, ok := parseTimeNs(j.UpdatedAt)
		if !ok {
			endNs, _ = parseTimeNs(j.CreatedAt)
		}
		startNs, sok := parseTimeNs(j.CreatedAt)
		if !sok {
			startNs = endNs - j.DurationMs*1_000_000
		}
		if j.DurationMs > 0 && endNs-startNs < j.DurationMs*1_000_000 {
			endNs = startNs + j.DurationMs*1_000_000
		}
		if endNs > rootEndNs {
			rootEndNs = endNs
		}
		if startNs == 0 {
			startNs = rootStartNs
		}
		if endNs < startNs {
			endNs = startNs
		}
		status := "OK"
		if j.State == "FAILED" || j.State == "CANCELED" {
			status = "ERROR"
		}
		attrs := map[string]any{
			"karsi.job_id":           j.JobID,
			"karsi.slot":             j.Slot,
			"karsi.state":            j.State,
			"karsi.preflight_status": j.PreflightStatus,
		}
		if j.ErrorText != "" {
			attrs["karsi.error"] = j.ErrorText
		}
		spans = append(spans, TraceSpanRecord{
			TraceID:      traceID,
			SpanID:       jobSpanID,
			ParentSpanID: parentID,
			Name:         "scheduler." + j.Kind,
			Category:     "scheduler",
			StartTimeNs:  startNs,
			EndTimeNs:    endNs,
			Status:       status,
			Attributes:   attrs,
		})
		summary.SchedulerSpans++
	}

	probes, _ := d.listCampaignProbeEvents(ctx, campaignID, 500)
	for _, pe := range probes {
		parentID := rootSpanID
		if pe.SubmissionID != "" {
			if sid, ok := subSpanByID[pe.SubmissionID]; ok {
				parentID = sid
			}
		}
		spTraceID := traceID
		if pe.Metrics != nil {
			if tid, ok := pe.Metrics["trace_id"].(string); ok && isLowerHex(tid, 32) {
				spTraceID = tid
			}
			if psid, ok := pe.Metrics["parent_span_id"].(string); ok && isLowerHex(psid, 16) && parentID == rootSpanID && knownSpanIDs[psid] {
				parentID = psid
			}
		}
		endNs, ok := parseTimeNs(pe.CreatedAt)
		if !ok {
			endNs = rootStartNs
		}
		startNs := endNs - pe.DurationMs*1_000_000
		if pe.DurationMs <= 0 || startNs < 0 {
			startNs = endNs
		}
		if endNs > rootEndNs {
			rootEndNs = endNs
		}
		attrs := map[string]any{
			"karsi.probe_id": pe.ProbeID,
			"karsi.kind":     pe.Kind,
			"karsi.status":   pe.Status,
			"karsi.coverage": pe.Coverage,
		}
		if pe.SubmissionID != "" {
			attrs["karsi.submission_id"] = pe.SubmissionID
		}
		if pe.ArtifactRef != "" {
			attrs["karsi.artifact_ref"] = pe.ArtifactRef
			summary.ExemplarCount++
		}
		for _, k := range []string{"backend", "primary_kernel", "primary_bottleneck", "overall_coverage", "top_kernel_share_pct", "kernel_count"} {
			if pe.Metrics != nil {
				if v, ok := pe.Metrics[k]; ok {
					attrs["karsi."+k] = v
				}
			}
		}
		status := "OK"
		if pe.Status == "fail" || pe.Status == "error" {
			status = "ERROR"
		}
		spans = append(spans, TraceSpanRecord{
			TraceID:      spTraceID,
			SpanID:       deterministicSpanID(fmt.Sprintf("probe:%d:%s", pe.ID, pe.ProbeID)),
			ParentSpanID: parentID,
			Name:         fmt.Sprintf("probe.%s.%s", pe.Kind, pe.ProbeID),
			Category:     "probe",
			StartTimeNs:  startNs,
			EndTimeNs:    endNs,
			Status:       status,
			Attributes:   attrs,
			ExemplarRef:  pe.ArtifactRef,
		})
		summary.ProbeSpans++
	}

	for _, gatewayAuditLogPath := range gatewayAuditLogPaths {
		if strings.TrimSpace(gatewayAuditLogPath) == "" {
			continue
		}
		if gwSpans, maxEnd := loadGatewayAuditSpans(gatewayAuditLogPath, campaignID, traceID, rootSpanID); len(gwSpans) > 0 {
			spans = append(spans, gwSpans...)
			summary.GatewaySpans += len(gwSpans)
			if maxEnd > rootEndNs {
				rootEndNs = maxEnd
			}
		}
	}

	rootSpan := TraceSpanRecord{
		TraceID:     traceID,
		SpanID:      rootSpanID,
		Name:        "campaign." + campaignID,
		Category:    "campaign",
		StartTimeNs: rootStartNs,
		EndTimeNs:   rootEndNs,
		Status:      "OK",
		Attributes: map[string]any{
			"karsi.campaign_id": campaignID,
			"karsi.state":       camp.State,
		},
	}
	allSpans := make([]TraceSpanRecord, 0, len(spans)+1)
	allSpans = append(allSpans, rootSpan)
	sort.SliceStable(spans, func(i, j int) bool {
		if spans[i].StartTimeNs != spans[j].StartTimeNs {
			return spans[i].StartTimeNs < spans[j].StartTimeNs
		}
		return spans[i].Name < spans[j].Name
	})
	allSpans = append(allSpans, spans...)
	summary.TotalSpans = len(allSpans)

	return CampaignTraceBundle{
		CampaignID: campaignID,
		TraceID:    traceID,
		Spans:      allSpans,
		Summary:    summary,
	}, nil
}

func (d *DB) listCampaignProbeEvents(ctx context.Context, campaignID string, limit int) ([]ProbeEvent, error) {
	if limit <= 0 {
		limit = 500
	}
	cols, _ := tableColumns(ctx, d.sql, "probe_events")
	if len(cols) > 0 && !cols["campaign_id"] {
		return nil, nil
	}
	sExpr := "''"
	if len(cols) == 0 || cols["submission_id"] {
		sExpr = "submission_id"
	}
	rows, err := d.sql.QueryContext(ctx, fmt.Sprintf(`
SELECT id, campaign_id, %s, probe_id, kind, status, coverage, metrics_json, reasons_json, artifact_ref, duration_ms, created_at
FROM probe_events WHERE campaign_id = ? ORDER BY id DESC LIMIT ?`, sExpr), campaignID, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []ProbeEvent
	for rows.Next() {
		var ev ProbeEvent
		var mRaw, rRaw string
		if err := rows.Scan(&ev.ID, &ev.CampaignID, &ev.SubmissionID, &ev.ProbeID, &ev.Kind, &ev.Status, &ev.Coverage, &mRaw, &rRaw, &ev.ArtifactRef, &ev.DurationMs, &ev.CreatedAt); err != nil {
			return nil, err
		}
		if mRaw != "" && mRaw != "{}" {
			_ = json.Unmarshal([]byte(mRaw), &ev.Metrics)
		}
		if rRaw != "" && rRaw != "[]" {
			_ = json.Unmarshal([]byte(rRaw), &ev.Reasons)
		}
		out = append(out, ev)
	}
	return out, rows.Err()
}

func loadGatewayAuditSpans(path, campaignID, defaultTraceID, rootSpanID string) ([]TraceSpanRecord, int64) {
	worker := gatewayWorkerID(filepath.Base(path))
	spanScope := campaignID
	if worker != "" {
		spanScope += ":w" + worker
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, 0
	}
	defer f.Close()
	var out []TraceSpanRecord
	var maxEnd int64
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	idx := 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var ev struct {
			Timestamp    string `json:"timestamp"`
			CampaignID   string `json:"campaign_id"`
			TraceID      string `json:"trace_id"`
			SpanID       string `json:"span_id"`
			ParentSpanID string `json:"parent_span_id"`
			Method       string `json:"method"`
			Path         string `json:"path"`
			Status       int    `json:"status"`
			RoutedModel  string `json:"routed_model"`
			ErrorKind    string `json:"error_kind"`
			DurationMs   int64  `json:"duration_ms"`
		}
		if json.Unmarshal([]byte(line), &ev) != nil {
			continue
		}
		if ev.CampaignID != "" && ev.CampaignID != campaignID {
			continue
		}
		idx++
		tid := defaultTraceID
		if isLowerHex(ev.TraceID, 32) {
			tid = ev.TraceID
		}
		sid := ev.SpanID
		if !isLowerHex(sid, 16) {
			sid = deterministicSpanID(fmt.Sprintf("gw:%s:%d:%s", spanScope, idx, ev.Timestamp))
		}
		endNs, ok := parseTimeNs(ev.Timestamp)
		if !ok {
			continue
		}
		startNs := endNs - ev.DurationMs*1_000_000
		if ev.DurationMs <= 0 || startNs < 0 {
			startNs = endNs
		}
		if endNs > maxEnd {
			maxEnd = endNs
		}
		status := "OK"
		if ev.Status >= 400 || ev.ErrorKind != "" {
			status = "ERROR"
		}
		attrs := map[string]any{
			"http.request.method": ev.Method,
			"url.path":            ev.Path,
			"http.status_code":    ev.Status,
		}
		if worker != "" {
			attrs["karsi.worker_id"] = worker
		}
		if ev.RoutedModel != "" {
			attrs["llm.model"] = ev.RoutedModel
		}
		if ev.ErrorKind != "" {
			attrs["karsi.error_kind"] = ev.ErrorKind
		}
		parentID := rootSpanID
		if isLowerHex(ev.ParentSpanID, 16) {
			parentID = ev.ParentSpanID
		}
		out = append(out, TraceSpanRecord{
			TraceID:      tid,
			SpanID:       sid,
			ParentSpanID: parentID,
			Name:         "gateway.llm",
			Category:     "gateway",
			StartTimeNs:  startNs,
			EndTimeNs:    endNs,
			Status:       status,
			Attributes:   attrs,
		})
	}
	return out, maxEnd
}

// MarshalOTLPJSON serializes the bundle as an OpenTelemetry ExportTraceServiceRequest JSON document.
func (b CampaignTraceBundle) MarshalOTLPJSON() ([]byte, error) {
	type otlpAnyValue struct {
		StringValue *string  `json:"stringValue,omitempty"`
		IntValue    *string  `json:"intValue,omitempty"`
		DoubleValue *float64 `json:"doubleValue,omitempty"`
		BoolValue   *bool    `json:"boolValue,omitempty"`
	}
	type otlpKV struct {
		Key   string       `json:"key"`
		Value otlpAnyValue `json:"value"`
	}
	toKVs := func(attrs map[string]any) []otlpKV {
		if len(attrs) == 0 {
			return nil
		}
		keys := make([]string, 0, len(attrs))
		for k := range attrs {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		out := make([]otlpKV, 0, len(keys))
		for _, k := range keys {
			switch v := attrs[k].(type) {
			case string:
				sv := v
				out = append(out, otlpKV{Key: k, Value: otlpAnyValue{StringValue: &sv}})
			case bool:
				bv := v
				out = append(out, otlpKV{Key: k, Value: otlpAnyValue{BoolValue: &bv}})
			case int:
				iv := fmt.Sprintf("%d", v)
				out = append(out, otlpKV{Key: k, Value: otlpAnyValue{IntValue: &iv}})
			case int64:
				iv := fmt.Sprintf("%d", v)
				out = append(out, otlpKV{Key: k, Value: otlpAnyValue{IntValue: &iv}})
			case float64:
				fv := v
				out = append(out, otlpKV{Key: k, Value: otlpAnyValue{DoubleValue: &fv}})
			default:
				sv := fmt.Sprint(v)
				out = append(out, otlpKV{Key: k, Value: otlpAnyValue{StringValue: &sv}})
			}
		}
		return out
	}

	type otlpStatus struct {
		Code int `json:"code"` // 1=OK, 2=ERROR
	}
	type otlpSpan struct {
		TraceID           string     `json:"traceId"`
		SpanID            string     `json:"spanId"`
		ParentSpanID      string     `json:"parentSpanId,omitempty"`
		Name              string     `json:"name"`
		Kind              int        `json:"kind"` // 1=INTERNAL
		StartTimeUnixNano string     `json:"startTimeUnixNano"`
		EndTimeUnixNano   string     `json:"endTimeUnixNano"`
		Attributes        []otlpKV   `json:"attributes,omitempty"`
		Status            otlpStatus `json:"status"`
	}
	spans := make([]otlpSpan, 0, len(b.Spans))
	for _, s := range b.Spans {
		code := 1
		if s.Status == "ERROR" {
			code = 2
		}
		spans = append(spans, otlpSpan{
			TraceID:           s.TraceID,
			SpanID:            s.SpanID,
			ParentSpanID:      s.ParentSpanID,
			Name:              s.Name,
			Kind:              1,
			StartTimeUnixNano: fmt.Sprintf("%d", s.StartTimeNs),
			EndTimeUnixNano:   fmt.Sprintf("%d", s.EndTimeNs),
			Attributes:        toKVs(s.Attributes),
			Status:            otlpStatus{Code: code},
		})
	}
	doc := map[string]any{
		"resourceSpans": []map[string]any{
			{
				"resource": map[string]any{
					"attributes": toKVs(map[string]any{
						"service.name":      "kernel-agent-rsi",
						"karsi.campaign_id": b.CampaignID,
					}),
				},
				"scopeSpans": []map[string]any{
					{
						"scope": map[string]any{"name": "kernel-agent-rsi"},
						"spans": spans,
					},
				},
			},
		},
	}
	return json.MarshalIndent(doc, "", "  ")
}

// MarshalChromeTraceJSON serializes the bundle as a Chrome / Perfetto traceEvents JSON document.
func (b CampaignTraceBundle) MarshalChromeTraceJSON() ([]byte, error) {
	catTID := map[string]int{
		"campaign":   1,
		"submission": 2,
		"scheduler":  3,
		"probe":      4,
		"gateway":    5,
	}
	var originNs int64
	if len(b.Spans) > 0 {
		originNs = b.Spans[0].StartTimeNs
		for _, s := range b.Spans[1:] {
			if s.StartTimeNs > 0 && (originNs == 0 || s.StartTimeNs < originNs) {
				originNs = s.StartTimeNs
			}
		}
	}
	events := make([]map[string]any, 0, len(b.Spans))
	for _, s := range b.Spans {
		tid := catTID[s.Category]
		if tid == 0 {
			tid = 9
		}
		tsUs := float64(s.StartTimeNs-originNs) / 1000.0
		durUs := float64(s.EndTimeNs-s.StartTimeNs) / 1000.0
		if durUs < 1.0 {
			durUs = 1.0
		}
		args := map[string]any{
			"trace_id":       s.TraceID,
			"span_id":        s.SpanID,
			"parent_span_id": s.ParentSpanID,
			"status":         s.Status,
		}
		for k, v := range s.Attributes {
			args[k] = v
		}
		events = append(events, map[string]any{
			"name": s.Name,
			"cat":  s.Category,
			"ph":   "X",
			"pid":  1,
			"tid":  tid,
			"ts":   tsUs,
			"dur":  durUs,
			"args": args,
		})
	}
	doc := map[string]any{
		"traceEvents": events,
		"meta": map[string]any{
			"campaign_id": b.CampaignID,
			"trace_id":    b.TraceID,
		},
	}
	return json.MarshalIndent(doc, "", "  ")
}
