package store

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTraceparentAndBuildCampaignTraceOTLPChrome(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	ctx, rootSpan := WithCampaignSpan(ctx, "camp-trace-1", "root")
	tp := FormatTraceparent(rootSpan)
	parsed, ok := ParseTraceparent(tp)
	if !ok || parsed.TraceID != rootSpan.TraceID || parsed.SpanID != rootSpan.SpanID {
		t.Fatalf("traceparent roundtrip failed: hdr=%q parsed=%+v ok=%v", tp, parsed, ok)
	}
	if _, ok := ParseTraceparent("bad-header"); ok {
		t.Fatalf("expected invalid traceparent rejected")
	}

	_, child := StartChildSpan(ctx, "camp-trace-1")
	if child.TraceID != rootSpan.TraceID || child.ParentSpanID != rootSpan.SpanID {
		t.Fatalf("child span did not inherit parent: root=%+v child=%+v", rootSpan, child)
	}

	db, err := Open(":memory:")
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer db.Close()

	if err := db.CreateCampaign(ctx, Campaign{ID: "camp-trace-1", Name: "demo", State: "active"}); err != nil {
		t.Fatal(err)
	}
	if err := db.CreateCampaignContract(ctx, CampaignContract{CampaignID: "camp-trace-1", ConfigJSON: "{}", BaselineSHA256: "abc"}); err != nil {
		t.Fatal(err)
	}
	if _, _, err := db.ReserveSubmission(ctx, Submission{
		ID:           "camp-trace-1-s0001",
		CampaignID:   "camp-trace-1",
		DedupKey:     "k1",
		Purpose:      "score",
		SourceSHA256: "sha1",
		CasesJSON:    "[1]",
		GPUMillis:    120,
	}); err != nil {
		t.Fatal(err)
	}
	if err := db.UpsertSchedulerJob(ctx, SchedulerJob{
		JobID:           "camp-trace-1-s0001-profile-1",
		CampaignID:      "camp-trace-1",
		Kind:            "profile",
		Slot:            "slot-0",
		State:           "SUCCEEDED",
		PreflightStatus: "pass",
		DurationMs:      350,
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := db.RecordProbeEvent(ctx, ProbeEvent{
		CampaignID:   "camp-trace-1",
		SubmissionID: "camp-trace-1-s0001",
		ProbeID:      "prof-nsys",
		Kind:         "profiler",
		Status:       "pass",
		Coverage:     "partial",
		ArtifactRef:  "prof-ep-1",
		DurationMs:   300,
		Metrics: map[string]any{
			"trace_id":           rootSpan.TraceID,
			"primary_kernel":     "attn_fwd",
			"primary_bottleneck": "memory_bandwidth_bound",
		},
	}); err != nil {
		t.Fatal(err)
	}

	gwPath := filepath.Join(t.TempDir(), "gateway_audit.jsonl")
	gwLine := `{"timestamp":"2026-12-26T10:00:01Z","campaign_id":"camp-trace-1","trace_id":"` + rootSpan.TraceID + `","span_id":"0123456789abcdef","method":"POST","path":"/v1/messages","status":200,"routed_model":"fast-model","duration_ms":420}` + "\n"
	if err := os.WriteFile(gwPath, []byte(gwLine), 0o644); err != nil {
		t.Fatal(err)
	}

	bundle, err := db.BuildCampaignTrace(ctx, "camp-trace-1", gwPath)
	if err != nil {
		t.Fatalf("BuildCampaignTrace: %v", err)
	}
	if bundle.Summary.TotalSpans != 5 || bundle.Summary.ExemplarCount != 1 || bundle.Summary.GatewaySpans != 1 {
		t.Fatalf("unexpected trace summary: %+v", bundle.Summary)
	}

	// Also verify zero dangling parentSpanId across all spans, including a job-parented probe event.
	_, jobSpan := StartJobSpan(ctx, "camp-trace-1", "camp-trace-1-s0001-profile-1")
	if _, err := db.RecordProbeEvent(ctx, ProbeEvent{
		CampaignID: "camp-trace-1",
		ProbeID:    "prof-baseline",
		Kind:       "profiler",
		Status:     "pass",
		Coverage:   "partial",
		Metrics: map[string]any{
			"trace_id":       jobSpan.TraceID,
			"parent_span_id": jobSpan.SpanID,
		},
	}); err != nil {
		t.Fatal(err)
	}
	bundle, err = db.BuildCampaignTrace(ctx, "camp-trace-1", gwPath)
	if err != nil {
		t.Fatalf("BuildCampaignTrace: %v", err)
	}
	spanIDs := make(map[string]bool, len(bundle.Spans))
	for _, s := range bundle.Spans {
		spanIDs[s.SpanID] = true
	}
	sawProfBaseline := false
	for _, s := range bundle.Spans {
		if s.ParentSpanID != "" && !spanIDs[s.ParentSpanID] {
			t.Fatalf("dangling parentSpanId %q on span %q", s.ParentSpanID, s.Name)
		}
		if s.Name == "probe.profiler.prof-baseline" {
			sawProfBaseline = true
			if s.ParentSpanID != jobSpan.SpanID {
				t.Fatalf("probe.profiler.prof-baseline parent=%q, want jobSpan=%q", s.ParentSpanID, jobSpan.SpanID)
			}
			if s.TraceID != jobSpan.TraceID {
				t.Fatalf("probe.profiler.prof-baseline trace=%q, want jobSpan trace=%q", s.TraceID, jobSpan.TraceID)
			}
		}
	}
	if !sawProfBaseline {
		t.Fatalf("expected probe.profiler.prof-baseline span in bundle, got %d spans", len(bundle.Spans))
	}
	if !spanIDs[jobSpan.SpanID] {
		t.Fatalf("expected job parent span %q present in bundle", jobSpan.SpanID)
	}

	otlp, err := bundle.MarshalOTLPJSON()
	if err != nil {
		t.Fatalf("MarshalOTLPJSON: %v", err)
	}
	if !strings.Contains(string(otlp), `"resourceSpans"`) || !strings.Contains(string(otlp), `"karsi.artifact_ref"`) {
		t.Fatalf("OTLP JSON missing expected fields:\n%s", otlp)
	}
	var otlpDoc map[string]any
	if err := json.Unmarshal(otlp, &otlpDoc); err != nil {
		t.Fatalf("invalid OTLP JSON: %v", err)
	}

	chrome, err := bundle.MarshalChromeTraceJSON()
	if err != nil {
		t.Fatalf("MarshalChromeTraceJSON: %v", err)
	}
	if !strings.Contains(string(chrome), `"traceEvents"`) || !strings.Contains(string(chrome), `"gateway.llm"`) {
		t.Fatalf("Chrome trace JSON missing expected events:\n%s", chrome)
	}
}

// A trace with missing spans looks like a short campaign, so the export must hold every row or fail.
func TestCampaignTraceIsCompleteOrFails(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, Campaign{ID: "long"}); err != nil {
		t.Fatal(err)
	}
	const rows = 520
	if _, err := db.Raw().Exec(`WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?)
		INSERT INTO scheduler_jobs (job_id, campaign_id, kind, slot, state, preflight_status, error_text, duration_ms, created_at, updated_at)
		SELECT 'j' || i, 'long', 'gpu', '', 'SUCCEEDED', 'pass', '', 1, '2026-12-31T00:00:00Z', '2026-12-31T00:00:00Z' FROM n`, rows); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Raw().Exec(`WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < ?)
		INSERT INTO probe_events (campaign_id, probe_id, kind, status, coverage, metrics_json, reasons_json, artifact_ref, duration_ms, created_at)
		SELECT 'long', 'p', 'gpu', 'pass', 'complete', '{}', '[]', '', 1, '2026-12-31T00:00:00Z' FROM n`, rows); err != nil {
		t.Fatal(err)
	}
	b, err := db.BuildCampaignTrace(ctx, "long")
	if err != nil || b.Summary.SchedulerSpans != rows || b.Summary.ProbeSpans != rows {
		t.Fatalf("want %d job and probe spans, got %+v (err %v)", rows, b.Summary, err)
	}
	if _, err := db.Raw().Exec(`ALTER TABLE scheduler_jobs RENAME COLUMN slot TO damaged`); err != nil {
		t.Fatal(err)
	}
	if _, err := db.BuildCampaignTrace(ctx, "long"); err == nil {
		t.Fatal("an unreadable job table gave a trace without an error")
	}
}

// A gateway log that cannot be read must not give a trace without model requests, and a long line hides no other.
func TestCampaignTraceReadsTheWholeGatewayLog(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	db, err := Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	if err := db.CreateCampaign(ctx, Campaign{ID: "c"}); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	row := `{"timestamp":"2026-12-31T00:00:01Z","campaign_id":"c","path":"/v1","status":200}` + "\n"
	log := filepath.Join(dir, "gateway_audit.jsonl")
	if err := os.WriteFile(log, []byte(row+`{"reason":"`+strings.Repeat("x", 2<<20)+`"}`+"\n"+row), 0o644); err != nil {
		t.Fatal(err)
	}
	if b, err := db.BuildCampaignTrace(ctx, "c", log, filepath.Join(dir, "absent.jsonl")); err != nil || b.Summary.GatewaySpans < 2 {
		t.Fatalf("want both requests, got %+v (err %v)", b.Summary, err)
	}
	if _, err := db.BuildCampaignTrace(ctx, "c", dir); err == nil {
		t.Fatal("an unreadable gateway log gave a trace without an error")
	}
}
