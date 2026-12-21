package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestRenderWatchSnapshotAllPanels(t *testing.T) {
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "watch.sqlite")
	db, err := store.Open(dbPath)
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	ctx := context.Background()
	if err := db.EnsureCampaign(ctx, "camp-mla", "MLA Campaign"); err != nil {
		t.Fatalf("EnsureCampaign: %v", err)
	}
	rt := gateway.NewRuntimeManager(db)
	if _, err := rt.CreateTask(ctx, gateway.TaskSpec{
		ID:          "task-01",
		CampaignID:  "camp-mla",
		Model:       gateway.ModelSpec{Name: "glm", Provider: "litellm", ModelID: "glm-5.3"},
		GatewayName: "unified-l2",
	}); err != nil {
		t.Fatalf("CreateTask: %v", err)
	}
	if _, err := db.RecordProbeEvent(ctx, store.ProbeEvent{
		ProbeID:  "host",
		Kind:     "host",
		Status:   "pass",
		Coverage: "complete",
	}); err != nil {
		t.Fatalf("RecordProbeEvent: %v", err)
	}
	if err := db.UpsertSchedulerJob(ctx, store.SchedulerJob{
		JobID:      "job-01",
		CampaignID: "camp-mla",
		Kind:       "gpu",
		Slot:       "slot-0",
		State:      "SUCCEEDED",
	}); err != nil {
		t.Fatalf("UpsertSchedulerJob: %v", err)
	}
	_ = db.Close()

	queuePath := filepath.Join(dir, "queue.json")
	_ = os.WriteFile(queuePath, []byte(`[{"id":"H1","title":"warp64 butterfly","family":"warp64","status":"active","attempts":1,"max_attempts":4},{"id":"H2","title":"vec4 load","family":"load-width","status":"pending"}]`), 0o644)

	sumPath := filepath.Join(dir, "optimize-summary.json")
	_ = os.WriteFile(sumPath, []byte(`{"strategy":"map-elites","iterations_run":6,"repair_tries":2,"duplicates_skipped":1,"best":{"id":"it04-r0","family":"split-kv","speedup_pct":18.5,"verdict":"GAIN"},"portfolio":{"portfolio_speedup":1.24},"telemetry":{"llm_calls":8,"mean_tokens_per_sec":42.5,"prefix_cache_hit_pct":87.2,"zero_llm_evals":5,"crossover_wins":1}}`), 0o644)

	guardPath := filepath.Join(dir, "guard.jsonl")
	_ = os.WriteFile(guardPath, []byte("{\"card\":\"H1\",\"iteration\":1,\"repair\":0}\n{\"card\":\"H1\",\"iteration\":2,\"repair\":1,\"violations\":[\"protected region\"]}\n"), 0o644)

	out, err := RenderWatchSnapshot(WatchOptions{
		DBPath:       dbPath,
		QueuePath:    queuePath,
		SummaryPath:  sumPath,
		GuardLogPath: guardPath,
		Once:         true,
	})
	if err != nil {
		t.Fatalf("RenderWatchSnapshot: %v", err)
	}
	for _, want := range []string{
		"camp-mla", "glm-5.3", "unified-l2",
		"prefix_cache=87.2%", "it04-r0",
		"active: H1 (1/4)", "passed=1 rejected=1", "protected region",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("watch snapshot missing %q:\n%s", want, out)
		}
	}
}
