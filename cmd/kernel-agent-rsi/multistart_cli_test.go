package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestCampaignStartExtendsActiveBudgetAndMultiStartRun(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	base := f.write("base.c", kernelSource(100, ""))
	cfgPath := f.write("opt.json", `{"control_path":`+jsonQuote(base)+`,"cases":[1,2],"timing_mode":"warm","paired_procs":4,"paired_samples":4,"flush_bytes":1024,"adaptive_t2":false,"memory_root":"none","arch_spec":{"name":"cpu-test"},"multi_start":{"starts":2}}`)

	if out, err := f.command("campaign", "start", "--root", f.root, "--campaign", "ms-cli",
		"--adapter-spec", f.spec, "--config", cfgPath,
		"--max-submissions", "4", "--max-wall-seconds", "120").CombinedOutput(); err != nil {
		t.Fatalf("campaign start: %v\n%s", err, out)
	}

	// Extending active campaign budget in place via campaign start (no new CLI flags/subcommands).
	extOut, err := f.command("campaign", "start", "--root", f.root, "--campaign", "ms-cli",
		"--max-submissions", "6", "--max-wall-seconds", "240").CombinedOutput()
	if err != nil {
		t.Fatalf("campaign start extend: %v\n%s", err, extOut)
	}
	var view struct {
		Budget struct {
			MaxSubmissions int64 `json:"max_submissions"`
			MaxWallSeconds int64 `json:"max_wall_seconds"`
		} `json:"budget"`
	}
	if err := json.Unmarshal(extOut, &view); err != nil || view.Budget.MaxSubmissions != 6 || view.Budget.MaxWallSeconds != 240 {
		t.Fatalf("expected extended budget 6/240, got err=%v out=%s", err, extOut)
	}

	// Custom agent writes distinct candidate latencies in start-1 vs start-2 and submits once per session.
	agentScript := f.write("agent.sh", `#!/bin/sh
set -e
ws="$1"
case "$ws" in
  *start-2*)
    camp="ms-cli-s2"
    cat > "$ws/cand.c" <<'EOF'
static const int latency_us = 35;
int kernel_run(int a) {
    return a + latency_us;
}
EOF
    ;;
  *)
    camp="ms-cli"
    cat > "$ws/cand.c" <<'EOF'
static const int latency_us = 70;
int kernel_run(int a) {
    return a + latency_us;
}
EOF
    ;;
esac
`+f.bin+` campaign submit --root `+f.root+` --campaign "$camp" --path "$ws/cand.c" --parent root --purpose score --family tiling --wait >/dev/null
`)

	runOut, err := f.command("campaign", "run", "--root", f.root, "--campaign", "ms-cli",
		"--workspace", filepath.Join(f.dir, "ms-ws"), "--max-sessions", "1",
		"--agent", "custom", "--", agentScript, "{workspace}").CombinedOutput()
	if err != nil {
		t.Fatalf("campaign run multi-start: %v\n%s", err, runOut)
	}
	if !strings.Contains(string(runOut), `"state": "closed"`) && !strings.Contains(string(runOut), "still active") {
		t.Fatalf("expected closed report JSON or resumable active note from multi-start run, got:\n%s", runOut)
	}
	if _, err := os.Stat(filepath.Join(f.root, "ms-cli", "multi_start_plan.json")); err != nil {
		t.Fatalf("expected multi_start_plan.json persisted: %v", err)
	}
	db, err := store.OpenReadOnly(filepath.Join(f.root, "campaigns.db"))
	if err != nil {
		t.Fatalf("open campaigns.db: %v", err)
	}
	defer db.Close()
	for _, cid := range []string{"ms-cli", "ms-cli-s2"} {
		subs, err := db.ListSubmissions(context.Background(), cid, "")
		if err != nil {
			t.Fatalf("ListSubmissions(%s): %v", cid, err)
		}
		done := 0
		for _, s := range subs {
			if s.State == store.SubmissionDone {
				done++
			}
		}
		if done == 0 {
			t.Fatalf("expected at least 1 finished submission in multi-start campaign %s, got %+v", cid, subs)
		}
	}
}

func jsonQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
