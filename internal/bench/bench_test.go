package bench

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestBenchImportersAndAblationReport(t *testing.T) {
	tmp := t.TempDir()
	fiPath := filepath.Join(tmp, "trace.json")
	_ = os.WriteFile(fiPath, []byte(`{"definition":"dsa_decode","workloads":[{"uuid":"w1","axes":{"seq":4096}},{"uuid":"w2","axes":{"seq":8192}}]}`), 0o644)
	fi, err := ImportFlashInferTrace(fiPath)
	if err != nil || fi.CaseCount != 2 || fi.Workloads[0].UUID != "w1" {
		t.Fatalf("unexpected FlashInfer import: %+v err=%v", fi, err)
	}

	csvPath := filepath.Join(tmp, "ops.csv")
	_ = os.WriteFile(csvPath, []byte("name,duration_us,speedup_cap,launch_floor_us\nattn,60,4,5\nffn,38,2,5\nbias,2,4,5\n"), 0o644)
	ops, err := LoadAmdahlOps(csvPath)
	if err != nil || len(ops) != 3 {
		t.Fatalf("LoadAmdahlOps failed: %+v err=%v", ops, err)
	}

	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	ranked, err := c.AmdahlRank(ops)
	if err != nil || len(ranked.Ranked) != 3 || ranked.Ranked[0].Name != "attn" {
		t.Fatalf("AmdahlRank failed: %+v err=%v", ranked, err)
	}

	md, arms := buildAblationReport([]AblationArm{
		{Name: "bare", Points: []search.CostPoint{{ID: "a", Speedup: 1.2, TotalCostUSD: 1.0, Valid: true}}},
		{Name: "karsi", Points: []search.CostPoint{{ID: "b", Speedup: 1.5, TotalCostUSD: 1.0, Valid: true}}},
	})
	if len(arms) != 2 || arms[1].Pareto.ParetoLift <= arms[0].Pareto.ParetoLift || !strings.Contains(md, "Tool-Ablation") {
		t.Fatalf("unexpected ablation report: %s", md)
	}
}
