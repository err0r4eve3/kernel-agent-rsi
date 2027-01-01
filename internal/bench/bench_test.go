package bench

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestBenchImporters(t *testing.T) {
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

}

func TestBenchImportersNameTheBadLine(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	file := func(name, text string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	if sum, err := ImportFlashInferTrace(file("empty.json", `{"definition":"dsa_decode","workloads":[]}`)); err == nil && sum.CaseCount != 0 {
		t.Errorf("a trace without workloads became %d cases: %+v", sum.CaseCount, sum)
	}
	good := `{"uuid":"w1","definition":"d"}` + "\n"
	if sum, err := ImportFlashInferTrace(file("good.jsonl", good+`{"uuid":"w2"}`)); err != nil || sum.CaseCount != 2 {
		t.Errorf("good trace: %+v, %v", sum, err)
	}
	for name, line := range map[string]string{"broken": `{"uuid":"w2"`, "anonymous": `{"axes":{"seq":1}}`} {
		if _, err := ImportFlashInferTrace(file(name+".jsonl", good+line)); err == nil || !strings.Contains(err.Error(), name+".jsonl:2") {
			t.Errorf("%s line: err = %v", name, err)
		}
	}
	header := "name,duration_us,speedup_cap,launch_floor_us\n"
	if ops, err := LoadAmdahlOps(file("ok.csv", header+"attn,60,,5\n")); err != nil || ops[0].SpeedupCap != nil || *ops[0].LaunchFloorUs != 5 {
		t.Errorf("optional columns: %+v, %v", ops, err)
	}
	for name, row := range map[string]string{"speedup_cap": "attn,60,4x,5", "launch_floor_us": "attn,60,4,5us", "duration_us": "attn,sixty,4,5"} {
		if _, err := LoadAmdahlOps(file(name+".csv", header+"ffn,38,2,5\n"+row+"\n")); err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}
