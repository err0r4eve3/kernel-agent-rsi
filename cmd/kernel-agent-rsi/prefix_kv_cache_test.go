package main

import (
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/harness"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/search"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/session"
)

func commonPrefixLen(a, b string) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func TestMultiStartAndParallelWorkersShareStaticKVCachePrefix(t *testing.T) {
	ws1 := t.TempDir()
	ws2 := t.TempDir()
	refSrc := strings.Repeat("def kernel_step(q, kv, out):\n    return out\n", 45)
	refPath := filepath.Join(t.TempDir(), "baseline.py")
	if err := os.WriteFile(refPath, []byte(refSrc), 0o644); err != nil {
		t.Fatal(err)
	}
	st1 := session.PrestageWorkspaceBaseline(ws1, refPath)
	st2 := session.PrestageWorkspaceBaseline(ws2, refPath)

	view := search.CampaignNextView{
		Campaign:        "mla-paged-decode",
		Arch:            "rx7900xtx-gfx1100",
		ObjectiveMode:   "geomean",
		HardwareFacts:   []string{"RX 7900 XTX 96 CUs, Wave32, 96 MiB Infinity Cache, 960 GB/s DRAM"},
		BaselineProfile: "case 1: median 312.4us warm, ~18.2MB min traffic, 58 GB/s (6% of 960 GB/s peak)",
		Headroom:        []string{"case 1..6: DRAM bandwidth ceiling ~19.0us (current 312.4us)"},
		Workloads:       []string{"case 1: batch=64 kv_len=1024 heads=16 d=512", "case 2: batch=64 kv_len=4096 heads=16 d=512"},
		T0Redlines:      []string{"KP01 banned imports", "KP21 no host torch.matmul delegation"},
		Parent:          search.CampaignParent{ID: "root", SourcePath: refPath},
	}

	snap1, _ := session.BuildWorkerSessionSnapshot(ws1, view, st1, 0, 1, nil, "", "Split-KV two-stage reduction")
	snap2, _ := session.BuildWorkerSessionSnapshot(ws2, view, st2, 0, 1, nil, "", "Persistent tile work-stealing")
	l1 := &session.Launcher{
		Service:  &search.CampaignService{Root: "/tmp/karsi", WorkerCmd: []string{"/bin/karsi"}},
		Campaign: "mla-start-1",
		Snapshot: snap1,
	}
	l2 := &session.Launcher{
		Service:  &search.CampaignService{Root: "/tmp/karsi", WorkerCmd: []string{"/bin/karsi"}},
		Campaign: "mla-start-2",
		Snapshot: snap2,
	}
	p1 := l1.Prompt()
	p2 := l2.Prompt()

	sharedMultiStart := commonPrefixLen(p1, p2)
	ratioMultiStart := float64(sharedMultiStart) / float64(min(len(p1), len(p2)))
	if ratioMultiStart < 0.90 {
		t.Fatalf("expected full multi-start Turn-1 prompts to share >=90%% static KV-cache prefix, got %.1f%% (shared=%d len=%d)",
			ratioMultiStart*100, sharedMultiStart, min(len(p1), len(p2)))
	}

	// Same-campaign parallel bucket specialists share >=92% of full Turn-1 prompt!
	tree := harness.Tree{"campaign_prompt.md": harness.DefaultCampaignPromptTemplate}
	shSnap1, _ := session.BuildWorkerSessionSnapshot(ws1, view, st1, 1, 2, []int{1, 2, 3}, "short-kv")
	shSnap2, _ := session.BuildWorkerSessionSnapshot(ws2, view, st2, 2, 2, []int{4, 5, 6}, "long-kv")
	basePrompt := harness.RenderCampaignPrompt(tree, harness.PromptRenderOptions{
		CampaignID: "mla-sharded",
		WorkerBin:  "/bin/karsi",
		Root:       "/tmp/karsi",
	})
	b1 := session.AssembleWorkerPrompt(basePrompt, shSnap1)
	b2 := session.AssembleWorkerPrompt(basePrompt, shSnap2)
	bRatio := float64(commonPrefixLen(b1, b2)) / float64(min(len(b1), len(b2)))
	if bRatio < 0.92 {
		t.Fatalf("expected sharded workers to share >=92%% full Turn-1 prompt prefix, got %.1f%%", bRatio*100)
	}
}

func TestPrefixLeadWriterWaitsForFirstModelResponseOnJSONStreams(t *testing.T) {
	f, err := os.Create(filepath.Join(t.TempDir(), "lead-json.log"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	done := make(chan struct{})
	var once sync.Once
	w := &session.PrefixLeadWriter{Dst: f, Once: &once, Done: done, Threshold: 64, AwaitModelEvent: true}

	// Claude CLI emits a >300-byte system init banner BEFORE warming the upstream KV cache.
	initBanner := `{"type":"system","subtype":"init","session_id":"abc","tools":["Read","Edit","Write","mcp__kernel-agent-rsi__campaign_submit"],"model":"glm-5.3"}` + "\n"
	_, _ = w.Write([]byte(initBanner))
	_, _ = w.Write([]byte(`{"type":"thread.started"}` + "\n" + `{"type":"turn.started"}` + "\n"))
	select {
	case <-done:
		t.Fatal("session.PrefixLeadWriter released followers prematurely on CLI init/startup banner before first model response")
	default:
	}

	// Split `"type":"assistant"` across two Write calls to verify rolling tail boundary handling.
	_, _ = w.Write([]byte(`{"type":"assis`))
	select {
	case <-done:
		t.Fatal("session.PrefixLeadWriter closed before complete assistant marker")
	default:
	}
	_, _ = w.Write([]byte(`tant","message":{"content":[{"type":"thinking","thinking":"analyzing roofline"}]}}` + "\n"))
	select {
	case <-done:
	default:
		t.Fatal("session.PrefixLeadWriter failed to release followers when lead emitted first assistant event")
	}
}
