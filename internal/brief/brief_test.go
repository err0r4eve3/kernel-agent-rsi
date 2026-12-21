package brief

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/kb"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestBuildBriefEnforcesByteBudgetAndPriority(t *testing.T) {
	dir := t.TempDir()
	v, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	st, err := memory.Open(filepath.Join(dir, "mem"), v)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	_, _ = st.AppendEpisode(memory.EpisodeInput{
		ID: "ep-closed-1", Family: "unroll-8x", Cases: []string{"1"},
		Verdict: "REGRESSION", Summary: "unroll-8x regressed due to register spills",
	})
	_, _ = st.AppendEpisode(memory.EpisodeInput{
		ID: "ep-win-1", Family: "vec4-load", Cases: []string{"1"},
		Verdict: "GAIN", Summary: "vec4 load improved bandwidth utilization " + strings.Repeat("detail ", 80),
	})

	kbDir := filepath.Join(dir, "kb")
	_ = os.MkdirAll(kbDir, 0o755)
	_ = os.WriteFile(filepath.Join(kbDir, "mla.md"), []byte("# FlashMLA\n"+strings.Repeat("pattern ", 120)), 0o644)
	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatal(err)
	}

	rep, err := Build(Config{
		MemoryStore:    st,
		KBStore:        kbs,
		Portfolio:      &PortfolioView{BaselineTotalUs: 100, BestSingleTotalUs: 80, PortfolioTotalUs: 65, PortfolioSpeedup: 1.54, LaggingCases: []int{2, 3}},
		Directive:      &Directive{ParentID: "it01", TargetCases: []int{2}, Family: "vec4-load", Rationale: "decode memory bound"},
		ProfileSummary: "decode kernel memory_bandwidth_bound 82%",
		HeadroomLines:  []string{"case 2: measured 40us, ideal 20us (headroom 20us)"},
		FailureDigests: []string{"kernel.cu:12: error: undeclared identifier", "kernel.cu:44: error: missing semicolon"},
		MaxBytes:       900,
		AllowBatch:     2,
		AllowTuneSpace: true,
	})
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if rep.Bytes > 900 || len(rep.Markdown) > 900 {
		t.Fatalf("exceeded MaxBytes: %d", rep.Bytes)
	}
	if !rep.Truncated {
		t.Fatalf("expected truncation when optional sections exceed 1200 bytes")
	}
	if !strings.Contains(rep.Markdown, "CLOSED_REFUTED") || !strings.Contains(rep.Markdown, "Next Action") {
		t.Fatalf("high-priority guardrails or directive lost:\n%s", rep.Markdown)
	}
}
