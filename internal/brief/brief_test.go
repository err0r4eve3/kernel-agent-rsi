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
	repFull, err := Build(Config{
		MemoryStore:    st,
		KBStore:        kbs,
		Directive:      &Directive{ParentID: "it01", TargetCases: []int{2}, Family: "vec4-load"},
		ProfileSummary: "decode kernel memory_bandwidth_bound 82%",
		MaxBytes:       2000,
	})
	if err != nil {
		t.Fatalf("Build full: %v", err)
	}
	if !strings.Contains(repFull.Markdown, "diagnostic_guardrail:") {
		t.Fatalf("expected diagnostic_guardrail line in brief:\n%s", repFull.Markdown)
	}
}

func TestBuildBriefSkipKBAndStaticPrefixWithProfile(t *testing.T) {
	dir := t.TempDir()
	kbDir := filepath.Join(dir, "kb")
	_ = os.MkdirAll(kbDir, 0o755)
	_ = os.WriteFile(filepath.Join(kbDir, "mla.md"), []byte("# FlashMLA\ntiling memory bandwidth occupancy"), 0o644)
	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := Build(Config{
		KBStore:        kbs,
		SkipKB:         true,
		Directive:      &Directive{ParentID: "root", Family: "tiling"},
		ProfileSummary: "it01 (GAIN): -20%",
		Query:          "FlashMLA occupancy",
		MaxBytes:       2400,
	})
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if strings.Contains(rep.Markdown, "Reference Patterns (KB)") {
		t.Fatalf("expected SkipKB to omit duplicate KB section:\n%s", rep.Markdown)
	}
	if rep.KBHits != 0 {
		t.Fatalf("expected KBHits=0, got %d", rep.KBHits)
	}
}

func TestBuildInjectsHardwareKnowledgeBase(t *testing.T) {
	rep, err := Build(Config{
		HardwareSummary: "- ceiling.copy_bandwidth_gbps: 960 GB/s",
		Directive:       &Directive{ParentID: "root", Family: "tiling"},
		MaxBytes:        1200,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(rep.Markdown, "## Hardware Knowledge Base") {
		t.Fatalf("missing hardware section in brief:\n%s", rep.Markdown)
	}
}
