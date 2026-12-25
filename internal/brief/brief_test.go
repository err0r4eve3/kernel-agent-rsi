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
	prefix := buildImmutablePrefixWithOptions(kbs, ImmutablePrefixOptions{
		KBQuery:         "FlashMLA occupancy",
		BaselineProfile: "case 6: 500 GB/s (52% peak)",
		MaxBytes:        1600,
	})
	if !strings.Contains(prefix, "500 GB/s") || !strings.Contains(prefix, "mla") {
		t.Fatalf("expected baseline profile and KB card in static prefix:\n%s", prefix)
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

func TestBuildImmutablePrefixWithQueryHitsOperatorCard(t *testing.T) {
	dir := t.TempDir()
	kbDir := filepath.Join(dir, "kb")
	_ = os.MkdirAll(kbDir, 0o755)
	_ = os.WriteFile(filepath.Join(kbDir, "zoo-mla.md"), []byte("---\nid: zoo-mla\ntags: [mla, attention]\n---\n# MLA\nsplit kv dot product"), 0o644)
	_ = os.WriteFile(filepath.Join(kbDir, "zoo-conv.md"), []byte("---\nid: zoo-conv\ntags: [conv1d, causal]\n---\n# Conv1d\ndepthwise silu"), 0o644)
	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatal(err)
	}
	prefix := buildImmutablePrefixWithOptions(kbs, ImmutablePrefixOptions{
		BaselineProfile: "case 1: 100 GB/s",
		KBQuery:         "causal conv1d depthwise",
		MaxBytes:        3200,
	})
	if !strings.Contains(prefix, "zoo-conv") {
		t.Fatalf("expected zoo-conv card in immutable prefix:\n%s", prefix)
	}
}

func TestBuildImmutablePrefixWithOptionsFiltersBackends(t *testing.T) {
	dir := t.TempDir()
	kbDir := filepath.Join(dir, "kb")
	_ = os.MkdirAll(kbDir, 0o755)
	_ = os.WriteFile(filepath.Join(kbDir, "maca-x.md"), []byte("---\nid: maca-x\nbackend: maca\ntags: [triton, conv1d]\n---\n# MACA\nmaca specific"), 0o644)
	_ = os.WriteFile(filepath.Join(kbDir, "triton-conv.md"), []byte("---\nid: triton-conv\nbackend: triton\ntags: [triton, conv1d]\n---\n# Triton Conv1d\n"+strings.Repeat("keep this line ", 30)), 0o644)
	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatal(err)
	}
	prefix := buildImmutablePrefixWithOptions(kbs, ImmutablePrefixOptions{
		KBQuery:         "triton conv1d",
		ExcludeBackends: []string{"maca"},
		PreferBackends:  []string{"triton"},
		MaxBytes:        8192,
	})
	if strings.Contains(prefix, "maca-x") {
		t.Fatalf("expected maca-x excluded:\n%s", prefix)
	}
	if !strings.Contains(prefix, "triton-conv") || len(prefix) < 400 {
		t.Fatalf("expected full triton-conv card in prefix:\n%s", prefix)
	}
}

func TestBuildImmutablePrefixInjectsHardwareKnowledgeBaseAndCapsBytes(t *testing.T) {
	prefix := buildImmutablePrefixWithOptions(nil, ImmutablePrefixOptions{
		ArchSpecSummary:        "rx7900xtx-gfx1100",
		HardwareProfileSummary: "- profile: `rx7900xtx-gfx1100`\n- ceiling.copy_bandwidth_gbps: 960 GB/s (datasheet)\n- latency.l2_cycles: 195 cycles (microbench)",
		MaxBytes:               1400,
	})
	if !strings.Contains(prefix, "## Hardware Knowledge Base (Verified)") {
		t.Fatalf("missing hardware KB section:\n%s", prefix)
	}
	if !strings.Contains(prefix, "960 GB/s") || !strings.Contains(prefix, "195 cycles") {
		t.Fatalf("missing hardware metrics in prefix:\n%s", prefix)
	}
	if len(prefix) > 1400 {
		t.Fatalf("immutable prefix exceeded maxBytes: %d", len(prefix))
	}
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

func TestImmutablePrefixListsCardsThatDoNotFitAsIndexLines(t *testing.T) {
	kbDir := t.TempDir()
	for _, id := range []string{"triton-a", "triton-b"} {
		body := "---\nid: " + id + "\nbackend: triton\ntags: [conv1d]\n---\n# " + id + "\n" + strings.Repeat("conv1d detail ", 90)
		if err := os.WriteFile(filepath.Join(kbDir, id+".md"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	kbs, err := kb.Load(kbDir)
	if err != nil {
		t.Fatal(err)
	}
	opts := ImmutablePrefixOptions{KBQuery: "conv1d", ToolLoopMode: true, UseKBIndexCatalog: true, MaxBytes: 2400}
	prefix := buildImmutablePrefixWithOptions(kbs, opts)
	if len(prefix) > opts.MaxBytes {
		t.Fatalf("prefix is %d bytes, limit %d", len(prefix), opts.MaxBytes)
	}
	if !strings.Contains(prefix, "conv1d detail conv1d detail") {
		t.Fatalf("the first card must stay in full:\n%s", prefix)
	}
	if !strings.Contains(prefix, "kb_get(id)") || strings.Count(prefix, "- [triton-") != 1 {
		t.Fatalf("the second card must become one index line:\n%s", prefix)
	}
}
