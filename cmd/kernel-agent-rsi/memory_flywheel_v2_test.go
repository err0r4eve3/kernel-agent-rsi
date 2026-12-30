package main

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestMemoryFlywheelArchHoldoutAndCitationRatchet(t *testing.T) {
	t.Parallel()
	f := newCampaignFixture(t)
	memDir := filepath.Join(f.dir, "mymem")
	vc, err := verify.NewClient(f.verify)
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()
	ms, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	// Seed episodes & notes for: (1) good sm_89 note on another task, (2) same-task sm_89 note, (3) foreign gfx1100 note.
	for _, ep := range []memory.EpisodeInput{
		{ID: "ep-sm89-other", Family: "tiling", Verdict: "GAIN", Summary: "sm89 shared tile optimization", Metadata: map[string]string{memory.MetaArch: "sm_89", memory.MetaTask: "other_op"}},
		{ID: "ep-sm89-same", Family: "tiling", Verdict: "GAIN", Summary: "sm89 same task hint", Metadata: map[string]string{memory.MetaArch: "sm_89", memory.MetaTask: "base"}},
		{ID: "ep-gfx", Family: "tiling", Verdict: "GAIN", Summary: "gfx1100 wave32 tile optimization", Metadata: map[string]string{memory.MetaArch: "gfx1100", memory.MetaTask: "other_op"}},
	} {
		if _, err := ms.AppendEpisode(ep); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := ms.WriteNote("sm89-good", "---\nverified: 2026-12-29\narch: sm_89\nsources:\n  - ep-sm89-other\nsummary: Shared tile optimization on sm89\n---\n\n# SM89 Good Note\nUse shared tile optimization.\n", verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.WriteNote("sm89-same", "---\nverified: 2026-12-29\narch: sm_89\nsources:\n  - ep-sm89-same\nsummary: Same task secret\n---\n\n# SM89 Same Task\nShould be held out.\n", verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	if _, err := ms.WriteNote("gfx-other", "---\nverified: 2026-12-29\narch: gfx1100\nsources:\n  - ep-gfx\nsummary: Foreign gfx1100 optimization\n---\n\n# GFX1100 Note\nShould never leak to sm89.\n", verify.MemoryLintConfig{}); err != nil {
		t.Fatal(err)
	}
	if err := ms.SetPolicy(memory.Policy{NoteWriter: "dream"}); err != nil {
		t.Fatal(err)
	}
	_ = ms.Close()

	rawProf, err := os.ReadFile("../../hardware/profiles/nvidia-l4-sm89.json")
	if err != nil {
		t.Fatal(err)
	}
	var prof struct {
		ArchSpec json.RawMessage `json:"arch_spec"`
	}
	if err := json.Unmarshal(rawProf, &prof); err != nil {
		t.Fatal(err)
	}
	f.cfg = f.write("cli.json", `{"cases":[1,2],"timing_mode":"warm","paired_procs":4,"paired_samples":4,"flush_bytes":1024,"adaptive_t2":false,"memory_root":"mymem","kb_holdout_same_task":true,"arch_spec":`+string(prof.ArchSpec)+`}`)
	f.start()

	gpuLocks := "KARSI_GPU_LOCK_DIR=" + filepath.Join(f.dir, "gpu-locks")
	runCLI := func(args ...string) (string, error) {
		cmd := exec.Command(testCLIBin(t), args...)
		cmd.Dir = f.dir
		cmd.Env = append(os.Environ(), "KARSI_ROOT="+f.root, "KARSI_CAMPAIGN_ROOT="+f.root, gpuLocks)
		if f.verify != "" {
			cmd.Env = append(cmd.Env, "KARSI_VERIFY_BIN="+f.verify)
		}
		out, err := cmd.CombinedOutput()
		return string(out), err
	}

	// 1. First-screen campaign next exposes memory_routes filtered by arch & holdout, recording note_idx:.
	nextOut, err := runCLI("campaign", "next")
	if err != nil {
		t.Fatalf("campaign next failed: %v\n%s", err, nextOut)
	}
	if !strings.Contains(nextOut, "sm89-good") || strings.Contains(nextOut, "sm89-same") || strings.Contains(nextOut, "gfx-other") {
		t.Fatalf("unexpected memory_routes filtering in campaign next:\n%s", nextOut)
	}

	// 2. Real CLI memory ad-hoc works under note-writer=dream, inherits campaign arch, and is immediately recallable.
	adhocOut, err := runCLI("memory", "ad-hoc", "--slug", "cli-tip", "--summary", "CLI ad-hoc optimization tip", "--family", "tiling")
	if err != nil {
		t.Fatalf("memory ad-hoc failed: %v\n%s", err, adhocOut)
	}
	if !strings.Contains(adhocOut, `"arch": "sm_89"`) {
		t.Fatalf("expected ad-hoc note to inherit active campaign arch sm_89, got: %s", adhocOut)
	}
	var adhocParsed memory.AdHocNote
	if err := json.Unmarshal([]byte(adhocOut), &adhocParsed); err != nil || adhocParsed.EpisodeID == "" {
		t.Fatalf("parse ad-hoc JSON: %v (%s)", err, adhocOut)
	}
	adhocSearch, err := runCLI("memory", "recall", "--query", "CLI ad-hoc optimization tip")
	if err != nil || !strings.Contains(adhocSearch, adhocParsed.EpisodeID) {
		t.Fatalf("expected just-written ad-hoc note recallable in same campaign: err=%v out=%s", err, adhocSearch)
	}
	adhocRead, err := runCLI("memory", "recall", "--id", adhocParsed.EpisodeID, "--limit", "5")
	if err != nil || !strings.Contains(adhocRead, "CLI ad-hoc optimization tip") || !strings.Contains(adhocRead, `"end_line": 5`) {
		t.Fatalf("expected memory recall --id with explicit --limit 5 to succeed: err=%v out=%s", err, adhocRead)
	}

	// 3. Real MCP recall (search + progressive id read) enforces isolation, logs note:<slug> & usage_stats.json.
	srv := f.serve("--tools", "campaign")
	searchRes := callText(t, srv, "recall", map[string]any{"query": "tile optimization", "limit": 5})
	if !strings.Contains(searchRes, "sm89-good.md") || strings.Contains(searchRes, "gfx-other") || strings.Contains(searchRes, "sm89-same") {
		t.Fatalf("MCP recall isolation failed: %s", searchRes)
	}
	if !strings.Contains(searchRes, `"ref":"note:sm89-good"`) {
		t.Fatalf("a search hit must carry the reference to cite: %s", searchRes)
	}
	refsPath := filepath.Join(f.root, "c1", "active_context_refs.json")
	if raw, err := os.ReadFile(refsPath); err != nil || !strings.Contains(string(raw), `"note_hit:sm89-good"`) || strings.Contains(string(raw), `"note:sm89-good"`) {
		t.Fatalf("a search must record a hit and no read: %s err=%v", raw, err)
	}
	readRes := callText(t, srv, "recall", map[string]any{"id": "sm89-good.md", "line_offset": 1, "max_lines": 4})
	if !strings.Contains(searchRes, `"as_of":"2026-12-29"`) || !strings.Contains(readRes, `"as_of":"2026-12-29"`) {
		t.Fatalf("MCP recall lacks the evidence date: %s\n%s", searchRes, readRes)
	}
	if !strings.Contains(readRes, `"truncated":true`) || !strings.Contains(readRes, `"next_line_offset":5`) {
		t.Fatalf("MCP recall progressive ReadItem failed: %s", readRes)
	}
	if blocked := callText(t, srv, "recall", map[string]any{"id": "gfx-other.md"}); !strings.Contains(blocked, "blocked") {
		t.Fatalf("expected MCP recall(id=gfx-other.md) blocked cross-arch, got: %s", blocked)
	}
	if blocked := callText(t, srv, "recall", map[string]any{"id": "sm89-same.md"}); !strings.Contains(blocked, "blocked") {
		t.Fatalf("expected MCP recall(id=sm89-same.md) blocked by holdout, got: %s", blocked)
	}

	refsRaw, err := os.ReadFile(refsPath)
	if err != nil {
		t.Fatalf("expected active_context_refs.json: %v", err)
	}
	if !strings.Contains(string(refsRaw), "note_idx:sm89-good") || !strings.Contains(string(refsRaw), `"note:sm89-good"`) {
		t.Fatalf("expected note_idx and note refs in active_context_refs.json, got: %s", refsRaw)
	}

	ms2, err := memory.Open(memDir, vc)
	if err != nil {
		t.Fatal(err)
	}
	stats, err := ms2.UsageStats()
	_ = ms2.Close()
	if got := stats["note:sm89-good"]; err != nil || got.UsageCount != 1 || got.ExposureCount != 1 {
		t.Fatalf("expected one read and one search hit for note:sm89-good, got %+v err=%v", stats, err)
	}

	// 4. Real CLI memory recall matches MCP isolation and blocks cross-arch/holdout direct id read.
	cliRecallOut, err := runCLI("memory", "recall", "--query", "tile optimization")
	if err != nil {
		t.Fatalf("cli memory recall failed: %v\n%s", err, cliRecallOut)
	}
	if !strings.Contains(cliRecallOut, "sm89-good.md") || strings.Contains(cliRecallOut, "gfx-other") || strings.Contains(cliRecallOut, "sm89-same") {
		t.Fatalf("cli memory recall isolation failed: %s", cliRecallOut)
	}
	if out, err := runCLI("memory", "recall", "--id", "sm89-same.md"); err == nil || !strings.Contains(out, "blocked") {
		t.Fatalf("expected cli memory recall --id sm89-same.md blocked, err=%v out=%s", err, out)
	}

	// 4b. CLI memory ad-hoc inside active campaign tags canonical task name (recallable within c1, withheld from c2),
	// and having 2 active holdout campaigns fails closed when KARSI_CAMPAIGN is unset.
	adHocSameOut, err := runCLI("memory", "ad-hoc", "--slug", "same-task-adhoc", "--family", "tiling", "--summary", "unique_same_task_adhoc_token lesson")
	if err != nil {
		t.Fatalf("cli memory ad-hoc inside campaign failed: %v\n%s", err, adHocSameOut)
	}
	inC1Recall, err := runCLI("memory", "recall", "--query", "unique_same_task_adhoc_token")
	if err != nil || !strings.Contains(inC1Recall, "unique_same_task_adhoc_token") {
		t.Fatalf("expected active-campaign ad-hoc note recallable within owning campaign c1, err=%v out=%s", err, inC1Recall)
	}
	basePath := f.write("base.c", kernelSource(100, ""))
	if out, err := runCLI("campaign", "start", "--campaign", "c2", "--baseline", basePath, "--adapter-spec", f.spec, "--config", f.cfg); err != nil {
		t.Fatalf("start second campaign c2: %v\n%s", err, out)
	}
	if out, err := runCLI("memory", "recall", "--query", "tile optimization"); err == nil || !strings.Contains(out, "KARSI_CAMPAIGN") {
		t.Fatalf("expected unscoped memory recall with 2 active holdout campaigns to fail closed, err=%v out=%s", err, out)
	}
	cmdC2 := exec.Command(testCLIBin(t), "memory", "recall", "--query", "unique_same_task_adhoc_token")
	cmdC2.Dir = f.dir
	cmdC2.Env = append(os.Environ(), "KARSI_ROOT="+f.root, "KARSI_CAMPAIGN_ROOT="+f.root, "KARSI_CAMPAIGN=c2", gpuLocks)
	if f.verify != "" {
		cmdC2.Env = append(cmdC2.Env, "KARSI_VERIFY_BIN="+f.verify)
	}
	if outC2, err := cmdC2.CombinedOutput(); err != nil || strings.Contains(string(outC2), "unique_same_task_adhoc_token") {
		t.Fatalf("expected c1 ad-hoc note withheld from sibling same-task campaign c2: err=%v out=%s", err, string(outC2))
	}
	if out, err := runCLI("campaign", "finish", "--campaign", "c2", "--abandon"); err != nil {
		t.Fatalf("abandon c2: %v\n%s", err, out)
	}

	// 5. Simulate ratchet eviction of note:sm89-good -> next recall & campaign next routes drop it.
	rsiDir := store.RSIDir(f.root)
	if err := os.MkdirAll(rsiDir, 0o755); err != nil {
		t.Fatal(err)
	}
	evBytes, _ := json.Marshal([]rsi.RatchetItem{{ID: "note:sm89-good", Trials: 20, Passes: 0}})
	if err := os.WriteFile(store.RatchetEvictedPath(rsiDir), evBytes, 0o644); err != nil {
		t.Fatal(err)
	}
	afterEvictMCP := callText(t, srv, "recall", map[string]any{"query": "tile optimization", "limit": 5})
	if strings.Contains(afterEvictMCP, "sm89-good.md") {
		t.Fatalf("evicted note:sm89-good still returned by MCP recall: %s", afterEvictMCP)
	}
	afterEvictCLI, err := runCLI("campaign", "next")
	if err != nil {
		t.Fatalf("campaign next after eviction failed: %v\n%s", err, afterEvictCLI)
	}
	if strings.Contains(afterEvictCLI, "sm89-good") {
		t.Fatalf("evicted note:sm89-good still exposed in campaign next memory_routes:\n%s", afterEvictCLI)
	}
	// Verify DB openable and untouched schema version.
	db, err := store.OpenReadOnly(store.CampaignsDBPath(f.root))
	if err != nil {
		t.Fatal(err)
	}
	_ = db.Close()
}
