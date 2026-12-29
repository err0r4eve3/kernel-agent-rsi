package rsi

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

// TestGatesRejectEmptyAndPartialEvidence verifies the absence-as-pass class invariant across
// L0 memory/retro lints, RunGate's no_memory control arm, zero-byte ByteFloor, and pure-compute Roofline.
func TestGatesRejectEmptyAndPartialEvidence(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// 1. ML01 must fail when CheckKnownEpisodes is true even if KnownEpisodeIDs is empty.
	note := "---\ntitle: test\nsources: [ep-ghost]\n---\nBody line.\n"
	ml01Rep, err := vc.LintMemory(note, verify.MemoryLintConfig{
		CheckKnownEpisodes: true,
		KnownEpisodeIDs:    nil,
	})
	if err != nil {
		t.Fatalf("LintMemory ML01: %v", err)
	}
	if ml01Rep.Passed || !hasLintRule(ml01Rep, "ML01") {
		t.Fatalf("expected ML01 failure for empty known episodes, got %+v", ml01Rep)
	}

	// 2. ML09 must fail on dead links in L0 index even when ExistingNoteFiles is empty.
	indexMD := "# Index\n- [dead](notes/missing.md)\n"
	ml09Rep, err := vc.LintMemory(indexMD, verify.MemoryLintConfig{
		IsL0Index:         true,
		ExistingNoteFiles: nil,
	})
	if err != nil {
		t.Fatalf("LintMemory ML09: %v", err)
	}
	if ml09Rep.Passed || !hasLintRule(ml09Rep, "ML09") {
		t.Fatalf("expected ML09 failure for empty notes dir, got %+v", ml09Rep)
	}

	// 3. RL06 must fail when layered_actions is missing or null in strict retro JSON.
	rl06Rep, err := vc.LintRetro(`{"schema":"karsi-retro/v1"}`, verify.RetroLintConfig{RequireStrictLayers: true})
	if err != nil {
		t.Fatalf("LintRetro RL06: %v", err)
	}
	if rl06Rep.Passed || !hasLintRule(rl06Rep, "RL06") {
		t.Fatalf("expected RL06 failure when layered_actions missing, got %+v", rl06Rep)
	}

	// 4. RunGate must reject vacuous Excludes-only replay cases via the no_memory control arm.
	st, err := memory.Open(filepath.Join(t.TempDir(), "mem"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	if _, err := st.AppendEpisode(memory.EpisodeInput{ID: "ep-1", Family: "vec4", Verdict: "GAIN", Summary: "vec4 coalescing"}); err != nil {
		t.Fatal(err)
	}
	dr, err := Dream(st, "vacuous-run", DeterministicSynthesizer)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := RunGate(st, GateConfig{
		RunID:               dr.RunID,
		StagingDir:          dr.StagingDir,
		RequireNoMemoryFail: true,
		StrictSources:       true,
		Cases: []ReplayCase{
			{ID: "vacuous-excludes-only", Query: "vec4", Excludes: "nonexistent_token"},
		},
	})
	if err != nil {
		t.Fatalf("RunGate: %v", err)
	}
	if rec.Passed || rec.InvalidCases == 0 {
		t.Fatalf("expected vacuous Excludes-only case to be rejected by no_memory arm, got %+v", rec)
	}

	// 5. ByteFloor on zero bytes must never produce NaN/Inf.
	bf, err := vc.ByteFloor(10.0, 0, 2000.0, 2.0, 0.05)
	if err != nil {
		t.Fatalf("ByteFloor zero bytes: %v", err)
	}
	if math.IsNaN(bf.FloorUs) || math.IsInf(bf.FloorUs, 0) || math.IsNaN(bf.RatioToFloor) || math.IsInf(bf.RatioToFloor, 0) || bf.TransferUs != 0 {
		t.Fatalf("expected finite zero-transfer ByteFloor, got %+v", bf)
	}

	// 6. Roofline on pure-compute (flops > 0, bytes == 0) must produce a finite compute bound and pass plausible latency.
	rf, err := vc.Roofline(20000.0, 1e12, 0.0, 1e5, 2000.0, 1.0)
	if err != nil {
		t.Fatalf("Roofline pure compute: %v", err)
	}
	if rf.Suspicious || math.IsNaN(rf.IdealUs) || math.IsInf(rf.IdealUs, 0) || rf.ComputeUs <= 0 || rf.MemoryUs != 0 {
		t.Fatalf("expected plausible positive compute-bound roofline, got %+v", rf)
	}
}

func hasLintRule(rep verify.LintReport, rule string) bool {
	for _, d := range rep.Diagnostics {
		if strings.EqualFold(d.RuleID, rule) {
			return true
		}
	}
	return false
}

func TestDreamGateRatchetIncludesUntriedNotesAndEnforcersSync(t *testing.T) {
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	// 1. ByteFloor with both required_bytes=0 and launch_floor_us=0 must return finite RatioToFloor (never Inf/NaN).
	bf, err := vc.ByteFloor(10.0, 0, 2000.0, 0.0, 0.05)
	if err != nil {
		t.Fatalf("ByteFloor zero floor: %v", err)
	}
	if math.IsNaN(bf.RatioToFloor) || math.IsInf(bf.RatioToFloor, 0) {
		t.Fatalf("expected finite RatioToFloor for zero floor, got %+v", bf)
	}

	// 2. RunGate must merge untried candDir/notes/*.md with partial cfg.RatchetItems when enforcing capacity cap C.
	st, err := memory.Open(filepath.Join(t.TempDir(), "mem"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	if _, err := st.AppendEpisode(memory.EpisodeInput{ID: "ep-1", Family: "vec4", Verdict: "GAIN", Summary: "vec4 coalescing"}); err != nil {
		t.Fatal(err)
	}
	dr, err := Dream(st, "ratchet-merge-run", DeterministicSynthesizer)
	if err != nil {
		t.Fatal(err)
	}
	extra1 := "---\ntitle: extra1\nsources: [ep-1]\nverified: 2020-01-01\n---\nextra untried note 1\n"
	extra2 := "---\ntitle: extra2\nsources: [ep-1]\nverified: 2020-01-02\n---\nextra untried note 2\n"
	if err := os.WriteFile(filepath.Join(dr.StagingDir, "notes", "extra1.md"), []byte(extra1), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dr.StagingDir, "notes", "extra2.md"), []byte(extra2), 0o644); err != nil {
		t.Fatal(err)
	}
	rec, err := RunGate(st, GateConfig{
		RunID:      dr.RunID,
		StagingDir: dr.StagingDir,
		Cases:      []ReplayCase{{ID: "c1", Query: "vec4", Contains: "vec4"}},
		Ratchet:    RatchetConfig{Capacity: 1, MinTrials: 10, EvictMargin: 0.2},
		RatchetItems: []RatchetItem{
			{ID: "family-vec4", Trials: 2, Passes: 2, LastUpdated: "2026-12-29"},
		},
	})
	if err != nil {
		t.Fatalf("RunGate: %v", err)
	}
	if len(rec.RatchetEvicted) < 2 {
		t.Fatalf("expected untried notes extra1/extra2 to be merged and evicted under Capacity=1, got evicted=%v", rec.RatchetEvicted)
	}
	evictedSet := make(map[string]bool, len(rec.RatchetEvicted))
	for _, id := range rec.RatchetEvicted {
		evictedSet[id] = true
	}
	if !evictedSet["extra1"] || !evictedSet["extra2"] {
		t.Fatalf("expected both extra1 and extra2 to be evicted, got evicted=%v", rec.RatchetEvicted)
	}
	if evictedSet["family-vec4"] {
		t.Fatalf("primary note family-vec4 must not be evicted, got evicted=%v", rec.RatchetEvicted)
	}

	// 3. SyncDefaultEnforcers backfills missing default rules into an existing partial registry.
	regPath := filepath.Join(t.TempDir(), "enforcers.json")
	reg, err := OpenEnforcerRegistry(regPath)
	if err != nil {
		t.Fatal(err)
	}
	reg.Entries["custom-rule"] = EnforcerEntry{
		RuleID:            "custom-rule",
		Title:             "Custom rule",
		Tier:              TierLint,
		Enforcer:          "scripts/custom.sh",
		RegressionFixture: "scripts/custom.sh --selftest",
	}
	if !SyncDefaultEnforcers(reg) {
		t.Fatal("expected SyncDefaultEnforcers to report added defaults")
	}
	if _, ok := reg.Entries["custom-rule"]; !ok {
		t.Fatal("SyncDefaultEnforcers dropped existing custom-rule")
	}
	if len(reg.Entries) <= len(DefaultEnforcers()) {
		t.Fatalf("expected custom + defaults, got %d entries", len(reg.Entries))
	}
	if SyncDefaultEnforcers(reg) {
		t.Fatal("expected second SyncDefaultEnforcers call to be idempotent")
	}
}
