package memory

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestScopeConstantsAndConditionalReopen(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatalf("verify.NewClient: %v", err)
	}
	defer c.Close()

	st, err := Open(filepath.Join(t.TempDir(), "mem"), c)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	parentSrc := `
#define BLOCK_M 64
#define NUM_WARPS 4
// BLOCK_M 999
`
	held := FormatHeldFixed(ExtractKernelScopeConstants(parentSrc))
	if !strings.Contains(held, "BLOCK_M=64") || !strings.Contains(held, "NUM_WARPS=4") || strings.Contains(held, "999") {
		t.Fatalf("unexpected held_fixed: %q", held)
	}

	if _, err := st.AppendEpisode(EpisodeInput{
		ID:      "ep-neg-1",
		Kind:    "experiment",
		Cases:   []string{"1"},
		Family:  "pipeline-prefetch",
		Verdict: "REGRESSION",
		Summary: "2-stage slower at BLOCK_M=64",
		Metadata: map[string]string{
			MetaParentSHA256: "sha-parent-a",
			MetaHeldFixed:    held,
		},
	}); err != nil {
		t.Fatal(err)
	}

	// 1. Omitting CurrentSource preserves legacy REFUTED_ON_OTHER_PARENT behavior.
	leg, err := st.ClosedIndex(ClosedIndexOptions{ParentSHA256: "sha-parent-b"})
	if err != nil {
		t.Fatal(err)
	}
	if got := leg.Matrix["pipeline-prefetch"]["1"]; got != StatusRefutedElsewhere {
		t.Fatalf("expected legacy %s without CurrentSource, got %s", StatusRefutedElsewhere, got)
	}

	// 2. Different parent SHA with identical held_fixed constants remains CLOSED_REFUTED (IN_SCOPE).
	sameSrc := "#define BLOCK_M 64\n#define NUM_WARPS 4\nint extra = 1;\n"
	inScope, err := st.ClosedIndex(ClosedIndexOptions{ParentSHA256: "sha-parent-b", CurrentSource: sameSrc})
	if err != nil {
		t.Fatal(err)
	}
	if got := inScope.Matrix["pipeline-prefetch"]["1"]; got != "CLOSED_REFUTED" {
		t.Fatalf("expected CLOSED_REFUTED when held_fixed unchanged, got %s (%+v)", got, inScope.ScopeNotes)
	}
	if !strings.Contains(inScope.ScopeNotes["pipeline-prefetch"], "in_scope") {
		t.Fatalf("expected in_scope note, got %q", inScope.ScopeNotes["pipeline-prefetch"])
	}

	// 3. Changing BLOCK_M 64->128 automatically flips status to RE_OPENABLE and leaves ClosedOnly empty.
	changedSrc := "#define BLOCK_M 128\n#define NUM_WARPS 4\n"
	reopen, err := st.ClosedIndex(ClosedIndexOptions{ParentSHA256: "sha-parent-b", CurrentSource: changedSrc})
	if err != nil {
		t.Fatal(err)
	}
	if got := reopen.Matrix["pipeline-prefetch"]["1"]; got != StatusReopenable {
		t.Fatalf("expected %s after BLOCK_M change, got %s", StatusReopenable, got)
	}
	if !strings.Contains(reopen.ScopeNotes["pipeline-prefetch"], "BLOCK_M=64->128") {
		t.Fatalf("expected BLOCK_M=64->128 note, got %q", reopen.ScopeNotes["pipeline-prefetch"])
	}
	closedOnly, err := st.ClosedIndex(ClosedIndexOptions{ParentSHA256: "sha-parent-b", CurrentSource: changedSrc, ClosedOnly: true})
	if err != nil || len(closedOnly.Entries) != 0 {
		t.Fatalf("RE_OPENABLE must not close family in ClosedOnly: entries=%d err=%v", len(closedOnly.Entries), err)
	}
}

func TestClosedIndexBlobRecoveryManyConstantsAndIsolation(t *testing.T) {
	c, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	st, err := Open(filepath.Join(t.TempDir(), "mem"), c)
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()

	// Legacy episode without MetaHeldFixed must recover constants from BlobControlSrc ("control.src").
	// Include >12 constants so STAGES (sorted past index 12) is not truncated.
	ctrlMany := strings.Join([]string{
		"#define BLOCK_A 1", "#define BLOCK_B 2", "#define BLOCK_C 3", "#define BLOCK_D 4",
		"#define BLOCK_E 5", "#define BLOCK_F 6", "#define BLOCK_G 7", "#define BLOCK_H 8",
		"#define BLOCK_I 9", "#define BLOCK_J 10", "#define BLOCK_K 11", "#define BLOCK_L 12",
		"#define BLOCK_M 64", "#define STAGES 2",
	}, "\n") + "\n"
	if _, err := st.AppendEpisode(EpisodeInput{
		ID:         "ep-legacy-blob",
		Kind:       "experiment",
		Cases:      []string{"1"},
		Family:     "prefetch",
		Verdict:    "REGRESSION",
		Summary:    "slow at STAGES=2",
		ControlSrc: ctrlMany,
		PairedJSON: []byte(`{"rows":[]}`),
		Metadata: map[string]string{
			MetaParentSHA256:   "sha-old",
			MetaArch:           "sm_89",
			MetaBaselineSHA256: "base-op-a",
		},
	}); err != nil {
		t.Fatal(err)
	}

	// Same arch & baseline, STAGES changed 2->4 -> RE_OPENABLE (proves BlobControlSrc read + >12 constants kept).
	curChanged := strings.Replace(ctrlMany, "#define STAGES 2", "#define STAGES 4", 1)
	reopen, err := st.ClosedIndex(ClosedIndexOptions{
		ParentSHA256:   "sha-new",
		CurrentSource:  curChanged,
		Arch:           "sm_89",
		BaselineSHA256: "base-op-a",
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := reopen.Matrix["prefetch"]["1"]; got != StatusReopenable {
		t.Fatalf("expected %s after STAGES=2->4 (>12 constants), got %s (notes=%+v)", StatusReopenable, got, reopen.ScopeNotes)
	}
	if !strings.Contains(reopen.ScopeNotes["prefetch"], "STAGES=2->4") {
		t.Fatalf("expected STAGES=2->4 note, got %q", reopen.ScopeNotes["prefetch"])
	}

	// Cross-arch (gfx1100 vs sm_89) with identical constants must be skipped completely.
	crossArch, err := st.ClosedIndex(ClosedIndexOptions{
		ParentSHA256:   "sha-new",
		CurrentSource:  ctrlMany,
		Arch:           "gfx1100",
		BaselineSHA256: "base-op-a",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, exists := crossArch.Matrix["prefetch"]; exists {
		t.Fatalf("cross-arch refutation must not leak into gfx1100 matrix, got %+v", crossArch.Matrix)
	}

	// Cross-baseline (different operator on same arch) with identical constants must NOT return CLOSED_REFUTED.
	crossBase, err := st.ClosedIndex(ClosedIndexOptions{
		ParentSHA256:   "sha-new",
		CurrentSource:  ctrlMany,
		Arch:           "sm_89",
		BaselineSHA256: "base-op-b",
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := crossBase.Matrix["prefetch"]["1"]; got != StatusRefutedElsewhere {
		t.Fatalf("cross-baseline refutation must be %s, got %s", StatusRefutedElsewhere, got)
	}
}
