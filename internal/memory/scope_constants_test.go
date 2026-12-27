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
