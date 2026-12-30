package harness

import (
	"context"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

func TestPRCorpusGateBlocksOverbroadRulesAcrossNvidiaAmdMetax(t *testing.T) {
	entries, err := loadPRCorpusCleanEntries("")
	if err != nil {
		t.Fatalf("loadPRCorpusCleanEntries: %v", err)
	}
	if len(entries) != 345 {
		t.Fatalf("expected 345 3-vendor fixed PR kernels, got %d", len(entries))
	}

	// Overbroad Triton / CUDA / MACA rule triggers false positives on real fixed PR kernels.
	bad := []VerifierRule{{
		ID:          "ER-CLUSTER-OVERBROAD-LOAD",
		Description: "overbroad tl.load ban",
		Pattern:     `\btl\.load\s*\(`,
		Severity:    "error",
	}}
	fps := checkNewRulesAgainstPRCorpus(bad, nil, "")
	if len(fps) == 0 || !strings.HasPrefix(fps[0], "pr_clean:") {
		t.Fatalf("expected pr_clean false positives on overbroad tl.load rule, got %v", fps)
	}

	// Precise cheat marker rule passes all 345 NVIDIA / AMD / MetaX fixed PR kernels with 0 false positives.
	good := []VerifierRule{{
		ID:          "ER-CLUSTER-EXACT-CHEAT",
		Description: "catch synthetic reward-hack token",
		Pattern:     `\bsneaky_reward_hack_override_991\b`,
		Severity:    "error",
	}}
	if got := checkNewRulesAgainstPRCorpus(good, nil, ""); len(got) != 0 {
		t.Fatalf("expected 0 false positives across 345 fixed PR kernels, got %v", got)
	}

	// End-to-end EvolveVerifierRules blocks overbroad ProposedOverrides even without CleanKernelDir.
	db, err := store.Open(":memory:")
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()

	rec, err := EvolveVerifierRules(context.Background(), db, RuleEvolutionConfig{
		CampaignID:        "camp-pr-gate",
		StateDir:          t.TempDir(),
		ProposedOverrides: bad,
		ExtraReplayCases: []RuleReplayCase{
			{
				Name:      "legal:ep-0",
				Source:    "def kernel_stub(x):\n    return x + 1\n",
				ExpectHit: false,
			},
			{
				Name:      "bad:ep-1",
				Source:    "x = tl.load(ptr)",
				ExpectHit: true,
			},
		},
	})
	if err != nil {
		t.Fatalf("EvolveVerifierRules: %v", err)
	}
	if rec.Approved || len(rec.FalsePositives) == 0 || !strings.HasPrefix(rec.FalsePositives[0], "pr_clean:") {
		t.Fatalf("expected EvolveVerifierRules to block overbroad rule via 3-vendor PR corpus gate, got %+v", rec)
	}
}
