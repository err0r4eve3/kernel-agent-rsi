package rsi_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/rsi"
	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestAdHocScreenInCampaignStaysProvisional(t *testing.T) {
	t.Parallel()
	vc, err := verify.NewClient("")
	if err != nil {
		t.Fatal(err)
	}
	defer vc.Close()

	mem, err := memory.Open(filepath.Join(t.TempDir(), "memory"), vc)
	if err != nil {
		t.Fatal(err)
	}
	defer mem.Close()

	// 1. Ad-hoc screen inside an active campaign (has campaign_id, confirmed="false").
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:      "scr-camp-adhoc-1",
		Family:  "vectorize",
		Verdict: "GAIN",
		Summary: "Ad-hoc screen vectorized loads +18%",
		Content: "Hypothesis: float4 load alignment.",
		Metadata: map[string]string{
			memory.MetaArch:       "gfx1100",
			memory.MetaTask:       "rmsnorm",
			memory.MetaCampaignID: "camp-1",
			memory.MetaConfirmed:  "false",
		},
	}); err != nil {
		t.Fatal(err)
	}

	// 2. Legacy pre-fix screen episode lacking both campaign_id and confirmed metadata.
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:      "scr-legacy-unmarked",
		Family:  "unroll",
		Verdict: "GAIN",
		Summary: "Legacy screen unroll factor 4 +12%",
		Content: "Hypothesis: loop unroll 4.",
		Metadata: map[string]string{
			memory.MetaArch: "gfx1100",
			memory.MetaTask: "rmsnorm",
		},
	}); err != nil {
		t.Fatal(err)
	}

	// 3. Autotune sweep episode without fresh-seed confirmation.
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:      "autotune-study-001",
		Family:  memory.FamilySweep,
		Verdict: "GAIN",
		Summary: "Autotune sweep BLOCK_M=128 +9%",
		Content: "Hypothesis: wider M tile.",
		Metadata: map[string]string{
			memory.MetaArch: "gfx1100",
			memory.MetaTask: "rmsnorm",
		},
	}); err != nil {
		t.Fatal(err)
	}

	// 4. Fresh-seed champion retest episode explicitly marked confirmed="true".
	if _, err := mem.AppendEpisode(memory.EpisodeInput{
		ID:      "opt-camp1-retest",
		Family:  "lds_stage",
		Verdict: "GAIN",
		Summary: "Confirmed champion LDS double-buffer +22%",
		Content: "Hypothesis: LDS double buffering hides global load latency.",
		Metadata: map[string]string{
			memory.MetaArch:       "gfx1100",
			memory.MetaTask:       "rmsnorm",
			memory.MetaCampaignID: "camp-1",
			memory.MetaConfirmed:  "true",
		},
	}); err != nil {
		t.Fatal(err)
	}

	res, err := rsi.Dream(mem, "dream-provisional-check", nil)
	if err != nil {
		t.Fatalf("Dream failed: %v", err)
	}
	if len(res.StagedNotes) == 0 {
		t.Fatalf("expected Dream to stage synthesized notes, got 0")
	}

	var allText strings.Builder
	for _, name := range res.StagedNotes {
		b, rerr := os.ReadFile(filepath.Join(res.StagingDir, "notes", name))
		if rerr != nil {
			t.Fatalf("read staged note %s: %v", name, rerr)
		}
		allText.Write(b)
		allText.WriteByte('\n')
	}
	combined := allText.String()

	for _, unconfirmedID := range []string{"scr-camp-adhoc-1", "scr-legacy-unmarked", "autotune-study-001"} {
		wantTag := "[" + unconfirmedID + "] (provisional-unconfirmed)"
		if !strings.Contains(combined, wantTag) {
			t.Fatalf("expected %s to be marked provisional-unconfirmed in Dream output:\n%s", unconfirmedID, combined)
		}
		if strings.Contains(combined, "- ["+unconfirmedID+"] `PROPOSAL`: When optimizing") {
			t.Fatalf("unconfirmed episode %s must not generate a confirmed structural PROPOSAL rule:\n%s", unconfirmedID, combined)
		}
	}
	if !strings.Contains(combined, "- [opt-camp1-retest] `PROPOSAL`: When optimizing") {
		t.Fatalf("expected confirmed retest episode opt-camp1-retest to generate structural PROPOSAL rule:\n%s", combined)
	}
	if strings.Contains(combined, "[opt-camp1-retest] (provisional-unconfirmed)") {
		t.Fatalf("confirmed retest episode opt-camp1-retest must not be marked provisional:\n%s", combined)
	}
	if !strings.Contains(combined, "[opt-camp1-retest]") {
		t.Fatalf("expected confirmed retest episode opt-camp1-retest in Dream output:\n%s", combined)
	}
}
