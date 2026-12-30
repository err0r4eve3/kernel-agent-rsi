package kb

import "testing"

func TestCardForAgentKeepsWhatTheContentLacks(t *testing.T) {
	t.Parallel()
	c := Card{
		ID: "x", Title: "Tile the K loop", Summary: "Tile the K loop", WhenNarrow: "n_spills > 0", CostVeto: "costs one more pass",
		Tags: []string{"a"}, Path: "/kb/x.md", Arch: []string{"gfx1100"}, Content: "# When\n- `n_spills`\n  > 0\n",
	}
	got := c.ForAgent()
	if got.Title != c.Title || got.CostVeto != c.CostVeto || got.Content != c.Content || got.ID != "x" || len(got.Arch) != 1 {
		t.Errorf("a fact is lost: %+v", got)
	}
	if got.Summary != "" || got.WhenNarrow != "" || got.Path != "" || got.Tags != nil {
		t.Errorf("a repeated or internal field is left: %+v", got)
	}
	if c.Path == "" || c.Tags == nil {
		t.Error("the stored card changed")
	}
}
