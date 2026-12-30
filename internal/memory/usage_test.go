package memory

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// A damaged statistics file is kept for repair, and a failed write reaches the caller.
func TestUsageStatsFailuresAreVisible(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	path := store.MemoryUsageStatsPath(root)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`{"note:a":`), 0o644); err != nil {
		t.Fatal(err)
	}
	st := &Store{Root: root}
	if _, err := st.UsageStats(); err == nil {
		t.Error("a damaged file reads as empty")
	}
	for range 2 { // the second delivery is a repeat
		if err := RecordOutcomeAtRoot(root, "d", []string{"note:a"}, true); err != nil {
			t.Fatal(err)
		}
	}
	if stats, err := st.UsageStats(); err != nil || stats["note:a"].HelpfulCount != 1 {
		t.Errorf("%+v %v", stats, err)
	}
	if b, err := os.ReadFile(path + ".corrupt"); err != nil || string(b) != `{"note:a":` {
		t.Errorf("the damaged file is gone: %q %v", b, err)
	}
}
