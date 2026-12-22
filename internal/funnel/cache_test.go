package funnel

import (
	"os"
	"path/filepath"
	"testing"
)

func TestBaselineCacheAcceptsNullAndCorruptFiles(t *testing.T) {
	for _, content := range []string{"null", "", "{broken", "[]"} {
		path := filepath.Join(t.TempDir(), "cache.json")
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
		c, err := LoadBaselineCache(path)
		if err != nil {
			t.Fatal(err)
		}
		if c.Entries == nil {
			t.Errorf("cache file %q leaves a nil map; the first write would panic", content)
		}
	}
}
