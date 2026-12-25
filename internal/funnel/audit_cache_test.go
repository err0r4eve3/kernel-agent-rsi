package funnel

import (
	"path/filepath"
	"testing"
)

func TestBaselineCachePersistsCompileLogAcrossReload(t *testing.T) {
	t.Parallel()
	cachePath := filepath.Join(t.TempDir(), "t1-cache.json")
	c1, err := LoadBaselineCache(cachePath)
	if err != nil {
		t.Fatal(err)
	}
	key := CacheKey("sha-ctrl", 1, "public", 42, "cold", 1024, "fp1")
	sig := "sig-abc"
	wantDiag := "Function properties for k:\nMTregisters=64, group_segment_fixed_size: 4096"
	c1.Entries[key] = BaselineEntry{
		MedianUs:        88.5,
		NativeSignature: &sig,
		CompileLog:      wantDiag,
		Correct:         true,
		Timestamp:       "2026-12-25T00:00:00Z",
	}
	if err := c1.Save(); err != nil {
		t.Fatalf("Save: %v", err)
	}
	c2, err := LoadBaselineCache(cachePath)
	if err != nil {
		t.Fatalf("Reload: %v", err)
	}
	got, ok := c2.Entries[key]
	if !ok || got.CompileLog != wantDiag {
		t.Fatalf("expected persisted CompileLog %q on reload, got ok=%v entry=%+v", wantDiag, ok, got)
	}
}
