package kb

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestLoadCacheReusesImmutableStoreAndInvalidatesOnChange(t *testing.T) {
	dir := t.TempDir()
	card1 := filepath.Join(dir, "c1.md")
	if err := os.WriteFile(card1, []byte("---\nid: c1\ntitle: First Card\n---\nalpha beta\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	s1, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	s2, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if s1 != s2 {
		t.Fatalf("expected second Load on unchanged KB dir to reuse cached *Store")
	}

	// Editing an existing card invalidates the cache immediately (even if same mtime second when size differs, or bumped mtime).
	if err := os.WriteFile(card1, []byte("---\nid: c1\ntitle: Updated Card\n---\nalpha beta gamma\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	now := time.Now().Add(2 * time.Millisecond)
	_ = os.Chtimes(card1, now, now)
	s3, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if s3 == s1 {
		t.Fatalf("expected edited card to invalidate cached *Store")
	}
	if c, ok := s3.Get("c1"); !ok || c.Title != "Updated Card" {
		t.Fatalf("expected updated card title, got %+v (ok=%v)", c, ok)
	}

	// Adding a second card invalidates the cache immediately.
	card2 := filepath.Join(dir, "c2.md")
	if err := os.WriteFile(card2, []byte("---\nid: c2\ntitle: Second Card\n---\ndelta\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	s4, err := Load(dir)
	if err != nil || len(s4.Cards) != 2 {
		t.Fatalf("expected 2 cards after addition, got len=%d err=%v", len(s4.Cards), err)
	}

	// Removing a card invalidates the cache immediately.
	if err := os.Remove(card2); err != nil {
		t.Fatal(err)
	}
	s5, err := Load(dir)
	if err != nil || len(s5.Cards) != 1 {
		t.Fatalf("expected 1 card after removal, got len=%d err=%v", len(s5.Cards), err)
	}
}

func BenchmarkLoadRepoKB79Cards(b *testing.B) {
	kbDir := filepath.Join("..", "..", "kb")
	if _, err := Load(kbDir); err != nil {
		b.Fatalf("Load(%s): %v", kbDir, err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		st, err := Load(kbDir)
		if err != nil || len(st.Cards) == 0 {
			b.Fatalf("Load: err=%v len=%d", err, len(st.Cards))
		}
	}
}
