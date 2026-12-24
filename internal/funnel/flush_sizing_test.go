package funnel

import (
	"testing"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/verify"
)

func TestRecommendedFlushBytes_AdaptiveL2AndFallback(t *testing.T) {
	if got := RecommendedFlushBytes(nil); got != 256<<20 {
		t.Fatalf("nil arch expected 256 MiB fallback, got %d", got)
	}
	if got := RecommendedFlushBytes(&verify.ArchSpec{Name: "no-l2"}); got != 256<<20 {
		t.Fatalf("missing L2 expected 256 MiB fallback, got %d", got)
	}
	l2Small := uint64(2 << 20) // 2 MiB L2 -> 4x = 8 MiB
	cfg := ScreenConfig{ArchSpec: &verify.ArchSpec{L2CacheBytes: &l2Small}}
	if err := cfg.withDefaults(); err != nil {
		t.Fatalf("withDefaults: %v", err)
	}
	if cfg.FlushBytes != 8<<20 {
		t.Fatalf("2 MiB L2 expected 8 MiB flush, got %d", cfg.FlushBytes)
	}
	l2Mid := uint64(16 << 20) // 16 MiB L2 -> 4x = 64 MiB
	if got := RecommendedFlushBytes(&verify.ArchSpec{L2CacheBytes: &l2Mid}); got != 64<<20 {
		t.Fatalf("16 MiB L2 expected 64 MiB flush, got %d", got)
	}
	l2Huge := uint64(96 << 20) // 96 MiB L2 -> capped at 256 MiB
	if got := RecommendedFlushBytes(&verify.ArchSpec{L2CacheBytes: &l2Huge}); got != 256<<20 {
		t.Fatalf("96 MiB L2 expected 256 MiB cap, got %d", got)
	}
}
