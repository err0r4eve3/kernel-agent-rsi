package memory

import (
	"strings"
	"testing"
	"time"
	"unicode/utf8"
)

func TestEpisodeLesson(t *testing.T) {
	t.Parallel()
	hash := strings.Repeat("a1", 32)
	for name, tc := range map[string]struct {
		ep   Episode
		want string
	}{
		"hypothesis":    {Episode{Kind: "experiment", Content: "Fuse\n passes", Summary: "screen " + hash + ".cu stage=T2 verdict=GAIN latency=-9.0% (ok)"}, "Fuse passes => stage=T2 latency=-9.0% (ok)"},
		"no hypothesis": {Episode{Kind: "experiment", Summary: "screen " + hash + ".cu stage=T1 verdict=INCORRECT"}, "stage=T1"},
		"re-test":       {Episode{Kind: "experiment", Content: "Fuse", Summary: "re-test of c1-s0001 with fresh inputs: stage=T2 verdict=GAIN latency=-9.0% (passed)"}, "Fuse => re-tested: stage=T2 latency=-9.0% (passed)"},
		"named file":    {Episode{Kind: "experiment", Summary: "screen fused.cu stage=T2 verdict=GAIN"}, "screen fused.cu stage=T2 verdict=GAIN"},
		"raw evidence":  {Episode{Kind: "experiment", Content: `{"a":1}`, Summary: "probe"}, "probe"},
		"benchmark":     {Episode{Kind: "benchmark", Content: "raw log", Summary: "launch floor"}, "launch floor"},
	} {
		if got := tc.ep.Lesson(200); got != tc.want {
			t.Errorf("%s: got %q, want %q", name, got, tc.want)
		}
	}
	if got := ClipRunes(strings.Repeat("核", 50), 20); !utf8.ValidString(got) || utf8.RuneCountInString(got) != 20 {
		t.Errorf("clip broke the text: %q", got)
	}
}

func TestUsageRankIgnoresExposureAndExpires(t *testing.T) {
	t.Parallel()
	st := &Store{Root: t.TempDir()}
	for range 12 {
		if err := st.RecordExposure("note:seen"); err != nil {
			t.Fatal(err)
		}
	}
	if err := st.RecordLookup("note:read"); err != nil {
		t.Fatal(err)
	}
	stats, err := st.UsageStats()
	if err != nil {
		t.Fatal(err)
	}
	seen, read := stats["note:seen"], stats["note:read"]
	if seen.ExposureCount != 12 || seen.UsageCount != 0 || utilityMultiplier(seen) != 1 {
		t.Fatalf("search hits raised the rank: %+v", seen)
	}
	now := time.Now()
	if read.RecentUsage(now) != 1 || read.RecentUsage(now.Add(maxUnusedAge+time.Hour)) != 0 {
		t.Fatalf("usage does not expire: %+v", read)
	}
}

func TestNoteHookSpendsNoSpaceOnTags(t *testing.T) {
	t.Parallel()
	for bullet, want := range map[string]string{
		"## Verified Gains\n- [gfx1100] [opt-my6obo3u-s0002] `GAIN`: Fuse passes":                         "`GAIN`: Fuse passes",
		"## Observations\n- [gfx1100] [opt-my6obo3u-s0002] (provisional-unconfirmed) `GAIN`: Fuse passes": "(provisional-unconfirmed) `GAIN`: Fuse passes",
		"[link] plain text": "[link] plain text",
	} {
		if got := extractNoteHook(bullet, 120); got != want {
			t.Errorf("got %q, want %q", got, want)
		}
	}
}

func TestEvidenceDateIsADayOfTheCalendar(t *testing.T) {
	t.Parallel()
	for ts, want := range map[string]string{
		"2026-12-28T01:02:03Z":      "2026-12-28",
		"2026-12-28T07:00:00+09:00": "2026-12-27",
		"2026-12-28 07:00":          "2026-12-28",
		"2026-13-45 07:00":          "", // the newest date of a set wins, and this one would win over every real one
		"yesterday":                 "",
	} {
		if got := (Episode{Timestamp: ts}).EvidenceDate(); got != want {
			t.Errorf("EvidenceDate(%q) = %q, want %q", ts, got, want)
		}
	}
}
