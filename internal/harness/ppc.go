package harness

import (
	"context"
	"crypto/sha1"
	"encoding/binary"
	"math/rand"
	"sort"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// AssignAnonIDs maps candidate labels to shuffled anonymous IDs (A..Z, AA..AZ)
// deterministically from seedKey (distilled from Harness2 core/selection.py).
func AssignAnonIDs(labels []string, seedKey string) map[string]string {
	ordered := append([]string(nil), labels...)
	sort.Strings(ordered)
	sum := sha1.Sum([]byte(seedKey))
	seed := int64(binary.BigEndian.Uint64(sum[:8]))
	rng := rand.New(rand.NewSource(seed))
	rng.Shuffle(len(ordered), func(i, j int) {
		ordered[i], ordered[j] = ordered[j], ordered[i]
	})
	out := make(map[string]string, len(ordered))
	for i, lbl := range ordered {
		out[anonLabel(i)] = lbl
	}
	return out
}

func anonLabel(index int) string {
	var chars []byte
	n := index + 1
	for n > 0 {
		n--
		chars = append([]byte{byte('A' + (n % 26))}, chars...)
		n /= 26
	}
	return string(chars)
}

// RecallExperience queries SQLite FTS5 experience entries for cross-task Harnessing-Level recursion.
func RecallExperience(ctx context.Context, db *store.DB, query string, limit int) ([]store.ExperienceEntry, error) {
	return db.SearchExperience(ctx, SanitizeFTSQuery(query), limit)
}
