package datarsi

import (
	"context"
	"os"
	"path/filepath"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/store"
)

// Verify the complete bytes before clipping or trimming a training slice. A stale
// local copy may be repaired by the SQLite mirror only under the same digest.
func ledgerSourceReader(ctx context.Context, db *store.DB, campaignID, dir, defaultExt string) func(string, string) string {
	cache := make(map[string]string)
	return func(sha, ext string) string {
		if len(sha) != 64 || strings.Trim(sha, "0123456789abcdefABCDEF") != "" {
			return ""
		}
		if src, ok := cache[sha]; ok {
			return src
		}
		if dir != "" {
			if ext == "" {
				ext = defaultExt
			}
			prefix := filepath.Join(dir, "sources", sha)
			read := func(path string) string {
				if b, err := os.ReadFile(path); err == nil && strings.EqualFold(sha256HexBytes(b), sha) {
					return string(b)
				}
				return ""
			}
			if filepath.Base(sha+ext) == sha+ext {
				if src := read(prefix + ext); src != "" {
					cache[sha] = src
					return src
				}
			}
			matches, _ := filepath.Glob(prefix + ".*")
			for _, path := range matches {
				if path != prefix+ext {
					if src := read(path); src != "" {
						cache[sha] = src
						return src
					}
				}
			}
		}
		if m, ok, err := db.GetCampaignSource(ctx, campaignID, sha); err == nil && ok && m.MatchesDigest() {
			cache[sha] = m.Content
			return m.Content
		}
		return ""
	}
}

type sourceEvidence struct {
	Control   string `json:"control_sha256"`
	Candidate string `json:"candidate_sha256"`
}

func (ev sourceEvidence) matches(base, candidate, recorded string) bool {
	return (ev.Control == "" || ev.Control == base) && (ev.Candidate == "" || ev.Candidate == candidate) && (recorded == "" || recorded == candidate)
}

// Legacy episodes with no sources can still teach a decision, but no source pair.
func validEpisodeSources(beforeHash, afterHash, before, after string) bool {
	if beforeHash == "" && afterHash == "" && before == "" && after == "" {
		return true
	}
	return before != "" && after != "" && beforeHash == sha256HexBytes([]byte(before)) && afterHash == sha256HexBytes([]byte(after))
}
