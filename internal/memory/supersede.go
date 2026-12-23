package memory

// SupersedesKey is the metadata key of a correction: its value is the ID of the episode that it replaces.
const SupersedesKey = "supersedes"

func supersededIDs(eps []Episode) map[string]bool {
	out := make(map[string]bool)
	for _, ep := range eps {
		if id := ep.Metadata[SupersedesKey]; id != "" && id != ep.ID {
			out[id] = true
		}
	}
	return out
}

// EffectiveEpisodes drops the episodes that a later correction replaces. The ledger is append-only, so
// every reader that learns from verdicts must go through here; integrity checks read the full ledger.
func EffectiveEpisodes(eps []Episode) []Episode {
	old := supersededIDs(eps)
	if len(old) == 0 {
		return eps
	}
	out := make([]Episode, 0, len(eps))
	for _, ep := range eps {
		if !old[ep.ID] {
			out = append(out, ep)
		}
	}
	return out
}
