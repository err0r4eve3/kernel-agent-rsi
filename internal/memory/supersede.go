package memory

import "strconv"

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

// SupersededIDs returns the IDs that a later correction replaces, for readers that must revoke what they
// derived from them earlier. Pass the full ledger so that every link of a correction chain is listed.
func SupersededIDs(eps []Episode) map[string]bool {
	return supersededIDs(eps)
}

// EffectiveEpisodes drops the episodes that a later correction replaces, also as the parent of others. The ledger is append-only, so
// every reader that learns from verdicts must go through here; integrity checks read the full ledger.
func EffectiveEpisodes(eps []Episode) []Episode {
	old := supersededIDs(eps)
	if len(old) == 0 {
		return eps
	}
	byID := make(map[string]Episode, len(eps))
	for _, ep := range eps {
		byID[ep.ID] = ep
	}
	out := make([]Episode, 0, len(eps))
	for _, ep := range eps {
		if !old[ep.ID] {
			out = append(out, rebaseStep(ep, byID, old))
		}
	}
	return out
}

// rebaseStep relates an episode to its nearest ancestor that no correction replaced. The steps compose,
// so the skipped change counts for the episode. Without such an ancestor the root is the baseline.
func rebaseStep(ep Episode, byID map[string]Episode, old map[string]bool) Episode {
	parent := ep.Metadata[ParentEpisodeKey]
	step, ok := ep.StepGainPct()
	if !ok || !old[parent] {
		return ep
	}
	for hops := 0; ok && old[parent] && hops < len(byID); hops++ {
		var up float64
		up, ok = byID[parent].StepGainPct()
		step = 100 * (1 - (1-step/100)*(1-up/100))
		parent = byID[parent].Metadata[ParentEpisodeKey]
	}
	meta := make(map[string]string, len(ep.Metadata)) // the ledger cache shares the original map
	for k, v := range ep.Metadata {
		if k != StepGainKey && k != ParentEpisodeKey {
			meta[k] = v
		}
	}
	if ok && !old[parent] {
		meta[StepGainKey] = strconv.FormatFloat(step, 'f', 4, 64)
		if parent != "" {
			meta[ParentEpisodeKey] = parent
		}
	}
	ep.Metadata = meta
	return ep
}
