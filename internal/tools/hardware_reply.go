package tools

import (
	"encoding/json"
	"fmt"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/memory"
)

// hwGetDefaultBytes is the size of an hw_get reply when the caller names none.
const hwGetDefaultBytes = 1200

// hardwareReply gives the summary of a profile in at most maxBytes, and the profile itself when both fit.
// A profile that is left out is named with the size that shows it, so that the caller can ask for it.
func hardwareReply(p memory.HardwareProfile, strict bool, maxBytes int) (any, error) {
	out := map[string]any{"found": true, "profile": p, "summary": p.CompactSummary(hwGetDefaultBytes)}
	if strict {
		out["strict"] = true
	}
	b, err := json.Marshal(out)
	if err != nil {
		return nil, err
	}
	if len(b) <= maxBytes {
		return out, nil
	}
	delete(out, "profile")
	out["profile_id"] = p.ID
	out["profile_omitted"] = fmt.Sprintf("max_bytes=%d returns the full profile", len(b))
	const identityBytes = 80 // below this the summary has no room for the first line
	for limit := maxBytes; ; {
		out["summary"] = p.CompactSummary(limit)
		if b, err = json.Marshal(out); err != nil {
			return nil, err
		}
		over := len(b) - maxBytes
		if over <= 0 || limit <= identityBytes {
			return out, nil
		}
		limit = max(limit-over, identityBytes)
	}
}

type hardwareIndexEntry struct {
	ID     string `json:"id"`
	Arch   string `json:"arch,omitempty"`
	Device string `json:"device_name,omitempty"`
	Public bool   `json:"public,omitempty"`
}

func hardwareIndex(profiles []memory.HardwareProfile) []hardwareIndexEntry {
	out := make([]hardwareIndexEntry, 0, len(profiles))
	for _, p := range profiles {
		out = append(out, hardwareIndexEntry{ID: p.ID, Arch: p.Fingerprint.Hardware.Arch,
			Device: p.Fingerprint.Hardware.DeviceName, Public: p.Public})
	}
	return out
}

// hardwareMiss adds the profiles that exist to the reply for one that does not.
func hardwareMiss(mem *memory.Store, reply map[string]any, publicDirs []string) (any, error) {
	profiles, err := mem.ListHardwareProfiles(publicDirs...)
	if err != nil {
		return nil, err
	}
	reply["available"] = hardwareIndex(profiles)
	return reply, nil
}
