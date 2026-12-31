package tools

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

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

// hardwareRecordTarget gives the profile that a record goes to: the named one, or that of the chip arch. The
// fingerprint is not nil when the profile does not name its chip yet; without a chip, hw_get never finds the profile.
func hardwareRecordTarget(mem *memory.Store, id, arch string, publicDirs []string) (string, *memory.EnvFingerprint, error) {
	id, arch = strings.TrimSpace(id), strings.TrimSpace(arch)
	fp := memory.EnvFingerprint{Hardware: memory.HardwareFingerprint{Arch: arch}}
	if id == "" {
		if arch == "" {
			return "", nil, errors.New("name the profile with profile_id, or the chip with arch; hw_get(arch=\"all\") lists the profiles")
		}
		p, ok, err := mem.MatchHardwareProfile(fp, publicDirs...)
		if err != nil {
			return "", nil, err
		}
		if ok {
			return p.ID, nil, nil
		}
		return memory.CanonicalProfileID(fp), &fp, nil
	}
	p, ok, err := mem.GetHardwareProfile(id, publicDirs...)
	if err != nil {
		return "", nil, err
	}
	hw := p.Fingerprint.Hardware
	if arch == "" || (ok && (hw.Arch != "" || hw.DeviceName != "")) {
		return id, nil, nil
	}
	return id, &fp, nil
}

// hardwareRecordReply shows the profile as hw_get reads it back after the record.
func hardwareRecordReply(mem *memory.Store, saved memory.HardwareProfile, episodeID, status string, publicDirs []string) (any, error) {
	p, ok, err := mem.GetHardwareProfile(saved.ID, publicDirs...)
	if err != nil {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("hardware profile %q cannot be read back", saved.ID)
	}
	out := map[string]any{"saved": true, "profile_id": p.ID, "episode_id": episodeID, "summary": p.CompactSummary(800)}
	if episodeID == "" && !strings.EqualFold(strings.TrimSpace(status), memory.HardwareStatusVerified) {
		out["note"] = "Saved as unverified: summaries only count it. Record it again with raw_evidence (and status=verified) to make it a fact."
	}
	if p.Fingerprint.Hardware.Arch == "" && p.Fingerprint.Hardware.DeviceName == "" {
		out["warning"] = "This profile names no chip, so hw_get finds it only by profile_id. Record again with arch=<chip>."
	}
	return out, nil
}
